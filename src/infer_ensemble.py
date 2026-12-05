"""Multi-Model + Multi-Scale/Flip TTA Panoptic Mask Fusion, OOF Threshold Optimizer,
Pseudo-Label Generator, and Submission Builder for Datavidia 11.0 Task-4.

Usage:
  1) Tune optimal per-class thresholds on OOF Val-Corrupted:
     python src/infer_ensemble.py --mode tune_oof --data_dir dataset --folds_csv folds.csv \
       --ckpts runs/m2f_ade_f0/best.pt ... --out_thresh best_thresholds.json
  2) Generate final ensemble submission.csv (or Stage-2 high-confidence pseudo-labels):
     python src/infer_ensemble.py --mode infer --data_dir dataset \
       --ckpts runs/m2f_ade_f0/best.pt runs/m2f_coco_f0/best.pt ... \
       --thresh_json best_thresholds.json --scales 768 960 --hflip --out submission.csv
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(__file__))
from augment import apply_val_corruption  # noqa: E402
from folds import find_image_path  # noqa: E402
from metrics import (  # noqa: E402
    compute_image_pq,
    panoptic_to_segments,
    segments_to_panoptic,
    validate_submission,
)
from train_m2f import build_mask2former, load_cached_sample, load_rgb_image, normalize_image  # noqa: E402


def load_models(ckpt_paths, dev, amp_dtype=torch.bfloat16):
    models = []
    for p in ckpt_paths:
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        m = build_mask2former(ckpt["model_name"], num_queries=ckpt.get("num_queries", 200))
        m.load_state_dict(ckpt["model"])
        if dev.startswith("cuda"):
            m = m.to(device=dev, dtype=amp_dtype)
        m.eval()
        models.append(m)
        print(f"Loaded {p} ({ckpt['model_name']}, Q={ckpt.get('num_queries', 200)})", flush=True)
    return models


@torch.no_grad()
def extract_ensemble_raw(
    models,
    img_rgb: np.ndarray,
    scales=(896,),
    hflip: bool = True,
    rot180: bool = False,
    cand_thresh: float = 0.18,
    max_work_side: int = 960,
    dev: str = "cuda:0",
    amp_dtype=torch.bfloat16,
):
    """Memory-safe ensemble raw extraction at capped working resolution (<= max_work_side).
    Avoids 10GB+ VRAM/RAM spikes on 3000x4000 images while keeping full model precision.
    """
    h, w = img_rgb.shape[:2]
    work_scale = min(1.0, float(max_work_side) / max(h, w))
    wh = max(32, int(round(h * work_scale)))
    ww = max(32, int(round(w * work_scale)))

    tta_specs = []
    for sc in scales:
        tta_specs.append((sc, False, False))
        if hflip:
            tta_specs.append((sc, True, False))
        if rot180:
            tta_specs.append((sc, False, True))

    n_total = len(models) * len(tta_specs)
    stuff_acc = np.zeros((wh, ww), dtype=np.float32)
    thing_pool = []

    for sc, do_hflip, do_rot180 in tta_specs:
        s = sc / max(h, w)
        nh = max(32, int(round(h * s / 32)) * 32)
        nw = max(32, int(round(w * s / 32)) * 32)
        im_v = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        if do_hflip:
            im_v = np.ascontiguousarray(im_v[:, ::-1])
        if do_rot180:
            im_v = np.ascontiguousarray(im_v[::-1, ::-1])
        pv = normalize_image(im_v)[None].to(device=dev, dtype=amp_dtype if dev.startswith("cuda") else torch.float32)

        for model in models:
            with torch.autocast("cuda", dtype=amp_dtype, enabled=dev.startswith("cuda")):
                out = model(pixel_values=pv)
            cls_probs = F.softmax(out.class_queries_logits[0].float(), dim=-1)  # (Q, 5)
            mask_low = out.masks_queries_logits[0].float().sigmoid()            # (Q, Hm, Wm)

            # 1) Stuff Class 1: aggregate at low resolution FIRST, then interpolate 1 single map
            c0_p = cls_probs[:, 0]
            s_low = (c0_p[:, None, None] * mask_low).sum(dim=0).clamp(0.0, 1.0)
            s_up = F.interpolate(s_low[None, None], size=(wh, ww), mode="bilinear", align_corners=False)[0, 0]
            if do_rot180:
                s_up = torch.flip(s_up, dims=[-2, -1])
            if do_hflip:
                s_up = torch.flip(s_up, dims=[-1])
            stuff_acc += s_up.cpu().numpy()

            # 2) Things Classes 2, 3, 4: filter by score BEFORE interpolating
            scores, pred_cls = cls_probs[:, :4].max(dim=-1)
            keep_q, keep_info = [], []
            for q in range(cls_probs.shape[0]):
                c = int(pred_cls[q].item())
                if c == 0:
                    continue
                score = float(scores[q].item())
                if score < cand_thresh:
                    continue
                keep_q.append(q)
                keep_info.append((c + 1, score))

            if keep_q:
                sel_up = F.interpolate(mask_low[keep_q][None], size=(wh, ww), mode="bilinear", align_corners=False)[0]
                if do_rot180:
                    sel_up = torch.flip(sel_up, dims=[-2, -1])
                if do_hflip:
                    sel_up = torch.flip(sel_up, dims=[-1])
                sel_np = sel_up.cpu().numpy().astype(np.float16)
                for idx_k, (cid, score) in enumerate(keep_info):
                    m_np = sel_np[idx_k]
                    if int((m_np >= 0.45).sum()) < 6:
                        continue
                    thing_pool.append((cid, score, m_np))

    return stuff_acc / float(n_total), thing_pool, n_total, (h, w)


def cluster_thing_pool(
    thing_pool: list,
    n_total: int,
    min_keep_score: float = 0.15,
    mask_thresh: float = 0.50,
    iou_cluster: float = 0.50,
):
    """Pre-cluster overlapping thing masks per class ONCE (independent of score_thresh & min_area).
    Returns sorted list of (cid, fused_sc, bin_mask_bool, orig_area).
    """
    clustered = []
    for cid in (2, 3, 4):
        cands = [x for x in thing_pool if x[0] == cid]
        if not cands:
            continue
        cands.sort(key=lambda x: -x[1])
        bin_masks, bboxes, areas = [], [], []
        for _, _, m in cands:
            bm = m >= mask_thresh
            ys, xs = np.nonzero(bm)
            if ys.size == 0:
                bin_masks.append(None)
                bboxes.append((0, 0, 0, 0))
                areas.append(0)
            else:
                bin_masks.append(bm)
                bboxes.append((int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max())))
                areas.append(int(ys.size))

        used = [False] * len(cands)
        for i in range(len(cands)):
            if used[i] or bin_masks[i] is None:
                continue
            used[i] = True
            sc_i = cands[i][1]
            y0i, x0i, y1i, x1i = bboxes[i]
            sum_sc = sc_i
            sum_m = cands[i][2].astype(np.float32) * sc_i
            for j in range(i + 1, len(cands)):
                if used[j] or bin_masks[j] is None:
                    continue
                y0j, x0j, y1j, x1j = bboxes[j]
                if y1i < y0j or y1j < y0i or x1i < x0j or x1j < x0i:
                    continue
                inter = int((bin_masks[i] & bin_masks[j]).sum())
                if inter == 0:
                    continue
                union = areas[i] + areas[j] - inter
                if inter / max(1, union) >= iou_cluster:
                    used[j] = True
                    sc_j = cands[j][1]
                    sum_sc += sc_j
                    sum_m += cands[j][2].astype(np.float32) * sc_j

            fused_sc = sum_sc / float(n_total)
            if fused_sc < min_keep_score:
                continue
            fused_m = sum_m / max(1e-6, sum_sc)
            bm = fused_m >= mask_thresh
            orig_a = int(bm.sum())
            if orig_a > 0:
                clustered.append((cid, fused_sc, bm, orig_a))

    clustered.sort(key=lambda x: -x[1])
    return clustered


def paint_from_clusters(
    stuff_prob: np.ndarray,
    clustered_things: list,
    orig_hw=None,
    resize_out: bool = True,
    score_thresh=(0.35, 0.35, 0.48, 0.35),
    min_area=(150, 25, 45, 20),
    overlap_keep: float = 0.50,
):
    """Fast O(K) panoptic painting from pre-clustered things (<1ms/image)."""
    wh, ww = stuff_prob.shape
    oh, ow = orig_hw if orig_hw is not None else (wh, ww)
    area_scale = (wh * ww) / float(max(1, oh * ow))
    w_min_area = [max(4, int(round(a * area_scale))) for a in min_area]

    pred_pan = np.zeros((wh, ww), dtype=np.int32)
    pred_id2cat = {}
    next_id = 2

    for cid, sc, bm, orig_a in clustered_things:
        if sc < score_thresh[cid - 1]:
            continue
        if orig_a < w_min_area[cid - 1]:
            continue
        avail = bm & (pred_pan == 0)
        rem_a = int(avail.sum())
        if rem_a < w_min_area[cid - 1] or (rem_a / orig_a) < overlap_keep:
            continue
        pred_pan[avail] = next_id
        pred_id2cat[next_id] = cid
        next_id += 1

    stuff_m = (stuff_prob >= score_thresh[0]) & (pred_pan == 0)
    if int(stuff_m.sum()) >= w_min_area[0]:
        pred_pan[stuff_m] = 1
        pred_id2cat[1] = 1

    if resize_out and (wh, ww) != (oh, ow):
        pred_pan = cv2.resize(pred_pan, (ow, oh), interpolation=cv2.INTER_NEAREST)
    return pred_pan, pred_id2cat


def fuse_to_panoptic(
    stuff_prob: np.ndarray,
    thing_pool: list,
    n_total: int,
    orig_hw=None,
    resize_out: bool = True,
    score_thresh=(0.35, 0.35, 0.48, 0.35),
    mask_thresh: float = 0.50,
    iou_cluster: float = 0.50,
    min_area=(150, 25, 45, 20),
    overlap_keep: float = 0.50,
):
    """Weighted Mask Fusion (WBF for panoptic masks) -> non-overlapping (pred_pan, pred_id2cat)."""
    min_sc = min(score_thresh[1], score_thresh[2], score_thresh[3])
    clustered = cluster_thing_pool(
        thing_pool, n_total, min_keep_score=min_sc, mask_thresh=mask_thresh, iou_cluster=iou_cluster
    )
    return paint_from_clusters(
        stuff_prob,
        clustered,
        orig_hw=orig_hw,
        resize_out=resize_out,
        score_thresh=score_thresh,
        min_area=min_area,
        overlap_keep=overlap_keep,
    )


def tune_oof_thresholds(args, dev, amp_dtype):
    """Fast coordinate-ascent threshold tuning strictly on Val-Corrupted OOF PQ."""
    ann_df = pd.read_csv(os.path.join(args.data_dir, "train", "annotation.csv"))
    folds_df = pd.read_csv(args.folds_csv).set_index("image_id")
    img_dir = os.path.join(args.data_dir, "train", "images")
    ssd_gt_dir = "/content/cache_task4/gt_1280"

    # Expect ckpts ordered by fold (or single fold via --val_fold)
    fold_to_ckpts = {}
    if args.val_fold >= 0:
        fold_to_ckpts[args.val_fold] = args.ckpts
    else:
        for f_idx, p in enumerate(args.ckpts):
            fold_to_ckpts[f_idx] = [p]

    cached = []
    t_start = time.time()
    for f, ckpts in fold_to_ckpts.items():
        models = load_models(ckpts, dev, amp_dtype=amp_dtype)
        val_rows = [r for _, r in ann_df.iterrows() if int(folds_df.loc[r["image_id"], "fold"]) == f]
        for idx, row in enumerate(val_rows):
            img_id = row["image_id"]
            cpath = os.path.join(ssd_gt_dir, f"{img_id}.npz")
            if os.path.exists(cpath):
                im, gt_pan, gt_id2cat = load_cached_sample({"cache_path": cpath})
            else:
                segs = json.loads(row["segments"])
                exp_hw = tuple(segs[0]["segmentation"]["size"]) if segs else None
                im = load_rgb_image(find_image_path(img_dir, img_id), expected_hw=exp_hw)
                h, w = im.shape[:2]
                gt_pan, gt_id2cat = segments_to_panoptic(segs, h, w)

            c_im, c_gt_pan = apply_val_corruption(im, gt_pan, idx)
            s_prob, t_pool, n_tot, orig_hw = extract_ensemble_raw(
                models, c_im, scales=args.scales, hflip=args.hflip, rot180=args.rot180,
                max_work_side=640, dev=dev, amp_dtype=amp_dtype,
            )
            # Pre-cluster ONCE per image so coordinate ascent runs 100x faster!
            clustered = cluster_thing_pool(t_pool, n_tot, min_keep_score=0.18)
            wh, ww = s_prob.shape
            c_gt_small = cv2.resize(c_gt_pan, (ww, wh), interpolation=cv2.INTER_NEAREST)
            present_ids = set(np.unique(c_gt_small).tolist())
            gt_id2cat_s = {k: v for k, v in gt_id2cat.items() if k in present_ids}
            cached.append((s_prob, clustered, orig_hw, c_gt_small, gt_id2cat_s))
        print(f"  [OOF] Fold {f} cached ({len(val_rows)} imgs, elapsed {time.time() - t_start:.1f}s)", flush=True)
        del models
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()

    best_th = [0.35, 0.35, 0.48, 0.35]
    best_ma = [150, 25, 45, 20]

    def eval_cfg(th, ma):
        pqs = []
        for s_prob, clustered, orig_hw, gt_pan, gt_id2cat in cached:
            pp, pid = paint_from_clusters(
                s_prob, clustered, orig_hw=orig_hw, resize_out=False, score_thresh=th, min_area=ma
            )
            pq, _ = compute_image_pq(pp, pid, gt_pan, gt_id2cat)
            pqs.append(pq)
        return float(np.mean(pqs))

    t_opt = time.time()
    best_pq = eval_cfg(best_th, best_ma)
    print(f"Initial OOF Corrupted PQ: {best_pq:.4f} (th={best_th}, ma={best_ma})", flush=True)

    # Coordinate ascent over per-class thresholds (super fast on pre-clustered masks!)
    for c_idx in range(4):
        grid = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.62, 0.70]
        for val in grid:
            cand_th = list(best_th)
            cand_th[c_idx] = val
            pq = eval_cfg(cand_th, best_ma)
            if pq > best_pq:
                best_pq = pq
                best_th = cand_th
                print(f"  Improved c{c_idx + 1} th={val:.2f} -> OOF PQ={best_pq:.4f}", flush=True)

    for c_idx, grid in [(0, [50, 150, 400, 1000]), (1, [15, 25, 50, 100]), (2, [20, 45, 100, 200]), (3, [10, 20, 40, 80])]:
        for val in grid:
            cand_ma = list(best_ma)
            cand_ma[c_idx] = val
            pq = eval_cfg(best_th, cand_ma)
            if pq > best_pq:
                best_pq = pq
                best_ma = cand_ma
                print(f"  Improved c{c_idx + 1} min_area={val} -> OOF PQ={best_pq:.4f}", flush=True)

    print(f"Coordinate ascent finished in {time.time() - t_opt:.1f}s!", flush=True)
    out_cfg = {"score_thresh": best_th, "min_area": best_ma, "oof_corrupted_pq": best_pq}
    with open(args.out_thresh, "w") as f:
        json.dump(out_cfg, f, indent=2)
    print(f"Saved optimal thresholds to {args.out_thresh}: {out_cfg}", flush=True)


def run_inference(args, dev, amp_dtype):
    sam_path = os.path.join(args.data_dir, "sample_submission.csv")
    test_img_dir = os.path.join(args.data_dir, "test", "images")
    sam = pd.read_csv(sam_path)

    th = [0.35, 0.35, 0.48, 0.35]
    ma = [150, 25, 45, 20]
    if args.thresh_json and os.path.exists(args.thresh_json):
        cfg = json.load(open(args.thresh_json))
        th = cfg["score_thresh"]
        ma = cfg["min_area"]
        print(f"Loaded tuned thresholds: th={th}, ma={ma}", flush=True)

    if args.pseudo_boost > 0:
        # Higher confidence thresholds for Stage-2 pseudo-label generation
        th = [min(0.85, x + args.pseudo_boost) for x in th]
        print(f"Pseudo-label mode enabled (+{args.pseudo_boost}): th={th}", flush=True)

    models = load_models(args.ckpts, dev, amp_dtype=amp_dtype)
    rows = []
    img_sizes = {}
    t0 = time.time()

    for idx, img_id in enumerate(sam["image_id"].tolist()):
        p = find_image_path(test_img_dir, img_id)
        im = load_rgb_image(p)
        img_sizes[img_id] = im.shape[:2]

        s_prob, t_pool, n_tot, orig_hw = extract_ensemble_raw(
            models, im, scales=args.scales, hflip=args.hflip, rot180=args.rot180,
            max_work_side=960, dev=dev, amp_dtype=amp_dtype,
        )
        pred_pan, pred_id2cat = fuse_to_panoptic(
            s_prob, t_pool, n_tot, orig_hw=orig_hw, score_thresh=th, min_area=ma,
        )
        segs = panoptic_to_segments(pred_pan, pred_id2cat)
        rows.append((img_id, json.dumps(segs, separators=(",", ":"))))

        if (idx + 1) % 50 == 0 or (idx + 1) == len(sam):
            print(f"[{idx + 1}/{len(sam)}] elapsed {time.time() - t0:.1f}s | last segs={len(segs)}", flush=True)

    sub = pd.DataFrame(rows, columns=["image_id", "segments"])
    sub.to_csv(args.out, index=False)
    validate_submission(args.out, sam_path, img_sizes=img_sizes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tune_oof", "infer"], required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--folds_csv", default="folds.csv")
    ap.add_argument("--val_fold", type=int, default=-1, help=">=0 to tune on 1 fold; -1 for all folds")
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--scales", type=int, nargs="+", default=[896])
    ap.add_argument("--hflip", action="store_true")
    ap.add_argument("--rot180", action="store_true")
    ap.add_argument("--thresh_json", default=None)
    ap.add_argument("--out_thresh", default="best_thresholds.json")
    ap.add_argument("--pseudo_boost", type=float, default=0.0, help=">0 (e.g. 0.08) for high-conf pseudo-labels")
    ap.add_argument("--out", default="submission.csv")
    args = ap.parse_args()

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    amp_dtype = (
        torch.bfloat16
        if (dev.startswith("cuda") and torch.cuda.get_device_capability()[0] >= 8)
        else torch.float16
    )

    if args.mode == "tune_oof":
        tune_oof_thresholds(args, dev, amp_dtype)
    else:
        run_inference(args, dev, amp_dtype)


if __name__ == "__main__":
    main()
