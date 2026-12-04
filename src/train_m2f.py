"""100% Pure-Vision Mask2Former Panoptic Trainer for Datavidia 11.0 Task-4.

Strict compliance:
  * Pure-vision pretrained backbones ONLY (e.g. facebook/mask2former-swin-large-ade-panoptic,
    facebook/mask2former-swin-large-coco-panoptic). ZERO CLIP, ZERO SAM, ZERO prompts, ZERO VLM.
  * Anti-overfitting stack:
      - Leak-free 5-Fold Group Stratified CV (folds.py)
      - Test-matched corruption augmentations + 2x2 Mosaic + VFlip/180 + LSJ (augment.py)
      - 0.1x backbone LR decay + AdamW weight decay 0.05 + EMA weights
      - Dual-CV exact Per-Image PQ evaluation (Val-Clean PQ + Val-Corrupted PQ)
      - Optional Stage-2 Test Pseudo-Labeling (explicitly permitted per Overview Section 7)
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import hashlib
import json
import math
import os
import random
import sys
import time

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(__file__))
from augment import (  # noqa: E402
    apply_geometric_lsj,
    apply_photometric_corruptions,
    apply_test_corruptions,
    apply_val_corruption,
    make_mosaic_2x2,
)
from folds import build_folds, find_image_path  # noqa: E402
from metrics import compute_image_pq, segments_to_panoptic  # noqa: E402
from models import (  # noqa: E402,F401
    MODEL_REVISIONS,
    backbone_param_names,
    build_model,
    freeze_backbone,
    input_size_fixed,
)
from models import forward as model_forward  # noqa: E402

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_rgb_image(img_path: str, expected_hw=None) -> np.ndarray:
    """Load RGB image via PIL, matching EXIF orientation to expected_hw if provided."""
    pil_im = Image.open(img_path)
    im = np.array(pil_im.convert("RGB"))
    if expected_hw is not None and im.shape[:2] != tuple(expected_hw):
        im_t = np.array(ImageOps.exif_transpose(pil_im).convert("RGB"))
        if im_t.shape[:2] == tuple(expected_hw):
            return im_t
        return cv2.resize(im, (expected_hw[1], expected_hw[0]), interpolation=cv2.INTER_LINEAR)
    return im


def normalize_image(img_rgb: np.ndarray) -> torch.Tensor:
    x = img_rgb.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1)).contiguous()


def _build_one_cache(task):
    """Worker function: decode image + RLE masks once and save atomic compressed .npz."""
    img_path, segs, cache_path, max_side, jpg_q = task
    if os.path.exists(cache_path):
        return 0
    exp_hw = tuple(segs[0]["segmentation"]["size"]) if segs else None
    im = load_rgb_image(img_path, expected_hw=exp_hw)
    h, w = im.shape[:2]
    pan, id2cat = segments_to_panoptic(segs, h, w)

    if max_side > 0 and max(h, w) > max_side:
        scale = float(max_side) / float(max(h, w))
        nh = max(32, int(round(h * scale)))
        nw = max(32, int(round(w * scale)))
        im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
        pan = cv2.resize(pan, (nw, nh), interpolation=cv2.INTER_NEAREST)
        present = set(np.unique(pan).tolist())
        id2cat = {k: v for k, v in id2cat.items() if k in present}

    ok, buf = cv2.imencode(
        ".jpg",
        cv2.cvtColor(im, cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), int(jpg_q)],
    )
    if not ok:
        raise RuntimeError(f"Failed to JPEG-encode {img_path}")

    pan_out = pan.astype(np.int16) if int(pan.max()) < 32767 else pan.astype(np.int32)
    pairs = (
        np.array(list(id2cat.items()), dtype=np.int32)
        if id2cat
        else np.zeros((0, 2), dtype=np.int32)
    )
    tmp_path = f"{cache_path}.{os.getpid()}.tmp"
    with open(tmp_path, "wb") as f:
        np.savez_compressed(f, img_jpg=buf, pan=pan_out, pairs=pairs)
    os.replace(tmp_path, cache_path)
    return 1


def prepare_ssd_cache(records, cache_subdir: str, max_side: int = 1280, jpg_q: int = 96, tag: str = "train"):
    """Build reusable SSD cache (decoded RGB + panoptic ID map) once before training."""
    os.makedirs(cache_subdir, exist_ok=True)
    tasks = []
    for rec in records:
        cpath = os.path.join(cache_subdir, f"{rec['image_id']}.npz")
        rec["cache_path"] = cpath
        if not os.path.exists(cpath):
            tasks.append((rec["img_path"], rec["segs"], cpath, max_side, jpg_q))

    if not tasks:
        print(f"[Cache:{tag}] Reusing {len(records)} cached files in {cache_subdir}", flush=True)
        return

    t0 = time.time()
    n_workers = min(len(tasks), max(1, min(6, (os.cpu_count() or 2))))
    print(f"[Cache:{tag}] Building {len(tasks)}/{len(records)} files -> {cache_subdir} (max_side={max_side}, workers={n_workers})...", flush=True)
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for done, _ in enumerate(ex.map(_build_one_cache, tasks, chunksize=4), start=1):
                if done % 100 == 0 or done == len(tasks):
                    print(f"  [Cache:{tag}] {done}/{len(tasks)} ({time.time() - t0:.1f}s)", flush=True)
    else:
        for done, t in enumerate(tasks, start=1):
            _build_one_cache(t)
            if done % 100 == 0 or done == len(tasks):
                print(f"  [Cache:{tag}] {done}/{len(tasks)} ({time.time() - t0:.1f}s)", flush=True)


def load_cached_sample(rec):
    """Load (img_rgb, pan_int32, id2cat) from SSD cache if available, else decode raw."""
    cpath = rec.get("cache_path")
    if cpath and os.path.exists(cpath):
        with np.load(cpath) as z:
            bgr = cv2.imdecode(z["img_jpg"], cv2.IMREAD_COLOR)
            im = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            pan = z["pan"].astype(np.int32)
            pairs = z["pairs"]
            id2cat = {int(k): int(v) for k, v in pairs.tolist()} if pairs.size > 0 else {}
        return im, pan, id2cat
    exp_hw = tuple(rec["segs"][0]["segmentation"]["size"]) if rec["segs"] else None
    im = load_rgb_image(rec["img_path"], expected_hw=exp_hw)
    h, w = im.shape[:2]
    pan, id2cat = segments_to_panoptic(rec["segs"], h, w)
    return im, pan, id2cat


def panoptic_to_m2f_targets(pan: np.ndarray, id2cat: dict, min_px: int = 8, max_masks: int = 140, stride: int = 1):
    """Convert panoptic id map (H, W) -> (mask_labels [N, H/stride, W/stride] float32, class_labels [N] int64).
    Caps very dense mosaic crops at max_masks (keeping Stuff + rarer classes + largest masks)
    to prevent Hungarian matcher VRAM spikes. The losses sample points at normalised coordinates,
    so stride-2 targets (still 2x the 1/4-resolution mask logits) cost 4x less memory.
    """
    if stride > 1:
        hh, ww = pan.shape
        pan = cv2.resize(pan.astype(np.int32), (max(1, ww // stride), max(1, hh // stride)), interpolation=cv2.INTER_NEAREST)
        min_px = max(1, min_px // (stride * stride))
    items = []
    uniq = np.unique(pan)
    for sid in uniq:
        if sid == 0 or sid not in id2cat:
            continue
        m = (pan == sid)
        area = int(m.sum())
        if area < min_px:
            continue
        cid = int(id2cat[sid]) - 1  # 0..3
        # Priority: Stuff(0) & Gama(2) & Delta(3) kept first, then largest Beta(1)
        prio = 0 if cid == 0 else (1 if cid == 2 else (2 if cid == 3 else 3))
        items.append((prio, -area, m, cid))
    h, w = pan.shape
    if not items:
        return torch.zeros((0, h, w), dtype=torch.float32), torch.zeros((0,), dtype=torch.int64)
    if len(items) > max_masks:
        items.sort(key=lambda x: (x[0], x[1]))
        items = items[:max_masks]
    masks = [x[2].astype(np.float32) for x in items]
    labels = [x[3] for x in items]
    return torch.from_numpy(np.stack(masks, axis=0)), torch.tensor(labels, dtype=torch.int64)


class PanopticTrainDataset(Dataset):
    def __init__(self, records, img_size=768, mosaic_prob=0.22, aug="test", max_masks=140, target_stride=1):
        self.records = records  # list of dicts: {image_id, img_path, segs}
        self.img_size = img_size
        self.mosaic_prob = mosaic_prob
        self.aug = aug
        self.max_masks = max_masks
        self.target_stride = target_stride

    def __len__(self):
        return len(self.records)

    def _load_one(self, idx):
        return load_cached_sample(self.records[idx])

    def __getitem__(self, idx):
        # torch RNG is seeded per DataLoader worker from the loader's generator (no wall-clock seeding)
        rng = random.Random(int(torch.randint(0, 2**31 - 1, (1,)).item()))
        np_rng = np.random.default_rng(rng.randrange(1 << 30))

        if self.mosaic_prob > 0 and len(self.records) >= 4 and rng.random() < self.mosaic_prob:
            idxs = [idx] + [rng.randrange(len(self.records)) for _ in range(3)]
            samples = [self._load_one(i) for i in idxs]
            img, pan, id2cat = make_mosaic_2x2(samples, self.img_size, rng)
            if rng.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1])
                pan = np.ascontiguousarray(pan[:, ::-1])
        else:
            img, pan, id2cat = self._load_one(idx)
            # Retry LSJ crop up to 3x if crop lands on empty region; fallback to direct resize
            for _ in range(3):
                cand_img, cand_pan = apply_geometric_lsj(img, pan, self.img_size, rng)
                if np.any(cand_pan > 0):
                    img, pan = cand_img, cand_pan
                    break
            else:
                img = cv2.resize(img, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
                pan = cv2.resize(pan.astype(np.int32), (self.img_size, self.img_size), interpolation=cv2.INTER_NEAREST)

        if self.aug == "test":
            img = apply_test_corruptions(img, rng, np_rng)
        else:
            img = apply_photometric_corruptions(img, rng, np_rng)
        pixel_values = normalize_image(img)
        pixel_mask = torch.ones((self.img_size, self.img_size), dtype=torch.int64)
        mask_labels, class_labels = panoptic_to_m2f_targets(pan, id2cat, min_px=4, max_masks=self.max_masks,
                                                            stride=self.target_stride)
        if mask_labels.shape[0] == 0:
            # Ultimate safety fallback: ensure at least 1 valid target mask for Hungarian matcher
            mask_labels, class_labels = panoptic_to_m2f_targets(pan, id2cat, min_px=1, max_masks=self.max_masks)
        return pixel_values, pixel_mask, mask_labels, class_labels


def collate_m2f(batch):
    pixel_values = torch.stack([b[0] for b in batch], dim=0)
    pixel_mask = torch.stack([b[1] for b in batch], dim=0)
    mask_labels = [b[2] for b in batch]
    class_labels = [b[3] for b in batch]
    return pixel_values, pixel_mask, mask_labels, class_labels


def build_mask2former(model_name: str, num_queries: int = 200, mapping=None, pretrained: bool = True):
    """Kept for older callers: see models.build_model (Mask2Former or EoMT, optional grouped ADE head)."""
    return build_model(model_name, mapping=mapping, num_queries=num_queries, pretrained=pretrained)


def run_model(model, img_rgb: np.ndarray, eval_size: int, dev: str, amp_dtype):
    """One forward pass. Returns class probs (Q, 5) and sigmoid masks (Q, Hm, Wm) that cover exactly
    `img_rgb` (EoMT runs on a fixed square canvas, so its padding is cropped away)."""
    h, w = img_rgb.shape[:2]
    fixed = input_size_fixed(model)
    if fixed:
        s = fixed / max(h, w)
        nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
        canvas = np.zeros((fixed, fixed, 3), dtype=np.uint8)
        canvas[:nh, :nw] = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        x, ph, pw = canvas, fixed, fixed
    else:
        s = eval_size / max(h, w)
        nh = max(32, int(round(h * s / 32)) * 32)
        nw = max(32, int(round(w * s / 32)) * 32)
        x = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        ph, pw = nh, nw
    pdt = next(model.parameters()).dtype
    pv = normalize_image(x)[None].to(device=dev, dtype=pdt)
    with torch.autocast("cuda", dtype=amp_dtype, enabled=dev.startswith("cuda")):
        out = model_forward(model, pv)
    cls_probs = F.softmax(out.class_queries_logits[0].float(), dim=-1)
    ml = out.masks_queries_logits[0].float()
    hm, wm = ml.shape[-2:]
    ml = ml[:, : max(1, int(round(nh * hm / ph))), : max(1, int(round(nw * wm / pw)))]
    return cls_probs, ml.sigmoid()


class ModelEMA:
    def __init__(self, model, decay=0.995):
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model, step):
        d = min(self.decay, (1.0 + step) / (10.0 + step))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


@torch.no_grad()
def predict_single_panoptic(
    model,
    img_rgb: np.ndarray,
    eval_size: int = 896,
    dev: str = "cuda:0",
    amp_dtype=torch.bfloat16,
    score_thresh=(0.35, 0.45, 0.55, 0.45),
    mask_thresh=0.5,
    min_area=(150, 25, 40, 20),
    hflip_tta: bool = False,
):
    """Memory-safe fast panoptic prediction returning (pred_pan, pred_id2cat) at original (H, W).
    Computes Stuff map at low mask resolution and filters Thing queries BEFORE upscaling
    to avoid 10GB+ VRAM spikes on 3000x4000 high-res images.
    """
    h, w = img_rgb.shape[:2]

    # Work at capped resolution (longest side <= 1024) for fast/low-RAM fusion, then upscale panoptic map to (h, w)
    work_scale = min(1.0, 1024.0 / max(h, w))
    wh = max(32, int(round(h * work_scale)))
    ww = max(32, int(round(w * work_scale)))
    area_scale = (wh * ww) / float(max(1, h * w))
    w_min_area = [max(4, int(round(a * area_scale))) for a in min_area]

    views = [(img_rgb, False)]
    if hflip_tta:
        views.append((np.ascontiguousarray(img_rgb[:, ::-1]), True))

    stuff_prob_acc = np.zeros((wh, ww), dtype=np.float32)
    thing_cands = []

    for v_img, is_flip in views:
        cls_probs, mask_low = run_model(model, v_img, eval_size, dev, amp_dtype)  # (Q, 5), (Q, Hm, Wm)

        # 1) Stuff Class 1 (index 0): aggregate at low resolution FIRST, then interpolate 1 single map!
        c0_prob = cls_probs[:, 0]
        stuff_low = (c0_prob[:, None, None] * mask_low).sum(dim=0).clamp(0.0, 1.0)
        stuff_up = F.interpolate(stuff_low[None, None], size=(wh, ww), mode="bilinear", align_corners=False)[0, 0]
        if is_flip:
            stuff_up = torch.flip(stuff_up, dims=[-1])
        stuff_prob_acc += stuff_up.cpu().numpy()

        # 2) Things Classes 2, 3, 4: filter queries by score BEFORE interpolating!
        scores, pred_cls = cls_probs[:, :4].max(dim=-1)
        keep_q = []
        keep_info = []
        for q in range(cls_probs.shape[0]):
            c = int(pred_cls[q].item())
            if c == 0:
                continue
            sc = float(scores[q].item())
            if sc < score_thresh[c] * (0.75 if hflip_tta else 1.0):
                continue
            keep_q.append(q)
            keep_info.append((c, sc))

        if keep_q:
            sel_masks = mask_low[keep_q]  # (K, Hm, Wm) — only K kept queries!
            sel_up = F.interpolate(sel_masks[None], size=(wh, ww), mode="bilinear", align_corners=False)[0]
            if is_flip:
                sel_up = torch.flip(sel_up, dims=[-1])
            sel_np = sel_up.cpu().numpy()
            for idx_k, (c, sc) in enumerate(keep_info):
                m = sel_np[idx_k]
                if int((m >= mask_thresh).sum()) < w_min_area[c]:
                    continue
                thing_cands.append((c + 1, sc, m))

    stuff_prob = stuff_prob_acc / float(len(views))

    if hflip_tta and thing_cands:
        thing_cands.sort(key=lambda x: -x[1])
        fused = []
        used = [False] * len(thing_cands)
        for i in range(len(thing_cands)):
            if used[i]:
                continue
            c_i, sc_i, m_i = thing_cands[i]
            b_i = m_i >= mask_thresh
            area_i = int(b_i.sum())
            used[i] = True
            sum_sc = sc_i
            sum_m = m_i * sc_i
            for j in range(i + 1, len(thing_cands)):
                if used[j] or thing_cands[j][0] != c_i:
                    continue
                b_j = thing_cands[j][2] >= mask_thresh
                inter = int((b_i & b_j).sum())
                if inter == 0:
                    continue
                union = area_i + int(b_j.sum()) - inter
                if inter / max(1, union) >= 0.5:
                    used[j] = True
                    sum_sc += thing_cands[j][1]
                    sum_m += thing_cands[j][2] * thing_cands[j][1]
            avg_sc = sum_sc / float(len(views))
            avg_m = sum_m / max(1e-6, sum_sc)
            if avg_sc >= score_thresh[c_i - 1]:
                fused.append((c_i, avg_sc, avg_m))
        thing_cands = fused

    thing_cands.sort(key=lambda x: -x[1])
    pred_pan = np.zeros((wh, ww), dtype=np.int32)
    pred_id2cat = {}
    next_id = 2

    for cid, sc, m in thing_cands:
        bm = m >= mask_thresh
        orig_area = int(bm.sum())
        if orig_area < w_min_area[cid - 1]:
            continue
        avail = bm & (pred_pan == 0)
        rem_area = int(avail.sum())
        if rem_area < w_min_area[cid - 1] or (rem_area / orig_area) < 0.5:
            continue
        pred_pan[avail] = next_id
        pred_id2cat[next_id] = cid
        next_id += 1

    stuff_m = (stuff_prob >= score_thresh[0]) & (pred_pan == 0)
    if int(stuff_m.sum()) >= w_min_area[0]:
        pred_pan[stuff_m] = 1
        pred_id2cat[1] = 1

    if (wh, ww) != (h, w):
        pred_pan = cv2.resize(pred_pan, (w, h), interpolation=cv2.INTER_NEAREST)
    return pred_pan, pred_id2cat


@torch.no_grad()
def evaluate_dual_pq(model, val_records, eval_size, dev, amp_dtype):
    """Evaluate exact per-image PQ on BOTH Val-Clean and Val-Corrupted."""
    model.eval()
    clean_pqs, corr_pqs = [], []
    per_c_corr = {1: [], 2: [], 3: [], 4: []}

    n_val = len(val_records)
    for idx, rec in enumerate(val_records):
        im, gt_pan, gt_id2cat = load_cached_sample(rec)

        # 1) Clean Val
        p_pan, p_id2cat = predict_single_panoptic(model, im, eval_size=eval_size, dev=dev, amp_dtype=amp_dtype)
        pq_c, _ = compute_image_pq(p_pan, p_id2cat, gt_pan, gt_id2cat)
        clean_pqs.append(pq_c)

        # 2) Corrupted Val (test-matched corruptions); every 5th image becomes a 1024x1024 mosaic of
        #    4 val photos, like the ~20% mosaics in the test set
        if idx % 5 == 4 and n_val >= 4:
            samples = [load_cached_sample(val_records[(idx + k) % n_val]) for k in range(4)]
            im, gt_pan, gt_id2cat = make_mosaic_2x2(samples, 1024, random.Random(30000 + idx))
        c_im, c_gt_pan = apply_val_corruption(im, gt_pan, idx)
        cp_pan, cp_id2cat = predict_single_panoptic(model, c_im, eval_size=eval_size, dev=dev, amp_dtype=amp_dtype)
        pq_corr, pc_dict = compute_image_pq(cp_pan, cp_id2cat, c_gt_pan, gt_id2cat)
        corr_pqs.append(pq_corr)
        for c, vals in pc_dict.items():
            per_c_corr[c].append(vals[0])

    res = {
        "pq_clean": float(np.mean(clean_pqs)),
        "pq_corr": float(np.mean(corr_pqs)),
        "pq_blend": float(0.75 * np.mean(corr_pqs) + 0.25 * np.mean(clean_pqs)),
    }
    for c in (1, 2, 3, 4):
        res[f"c{c}_corr"] = float(np.mean(per_c_corr[c])) if per_c_corr[c] else 0.0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="folder containing train/images, train/annotation.csv")
    ap.add_argument("--folds_csv", default="folds.csv")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--model_name", default="facebook/mask2former-swin-large-ade-panoptic")
    ap.add_argument("--num_queries", type=int, default=200)
    ap.add_argument("--img_size", type=int, default=768)
    ap.add_argument("--eval_size", type=int, default=896)
    ap.add_argument("--epochs", type=int, default=45)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--backbone_lr_mult", type=float, default=0.1)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--mosaic_prob", type=float, default=0.22)
    ap.add_argument("--aug", choices=["test", "v1"], default="test",
                    help="test: corruption pipeline calibrated on the test images; v1: original pipeline")
    ap.add_argument("--eval_every", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="runs/m2f_ade_f0")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--mapping", default=None,
                    help="ADE label -> task class JSON (runs/zs/m2f/mapping.json); keeps the pretrained classifier as a grouped head")
    ap.add_argument("--freeze_backbone", type=int, default=-1,
                    help="-1 train everything; 0 freeze the image encoder; k>0 keep its last k stages/blocks trainable")
    ap.add_argument("--ema_decay", type=float, default=0.995, help="0 disables EMA (saves one model copy of VRAM)")
    ap.add_argument("--frozen_bf16", type=int, default=1, help="store frozen encoder weights in bf16 (VRAM saver)")
    ap.add_argument("--max_masks", type=int, default=140, help="cap on target segments per training crop")
    ap.add_argument("--target_stride", type=int, default=1, help="build target masks at 1/stride resolution (VRAM saver)")
    ap.add_argument("--train_points", type=int, default=0, help="points sampled per mask in loss/matcher (0 = model default 12544)")
    ap.add_argument("--eval_max", type=int, default=0, help="evaluate on at most N val images (0 = all)")
    # Optional Stage-2 Self-Training (Pseudo-Labeling on 401 test images per Overview Section 7)
    ap.add_argument("--pseudo_csv", default=None)
    ap.add_argument("--pseudo_img_dir", default=None)
    # SSD Pre-Cache (eliminates repeated 12MP JPEG + RLE decode bottleneck -> 3-4x faster epochs!)
    ap.add_argument("--cache_dir", default="/content/cache_task4" if os.path.isdir("/content") else "")
    ap.add_argument("--cache_max_side", type=int, default=1280)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    ann_csv = os.path.join(args.data_dir, "train", "annotation.csv")
    img_dir = os.path.join(args.data_dir, "train", "images")
    if not os.path.exists(args.folds_csv):
        build_folds(ann_csv, img_dir, args.folds_csv, n_splits=5, seed=42)

    folds_df = pd.read_csv(args.folds_csv).set_index("image_id")
    ann_df = pd.read_csv(ann_csv)

    train_records, val_records = [], []
    for _, row in ann_df.iterrows():
        img_id = row["image_id"]
        rec = {
            "image_id": img_id,
            "img_path": find_image_path(img_dir, img_id),
            "segs": json.loads(row["segments"]),
        }
        if int(folds_df.loc[img_id, "fold"]) == args.fold:
            val_records.append(rec)
        else:
            train_records.append(rec)

    # Optional Stage-2 Test Pseudo-Labels added strictly to TRAIN fold only (never val!)
    pseudo_records = []
    if args.pseudo_csv and os.path.exists(args.pseudo_csv):
        p_dir = args.pseudo_img_dir or os.path.join(args.data_dir, "test", "images")
        pdf = pd.read_csv(args.pseudo_csv)
        for _, row in pdf.iterrows():
            segs = json.loads(row["segments"])
            if not segs:
                continue
            pseudo_records.append({
                "image_id": row["image_id"],
                "img_path": find_image_path(p_dir, row["image_id"]),
                "segs": segs,
            })
    n_pseudo = len(pseudo_records)

    # Build/reuse fast SSD cache BEFORE initializing CUDA (safe for multiprocess workers!)
    cache_root = args.cache_dir.strip() if args.cache_dir else os.path.join(args.data_dir, "_cache_task4")
    if cache_root and cache_root.lower() != "none":
        gt_cache_dir = os.path.join(cache_root, f"gt_{args.cache_max_side}")
        prepare_ssd_cache(
            train_records + val_records,
            gt_cache_dir,
            max_side=args.cache_max_side,
            jpg_q=96,
            tag="gt",
        )
        if pseudo_records:
            with open(args.pseudo_csv, "rb") as f:
                p_hash = hashlib.md5(f.read()).hexdigest()[:12]
            p_tag = f"pseudo_{p_hash}_{args.cache_max_side}"
            prepare_ssd_cache(
                pseudo_records,
                os.path.join(cache_root, p_tag),
                max_side=args.cache_max_side,
                jpg_q=96,
                tag="pseudo",
            )

    train_records = train_records + pseudo_records
    # Free raw JSON segment lists from RAM once cached on SSD
    for rec in train_records + val_records:
        if rec.get("cache_path") and os.path.exists(rec["cache_path"]):
            rec["segs"] = []

    print(
        f"[Fold {args.fold}] train={len(train_records)} (pseudo={n_pseudo}) | val={len(val_records)} | model={args.model_name}",
        flush=True,
    )

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    use_cuda = dev.startswith("cuda")
    amp_dtype = (
        torch.bfloat16
        if (use_cuda and torch.cuda.get_device_capability()[0] >= 8)
        else torch.float16
    )
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    mapping = json.load(open(args.mapping)) if args.mapping else None
    model = build_model(args.model_name, mapping=mapping, num_queries=args.num_queries)
    fixed = input_size_fixed(model)
    if fixed and args.img_size != fixed:
        print(f"EoMT needs {fixed}x{fixed} inputs: img_size {args.img_size} -> {fixed}", flush=True)
        args.img_size = fixed
    if args.freeze_backbone >= 0:
        freeze_backbone(model, keep_last=args.freeze_backbone,
                        frozen_dtype=torch.bfloat16 if (args.frozen_bf16 and amp_dtype == torch.bfloat16) else None)
    if args.train_points > 0:
        model.criterion.num_points = args.train_points
        model.criterion.matcher.num_points = args.train_points
    model = model.to(dev)
    ema = ModelEMA(model, decay=args.ema_decay) if args.ema_decay > 0 else None

    bb_names = backbone_param_names(model)
    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (backbone_params if name in bb_names else head_params).append(p)

    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": args.lr * args.backbone_lr_mult, "lr_base": args.lr * args.backbone_lr_mult})
    groups.append({"params": head_params, "lr": args.lr, "lr_base": args.lr})
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda and amp_dtype == torch.float16)

    start_epoch = 0
    best_score = -1.0
    global_step = 0
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=dev, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if ema is not None and "ema" in ckpt:
            ema.ema.load_state_dict(ckpt["ema"])
        if "opt" in ckpt:
            opt.load_state_dict(ckpt["opt"])
        start_epoch = int(ckpt.get("epoch", 0))
        best_score = float(ckpt.get("best_score", -1.0))
        global_step = int(ckpt.get("global_step", 0))
        print(f"Resumed from {args.resume}: epoch={start_epoch} best_score={best_score:.4f}", flush=True)

    ds = PanopticTrainDataset(train_records, img_size=args.img_size, mosaic_prob=args.mosaic_prob, aug=args.aug,
                              max_masks=args.max_masks, target_stride=args.target_stride)
    dl = DataLoader(
        ds,
        batch_size=args.bs,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate_m2f,
        pin_memory=use_cuda,
        drop_last=True,
        persistent_workers=(args.workers > 0),
        generator=torch.Generator().manual_seed(args.seed + start_epoch),
    )

    total_opt_steps = max(1, (len(dl) // args.grad_accum) * args.epochs)
    warm_steps = max(10, int(0.08 * total_opt_steps))

    def set_lr(step):
        if step < warm_steps:
            mult = float(step + 1) / float(warm_steps)
        else:
            prog = min(1.0, (step - warm_steps) / max(1, total_opt_steps - warm_steps))
            mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = g["lr_base"] * mult

    log = open(os.path.join(args.out, "log.txt"), "a")
    t0 = time.time()

    for epoch in range(start_epoch, args.epochs):
        model.train()
        opt.zero_grad(set_to_none=True)
        ep_loss = 0.0
        n_batches = 0

        for b_idx, (pv, pm, m_lbls, c_lbls) in enumerate(dl):
            pv = pv.to(dev, non_blocking=True)
            pm = pm.to(dev, non_blocking=True)
            m_lbls = [m.to(dev, non_blocking=True) for m in m_lbls]
            c_lbls = [c.to(dev, non_blocking=True) for c in c_lbls]

            with torch.autocast("cuda", dtype=amp_dtype, enabled=use_cuda):
                out = model_forward(model, pv, pixel_mask=pm, mask_labels=m_lbls, class_labels=c_lbls)
                loss = out.loss / float(args.grad_accum)

            if torch.isnan(loss) or torch.isinf(loss):
                opt.zero_grad(set_to_none=True)
                continue

            if use_cuda:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            ep_loss += float(loss.item()) * args.grad_accum
            n_batches += 1

            if (b_idx + 1) % args.grad_accum == 0 or (b_idx + 1) == len(dl):
                set_lr(global_step)
                if use_cuda:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1
                if ema is not None:
                    ema.update(model, global_step)

        avg_loss = ep_loss / max(1, n_batches)
        msg = f"Epoch {epoch + 1:02d}/{args.epochs} | loss={avg_loss:.4f} | lr={opt.param_groups[-1]['lr']:.2e} | {time.time() - t0:.0f}s"
        print(msg, flush=True)
        log.write(msg + "\n")
        log.flush()

        meta = {"model_name": args.model_name, "num_queries": args.num_queries, "mapping": mapping}
        is_last = (epoch + 1) == args.epochs
        if (epoch + 1) % args.eval_every == 0 or is_last:
            if use_cuda:
                torch.cuda.empty_cache()
            if val_records:
                ev_recs = val_records[: args.eval_max] if args.eval_max > 0 else val_records
                m_raw = evaluate_dual_pq(model, ev_recs, args.eval_size, dev, amp_dtype)
                m_ema = evaluate_dual_pq(ema.ema, ev_recs, args.eval_size, dev, amp_dtype) if ema is not None else None
                use_ema = m_ema is not None and m_ema["pq_blend"] >= m_raw["pq_blend"]
                m = m_ema if use_ema else m_raw
                tag = "ema" if use_ema else "raw"
                ev_msg = (
                    f"EVAL ep {epoch + 1:02d} [{tag}] "
                    f"pq_corr={m['pq_corr']:.4f} pq_clean={m['pq_clean']:.4f} blend={m['pq_blend']:.4f} "
                    f"| c1={m['c1_corr']:.3f} c2={m['c2_corr']:.3f} c3={m['c3_corr']:.3f} c4={m['c4_corr']:.3f}"
                )
                print(ev_msg, flush=True)
                log.write(ev_msg + "\n")
                log.flush()

                # best.pt first: last.pt must carry the updated best_score for --resume
                if m["pq_blend"] > best_score:
                    best_score = m["pq_blend"]
                    best_sd = ema.ema.state_dict() if use_ema else model.state_dict()
                    torch.save({"model": best_sd, "epoch": epoch + 1, "metrics": m, **meta},
                               os.path.join(args.out, "best.pt"))

            torch.save(
                {
                    "model": model.state_dict(),
                    "ema": ema.ema.state_dict() if ema is not None else None,
                    "opt": opt.state_dict(),
                    "epoch": epoch + 1,
                    "global_step": global_step,
                    "best_score": best_score,
                    **meta,
                },
                os.path.join(args.out, "last.pt"),
            )
            if not val_records:  # full-data run: the deliverable is the (EMA) weights of the latest epoch
                final_sd = ema.ema.state_dict() if ema is not None else model.state_dict()
                torch.save({"model": final_sd, "epoch": epoch + 1, **meta}, os.path.join(args.out, "final.pt"))

    json.dump(vars(args), open(os.path.join(args.out, "args.json"), "w"), indent=2)
    log.close()


if __name__ == "__main__":
    main()
