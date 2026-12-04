"""Exact Panoptic Quality (PQ) metric, fast COCO uncompressed RLE encode/decode,
and strict submission validator for Datavidia 11.0 Task-4.
"""
import json
import numpy as np
import pandas as pd

STUFF_CLASSES = {1}
THING_CLASSES = {2, 3, 4}
ALL_CLASSES = (1, 2, 3, 4)


def encode_rle(mask: np.ndarray) -> list:
    """Fast vectorized COCO uncompressed RLE (column-major / Fortran order, starts with 0-run).
    Matches the exact reference implementation in Datavidia_Task4_Overview.md.
    """
    pixels = (mask > 0).astype(np.uint8).T.reshape(-1)
    n = pixels.size
    if n == 0:
        return [0]
    # Find indices where value changes
    diffs = np.flatnonzero(pixels[1:] != pixels[:-1]) + 1
    starts = np.concatenate(([0], diffs))
    lengths = np.diff(np.concatenate((starts, [n])))
    counts = lengths.tolist()
    # RLE must always start with count of 0s (outside mask)
    if pixels[0] == 1:
        counts.insert(0, 0)
    return counts


def decode_rle(seg: dict) -> np.ndarray:
    """Decode COCO uncompressed RLE dict {'size': [h, w], 'counts': [...]} -> (h, w) uint8 mask."""
    h, w = seg["size"]
    counts = seg["counts"]
    arr = np.zeros(h * w, dtype=np.uint8)
    pos = 0
    val = 0
    for c in counts:
        if val == 1 and c > 0:
            arr[pos:pos + c] = 1
        pos += c
        val = 1 - val
    return arr.reshape((w, h)).T


def segments_to_panoptic(segs: list, h: int, w: int):
    """Convert list of segment dicts into (panoptic_id_map, id_to_cat) for fast exact PQ."""
    pan = np.zeros((h, w), dtype=np.int32)
    id_to_cat = {}
    for idx, s in enumerate(segs, start=1):
        m = decode_rle(s["segmentation"])
        pan[m > 0] = idx
        id_to_cat[idx] = int(s["category_id"])
    return pan, id_to_cat


def compute_image_pq(pred_pan: np.ndarray, pred_id2cat: dict,
                     gt_pan: np.ndarray, gt_id2cat: dict):
    """Compute exact per-image Panoptic Quality (PQ) matching Overview Section 4.

    - Matching one-to-one per class c only when IoU(p, g) > 0.5.
      (Since masks within pred and within gt are non-overlapping, IoU > 0.5 uniquely pairs
      at most one pred segment to each gt segment!)
    - Per-class PQ_c = sum_TP IoU / (TP + 0.5*FP + 0.5*FN).
    - Image PQ = mean(PQ_c) across all classes present in GT or Pred.
    - If both GT and Pred are completely empty -> image PQ = 1.0.

    Returns:
        pq_img (float), per_class_dict ({c: (pq_c, tp, fp, fn, iou_sum)})
    """
    gt_cats = set(gt_id2cat.values())
    pred_cats = set(pred_id2cat.values())
    active_cats = gt_cats | pred_cats
    if not active_cats:
        return 1.0, {}

    # Compute areas in O(H*W)
    max_p = int(pred_pan.max())
    max_g = int(gt_pan.max())
    p_areas = np.bincount(pred_pan.ravel(), minlength=max_p + 1)
    g_areas = np.bincount(gt_pan.ravel(), minlength=max_g + 1)

    # Compute pairwise intersections only on pixels where both pred > 0 and gt > 0
    both = (pred_pan > 0) & (gt_pan > 0)
    inter_map = {}
    if both.any():
        p_b = pred_pan[both].astype(np.int64)
        g_b = gt_pan[both].astype(np.int64)
        stride = max_g + 1
        keys = p_b * stride + g_b
        uniq, cnts = np.unique(keys, return_counts=True)
        for k, cnt in zip(uniq.tolist(), cnts.tolist()):
            pid = k // stride
            gid = k % stride
            if pred_id2cat.get(pid) == gt_id2cat.get(gid):
                inter_map[(pid, gid)] = cnt

    # Count segments per class
    p_by_c = {c: 0 for c in active_cats}
    for pid, c in pred_id2cat.items():
        if p_areas[pid] > 0:
            p_by_c[c] = p_by_c.get(c, 0) + 1
    g_by_c = {c: 0 for c in active_cats}
    for gid, c in gt_id2cat.items():
        if g_areas[gid] > 0:
            g_by_c[c] = g_by_c.get(c, 0) + 1

    tp_c = {c: 0 for c in active_cats}
    iou_c = {c: 0.0 for c in active_cats}
    matched_p = set()
    matched_g = set()

    for (pid, gid), inter in inter_map.items():
        union = int(p_areas[pid]) + int(g_areas[gid]) - inter
        if union <= 0:
            continue
        iou = inter / union
        if iou > 0.5:
            if pid not in matched_p and gid not in matched_g:
                matched_p.add(pid)
                matched_g.add(gid)
                c = gt_id2cat[gid]
                tp_c[c] += 1
                iou_c[c] += iou

    per_class = {}
    pqs = []
    for c in sorted(active_cats):
        tp = tp_c[c]
        fp = p_by_c[c] - tp
        fn = g_by_c[c] - tp
        denom = tp + 0.5 * fp + 0.5 * fn
        pq = (iou_c[c] / denom) if denom > 0 else 1.0
        per_class[c] = (pq, tp, fp, fn, iou_c[c])
        pqs.append(pq)

    return float(np.mean(pqs)), per_class


def panoptic_to_segments(pan: np.ndarray, id_to_cat: dict) -> list:
    """Convert non-overlapping panoptic id map -> valid JSON-serializable segment list.
    Merges all pixels of Stuff class (1) into at most 1 segment, skips empty masks.
    """
    h, w = pan.shape
    segs = []
    # Merge Class 1 (Stuff) into single mask
    stuff_mask = np.zeros((h, w), dtype=np.uint8)
    for sid, cid in id_to_cat.items():
        if cid in STUFF_CLASSES:
            stuff_mask[pan == sid] = 1
    if stuff_mask.any():
        segs.append({
            "category_id": 1,
            "segmentation": {"size": [int(h), int(w)], "counts": encode_rle(stuff_mask)},
        })
    # Individual Thing instances (Classes 2, 3, 4)
    for sid, cid in id_to_cat.items():
        if cid in THING_CLASSES:
            m = (pan == sid)
            if m.any():
                segs.append({
                    "category_id": int(cid),
                    "segmentation": {"size": [int(h), int(w)], "counts": encode_rle(m)},
                })
    return segs


def validate_submission(sub_path: str, sample_path: str, img_sizes: dict = None):
    """Strict submission validator matching Overview Section 5."""
    sub = pd.read_csv(sub_path)
    sam = pd.read_csv(sample_path)
    assert list(sub.columns) == ["image_id", "segments"], f"Bad columns: {list(sub.columns)}"
    assert len(sub) == len(sam), f"Row count mismatch: {len(sub)} vs {len(sam)}"
    assert (sub["image_id"].values == sam["image_id"].values).all(), "image_id order mismatch!"
    assert sub.isna().sum().sum() == 0, "NaNs found!"

    total_segs = 0
    for idx, row in sub.iterrows():
        img_id = row["image_id"]
        segs = json.loads(row["segments"])
        assert isinstance(segs, list), f"{img_id}: segments not list"
        if not segs:
            continue
        c1_cnt = 0
        occ = None
        for s in segs:
            cid = int(s["category_id"])
            assert cid in (1, 2, 3, 4), f"{img_id}: invalid category_id {cid}"
            if cid == 1:
                c1_cnt += 1
            seg = s["segmentation"]
            h, w = seg["size"]
            if img_sizes and img_id in img_sizes:
                eh, ew = img_sizes[img_id]
                assert (h, w) == (eh, ew), f"{img_id}: size {(h,w)} != expected {(eh,ew)}"
            counts = seg["counts"]
            assert sum(counts) == h * w, f"{img_id}: RLE sum {sum(counts)} != {h*w}"
            area = sum(counts[1::2])
            assert area > 0, f"{img_id}: empty mask found!"
            if occ is None:
                occ = np.zeros((h, w), dtype=np.uint8)
            m = decode_rle(seg)
            assert not ((occ > 0) & (m > 0)).any(), f"{img_id}: overlapping masks!"
            occ |= m
            total_segs += 1
        assert c1_cnt <= 1, f"{img_id}: multiple Class 1 (Stuff) segments ({c1_cnt})!"
    print(f"Submission {sub_path} PASSED all strict checks! ({len(sub)} imgs, {total_segs} total segs)")
