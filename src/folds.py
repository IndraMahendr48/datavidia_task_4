"""Leak-Free 5-Fold Stratified Group CV for Datavidia 11.0 Task-4.

Groups near-duplicate / same-room photos (e.g. same room captured from multiple angles)
into the SAME fold using perceptual dHash + HSV color histogram clustering, then stratifies
groups across 5 folds by class presence (especially rare Class 3) and instance density.
"""
import glob
import json
import os
import cv2
import numpy as np
import pandas as pd


def compute_image_signature(img_path: str):
    im = cv2.imread(img_path)
    if im is None:
        return None, None
    # 1. 64-bit difference hash (dHash)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    dhash = (small[:, 1:] > small[:, :-1]).flatten().astype(np.uint8)
    # 2. Normalized HSV color histogram (8x8x4 = 256 bins)
    hsv = cv2.cvtColor(cv2.resize(im, (160, 160)), cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 8, 4], [0, 180, 0, 256, 0, 256]).flatten()
    hist = hist / (np.linalg.norm(hist) + 1e-8)
    return dhash, hist


def find_image_path(img_dir: str, image_id: str) -> str:
    for ext in (".jpg", ".png", ".jpeg", ".JPG", ".PNG"):
        p = os.path.join(img_dir, image_id + ext)
        if os.path.exists(p):
            return p
    cands = glob.glob(os.path.join(img_dir, image_id + ".*"))
    if cands:
        return cands[0]
    raise FileNotFoundError(f"Image not found for {image_id} in {img_dir}")


def build_folds(ann_csv: str, img_dir: str, out_csv: str, n_splits: int = 5, seed: int = 42):
    ann = pd.read_csv(ann_csv)
    n = len(ann)
    image_ids = ann["image_id"].tolist()

    # Extract per-image class presence & density metadata
    meta = []
    dhashes, hists = [], []
    has_imgs = os.path.isdir(img_dir) and len(os.listdir(img_dir)) > 0

    for idx, row in ann.iterrows():
        segs = json.loads(row["segments"])
        cats = set(int(s["category_id"]) for s in segs)
        meta.append({
            "image_id": row["image_id"],
            "n_segs": len(segs),
            "has_c1": int(1 in cats),
            "has_c2": int(2 in cats),
            "has_c3": int(3 in cats),
            "has_c4": int(4 in cats),
            "combo": "".join(str(c) for c in sorted(cats)),
        })
        if has_imgs:
            try:
                p = find_image_path(img_dir, row["image_id"])
                dh, hs = compute_image_signature(p)
            except FileNotFoundError:
                dh, hs = None, None
            dhashes.append(dh)
            hists.append(hs)

    # Union-Find to cluster near-duplicate / same-room images
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    if has_imgs and all(h is not None for h in hists):
        dh_mat = np.stack(dhashes)  # (N, 64)
        hs_mat = np.stack(hists)    # (N, 256)
        sim_mat = hs_mat @ hs_mat.T
        for i in range(n):
            # Hamming distance on dHash
            hd = np.sum(dh_mat[i + 1:] != dh_mat[i], axis=1)
            for off in np.where((hd <= 10) | (sim_mat[i, i + 1:] >= 0.94))[0]:
                union(i, i + 1 + int(off))

    groups = {}
    for i in range(n):
        g = find(i)
        groups.setdefault(g, []).append(i)

    # Greedy balanced stratified assignment of groups to n_splits folds
    rng = np.random.RandomState(seed)
    group_list = list(groups.values())
    rng.shuffle(group_list)
    # Sort largest groups + rare-class groups first for optimal balance
    group_list.sort(key=lambda g: (-len(g), -sum(meta[i]["has_c3"] == 0 for i in g), -sum(meta[i]["n_segs"] for i in g)))

    fold_counts = np.zeros(n_splits, dtype=np.int64)
    fold_c3 = np.zeros(n_splits, dtype=np.int64)
    fold_segs = np.zeros(n_splits, dtype=np.float64)
    folds = np.full(n, -1, dtype=np.int64)

    for g in group_list:
        g_sz = len(g)
        g_c3 = sum(meta[i]["has_c3"] for i in g)
        g_segs = sum(meta[i]["n_segs"] for i in g)
        # Score each fold by balance of image count, Class-3 presence, and total segments
        best_f = min(
            range(n_splits),
            key=lambda f: (
                fold_counts[f] + g_sz * 0.5,
                fold_c3[f] + g_c3 * 0.5,
                (fold_segs[f] + g_segs * 0.5) / 100.0,
            ),
        )
        for i in g:
            folds[i] = best_f
        fold_counts[best_f] += g_sz
        fold_c3[best_f] += g_c3
        fold_segs[best_f] += g_segs

    df = pd.DataFrame(meta)
    df["group_id"] = [find(i) for i in range(n)]
    df["fold"] = folds
    df.to_csv(out_csv, index=False)

    n_multi = sum(1 for g in group_list if len(g) > 1)
    print(f"Saved {out_csv}: {n} images, {len(group_list)} groups ({n_multi} multi-image room clusters)")
    for f in range(n_splits):
        sub = df[df["fold"] == f]
        print(f"  Fold {f}: n={len(sub):2d} | c3={sub.has_c3.mean():.1%} | c4={sub.has_c4.mean():.1%} | mean_segs={sub.n_segs.mean():.1f}")
    return df


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--img_dir", default="")
    ap.add_argument("--out", default="folds.csv")
    ap.add_argument("--splits", type=int, default=5)
    args = ap.parse_args()
    build_folds(args.ann, args.img_dir, args.out, args.splits)
