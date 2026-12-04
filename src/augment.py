"""Test-Matched Corruption & Anti-Overfitting Augmentation Suite for Datavidia 11.0 Task-4.

Directly engineered from EDA of test.csv images ("Foto-foto Aufar"):
  * Upside-down (180 deg rotation / vertical flip)
  * 2x2 Mosaic grids (4 rooms stitched together)
  * Heavy RGB Gaussian / Salt-and-Pepper noise + strong color casts (green/blue/cyan)
  * Heavy directional Motion Blur + Defocus Blur
  * Grayscale & extreme low-light / dark exposure
  * Large-Scale Jittering (LSJ) to prevent overfitting on 302 training images

Also provides a deterministic `apply_val_corruption()` for Val-Corrupted PQ evaluation.
"""
import math
import random
import cv2
import numpy as np


def apply_motion_blur(img: np.ndarray, ksize: int, angle_deg: float) -> np.ndarray:
    ksize = max(3, int(ksize) | 1)
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = 1.0
    M = cv2.getRotationMatrix2D((ksize / 2.0 - 0.5, ksize / 2.0 - 0.5), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, M, (ksize, ksize))
    s = kernel.sum()
    if s > 0:
        kernel /= s
    return cv2.filter2D(img, -1, kernel)


def apply_heavy_noise(img: np.ndarray, rng: random.Random, np_rng: np.random.Generator, strength="medium") -> np.ndarray:
    f = img.astype(np.float32)
    if strength == "heavy":
        sigma = rng.uniform(30.0, 68.0)
    elif strength == "mild":
        sigma = rng.uniform(8.0, 22.0)
    else:
        sigma = rng.uniform(18.0, 48.0)
    noise = np_rng.normal(0.0, sigma, size=f.shape).astype(np.float32)
    f = f + noise
    # Optional salt-and-pepper speckles
    if rng.random() < 0.35:
        sp_p = rng.uniform(0.005, 0.04)
        u = np_rng.random(f.shape[:2])
        f[u < sp_p * 0.5] = 0.0
        f[u > 1.0 - sp_p * 0.5] = 255.0
    return np.clip(f, 0, 255).astype(np.uint8)


def apply_color_cast_and_lighting(img: np.ndarray, rng: random.Random) -> np.ndarray:
    f = img.astype(np.float32)
    # Channel multipliers & tint (replicates green / blue / cyan casts in test)
    if rng.random() < 0.65:
        gains = np.array([rng.uniform(0.55, 1.35) for _ in range(3)], dtype=np.float32)
        shifts = np.array([rng.uniform(-35.0, 35.0) for _ in range(3)], dtype=np.float32)
        f = f * gains[None, None, :] + shifts[None, None, :]
    # Low-light / dark gamma or bright overexposure
    if rng.random() < 0.55:
        gamma = rng.uniform(1.4, 2.7) if rng.random() < 0.7 else rng.uniform(0.45, 0.75)
        f = np.clip(f, 0, 255) / 255.0
        f = np.power(f, gamma) * 255.0
    # Contrast jitter
    if rng.random() < 0.45:
        alpha = rng.uniform(0.55, 1.45)
        mean = f.mean(axis=(0, 1), keepdims=True)
        f = (f - mean) * alpha + mean
    return np.clip(f, 0, 255).astype(np.uint8)


def apply_grayscale(img: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return np.stack([g, g, g], axis=-1)


def apply_photometric_corruptions(img: np.ndarray, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    """Stochastic test-matched corruption pipeline for training (keeps 20% clean)."""
    if rng.random() < 0.20:
        # Clean / mild brightness jitter only
        f = img.astype(np.float32) * rng.uniform(0.88, 1.12)
        return np.clip(f, 0, 255).astype(np.uint8)

    out = img.copy()
    # 1. Color cast / low-light / grayscale
    u_col = rng.random()
    if u_col < 0.16:
        out = apply_grayscale(out)
    elif u_col < 0.72:
        out = apply_color_cast_and_lighting(out, rng)

    # 2. Motion blur or Gaussian/defocus blur
    u_blur = rng.random()
    if u_blur < 0.30:
        k = rng.choice([7, 9, 13, 17, 21, 27])
        ang = rng.uniform(0.0, 180.0)
        out = apply_motion_blur(out, k, ang)
    elif u_blur < 0.44:
        k = rng.choice([3, 5, 7, 9])
        out = cv2.GaussianBlur(out, (k, k), 0)

    # 3. Heavy RGB noise / speckles
    if rng.random() < 0.38:
        strength = "heavy" if rng.random() < 0.45 else "medium"
        out = apply_heavy_noise(out, rng, np_rng, strength=strength)

    # 4. Downscale-upscale / JPEG compression degradation
    if rng.random() < 0.18:
        h, w = out.shape[:2]
        scale = rng.uniform(0.35, 0.70)
        small = cv2.resize(out, (max(32, int(w * scale)), max(32, int(h * scale))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    return out


def make_mosaic_2x2(samples, out_size: int, rng: random.Random):
    """Stitch 4 (img, pan, id2cat) samples into a 2x2 mosaic (matching test 2x2 grids).
    Merges Stuff class (1) into segment ID 1; keeps all Thing instances uniquely numbered.
    """
    half = out_size // 2
    canvas_img = np.zeros((out_size, out_size, 3), dtype=np.uint8)
    canvas_pan = np.zeros((out_size, out_size), dtype=np.int32)
    merged_id2cat = {}
    has_stuff = False
    next_id = 2

    coords = [(0, 0), (0, half), (half, 0), (half, half)]
    for (img, pan, id2cat), (y0, x0) in zip(samples, coords):
        im_r = cv2.resize(img, (half, half), interpolation=cv2.INTER_LINEAR)
        pan_r = cv2.resize(pan.astype(np.int32), (half, half), interpolation=cv2.INTER_NEAREST)
        canvas_img[y0:y0 + half, x0:x0 + half] = im_r

        sub_pan = np.zeros((half, half), dtype=np.int32)
        for sid, cid in id2cat.items():
            m = (pan_r == sid)
            if not m.any():
                continue
            if cid == 1:
                sub_pan[m] = 1
                has_stuff = True
            else:
                sub_pan[m] = next_id
                merged_id2cat[next_id] = cid
                next_id += 1
        canvas_pan[y0:y0 + half, x0:x0 + half] = sub_pan

    if has_stuff:
        merged_id2cat[1] = 1
    return canvas_img, canvas_pan, merged_id2cat


def apply_geometric_lsj(img: np.ndarray, pan: np.ndarray, out_size: int, rng: random.Random):
    """Large-Scale Jittering (LSJ) + HFlip + VFlip/180-deg rotation (matching upside-down test images)."""
    # Horizontal flip
    if rng.random() < 0.50:
        img = np.ascontiguousarray(img[:, ::-1])
        pan = np.ascontiguousarray(pan[:, ::-1])

    # Vertical flip or 180-deg rotation (matches upside-down test photos like t_0)
    u_ori = rng.random()
    if u_ori < 0.18:
        img = np.ascontiguousarray(img[::-1, ::-1])  # 180 deg
        pan = np.ascontiguousarray(pan[::-1, ::-1])
    elif u_ori < 0.26:
        img = np.ascontiguousarray(img[::-1, :])     # vertical flip
        pan = np.ascontiguousarray(pan[::-1, :])

    # Large-Scale Jittering: scale longest side to [0.65, 1.45] * out_size, then random crop/pad
    h, w = img.shape[:2]
    scale = rng.uniform(0.65, 1.45) * out_size / max(h, w)
    nh = max(32, int(round(h * scale)))
    nw = max(32, int(round(w * scale)))
    img_r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    pan_r = cv2.resize(pan.astype(np.int32), (nw, nh), interpolation=cv2.INTER_NEAREST)

    # Crop or pad to (out_size, out_size)
    out_img = np.zeros((out_size, out_size, 3), dtype=np.uint8)
    out_pan = np.zeros((out_size, out_size), dtype=np.int32)

    ch = min(nh, out_size)
    cw = min(nw, out_size)
    y_src = rng.randint(0, nh - ch) if nh > ch else 0
    x_src = rng.randint(0, nw - cw) if nw > cw else 0
    y_dst = rng.randint(0, out_size - ch) if out_size > ch else 0
    x_dst = rng.randint(0, out_size - cw) if out_size > cw else 0

    out_img[y_dst:y_dst + ch, x_dst:x_dst + cw] = img_r[y_src:y_src + ch, x_src:x_src + cw]
    out_pan[y_dst:y_dst + ch, x_dst:x_dst + cw] = pan_r[y_src:y_src + ch, x_src:x_src + cw]
    return out_img, out_pan


def apply_val_corruption(img: np.ndarray, pan: np.ndarray, idx: int):
    """Deterministic test-matched corruption benchmark for Val-Corrupted PQ (anti-overfitting)."""
    rng = random.Random(10000 + idx)
    np_rng = np.random.default_rng(20000 + idx)
    mode = idx % 6
    out_img = img.copy()
    out_pan = pan.copy()

    if mode == 0:
        # Heavy RGB noise + green/cyan color cast (matches test_0251, t_1)
        out_img = apply_color_cast_and_lighting(out_img, rng)
        out_img = apply_heavy_noise(out_img, rng, np_rng, strength="heavy")
    elif mode == 1:
        # Heavy motion blur (matches test_0489)
        out_img = apply_motion_blur(out_img, ksize=19, angle_deg=rng.uniform(0, 180))
    elif mode == 2:
        # Upside-down 180 deg + motion blur (matches t_0)
        out_img = np.ascontiguousarray(out_img[::-1, ::-1])
        out_pan = np.ascontiguousarray(out_pan[::-1, ::-1])
        out_img = apply_motion_blur(out_img, ksize=13, angle_deg=rng.uniform(0, 180))
    elif mode == 3:
        # Grayscale + motion blur (matches t_3)
        out_img = apply_grayscale(out_img)
        out_img = apply_motion_blur(out_img, ksize=15, angle_deg=rng.uniform(0, 180))
    elif mode == 4:
        # Dark blue low-light cast + mild noise (matches t_2)
        f = out_img.astype(np.float32)
        f *= np.array([0.55, 0.72, 1.05], dtype=np.float32)[None, None, :]
        f = np.power(np.clip(f, 0, 255) / 255.0, 2.0) * 255.0
        out_img = apply_heavy_noise(np.clip(f, 0, 255).astype(np.uint8), rng, np_rng, strength="mild")
    else:
        # Clean / mild lighting shift (represents cleaner test photos)
        f = out_img.astype(np.float32) * rng.uniform(0.85, 1.15)
        out_img = np.clip(f, 0, 255).astype(np.uint8)

    return out_img, out_pan
