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


def add_pixel_noise(img: np.ndarray, sigma: float, np_rng: np.random.Generator) -> np.ndarray:
    """Independent per-pixel, per-channel Gaussian noise (what the Task-4 test images carry)."""
    f = img.astype(np.float32) + np_rng.normal(0.0, sigma, size=img.shape).astype(np.float32)
    return np.clip(f, 0, 255).astype(np.uint8)


def apply_test_corruptions(img: np.ndarray, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    """Training corruption pipeline calibrated on the 401 test images (measured on 2026-12-05):
    ~63% carry per-channel pixel noise with residual std ~45-55 at native resolution (less after the
    model's down-scaling), ~38% a strong green/blue/sepia cast, many are motion/defocus blurred, test is
    darker than train (mean 91 vs 117), ~2.5% grayscale. Order follows the look of the test images:
    blur first, colour after, sharp pixel noise last."""
    if rng.random() < 0.12:
        return img
    out = img
    u = rng.random()
    if u < 0.30:
        out = apply_motion_blur(out, rng.choice([5, 7, 9, 13, 17, 21, 27]), rng.uniform(0.0, 180.0))
    elif u < 0.48:
        k = rng.choice([3, 5, 7, 9, 11])
        out = cv2.GaussianBlur(out, (k, k), 0)
    if rng.random() < 0.12:  # low resolution source, before the noise
        h, w = out.shape[:2]
        s = rng.uniform(0.3, 0.7)
        out = cv2.resize(cv2.resize(out, (max(16, int(w * s)), max(16, int(h * s))), interpolation=cv2.INTER_AREA),
                         (w, h), interpolation=cv2.INTER_LINEAR)
    u = rng.random()
    if u < 0.05:
        out = apply_grayscale(out)
    elif u < 0.50:
        out = apply_color_cast_and_lighting(out, rng)
    elif u < 0.70:  # darker exposure only
        f = np.power(out.astype(np.float32) / 255.0, rng.uniform(1.3, 2.4)) * 255.0
        out = np.clip(f, 0, 255).astype(np.uint8)
    if rng.random() < 0.62:
        sigma = 8.0 + 52.0 * math.sqrt(rng.random())  # 8..60, weighted toward heavy noise
        out = add_pixel_noise(out, sigma, np_rng)
        if rng.random() < 0.08:
            sp_p = rng.uniform(0.002, 0.02)
            uu = np_rng.random(out.shape[:2])
            out = out.copy()
            out[uu < sp_p * 0.5] = 0
            out[uu > 1.0 - sp_p * 0.5] = 255
    return out


def apply_photometric_corruptions(img: np.ndarray, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    """Original (uncalibrated) stochastic corruption pipeline; kept for reproducing old runs."""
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


def make_mosaic_2x2(samples, out_size: int, rng: random.Random, center_range=(0.3, 0.7)):
    """Stitch 4 (img, pan, id2cat) samples into a 2x2 mosaic around a random centre, like the
    1024x1024 test mosaics (YOLO-style: full-length seams, uneven tiles). Each photo is scaled to
    cover its cell (aspect kept) and randomly cropped. Stuff (1) is merged into segment ID 1."""
    cy = int(round(out_size * rng.uniform(*center_range)))
    cx = int(round(out_size * rng.uniform(*center_range)))
    canvas_img = np.zeros((out_size, out_size, 3), dtype=np.uint8)
    canvas_pan = np.zeros((out_size, out_size), dtype=np.int32)
    merged_id2cat = {}
    has_stuff = False
    next_id = 2

    cells = [(0, cy, 0, cx), (0, cy, cx, out_size), (cy, out_size, 0, cx), (cy, out_size, cx, out_size)]
    for (img, pan, id2cat), (y0, y1, x0, x1) in zip(samples, cells):
        ch, cw = y1 - y0, x1 - x0
        h, w = img.shape[:2]
        s = max(ch / h, cw / w)
        nh, nw = max(ch, int(round(h * s))), max(cw, int(round(w * s)))
        im_r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        pan_r = cv2.resize(pan.astype(np.int32), (nw, nh), interpolation=cv2.INTER_NEAREST)
        oy, ox = rng.randint(0, nh - ch), rng.randint(0, nw - cw)
        im_r, pan_r = im_r[oy:oy + ch, ox:ox + cw], pan_r[oy:oy + ch, ox:ox + cw]
        canvas_img[y0:y1, x0:x1] = im_r

        sub_pan = np.zeros((ch, cw), dtype=np.int32)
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
        canvas_pan[y0:y1, x0:x1] = sub_pan

    if has_stuff:
        merged_id2cat[1] = 1
    return canvas_img, canvas_pan, merged_id2cat


def apply_geometric_lsj(img: np.ndarray, pan: np.ndarray, out_size: int, rng: random.Random):
    """Large-Scale Jittering (LSJ) + HFlip + VFlip/180-deg rotation (matching upside-down test images)."""
    # Horizontal flip
    if rng.random() < 0.50:
        img = np.ascontiguousarray(img[:, ::-1])
        pan = np.ascontiguousarray(pan[:, ::-1])

    # 180-deg rotation: rare in test (zero-shot ceiling/floor probe found almost none), so keep it rare
    if rng.random() < 0.05:
        img = np.ascontiguousarray(img[::-1, ::-1])
        pan = np.ascontiguousarray(pan[::-1, ::-1])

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


def apply_val_corruption(img: np.ndarray, pan: np.ndarray, idx: int, rot_every: int = 10):
    """Deterministic test-like corruption for Val-Corrupted PQ: the calibrated training pipeline,
    seeded per image, plus a 180-degree turn for every `rot_every`-th image."""
    rng = random.Random(10000 + idx)
    np_rng = np.random.default_rng(20000 + idx)
    if rot_every and idx % rot_every == 3:
        img = np.ascontiguousarray(img[::-1, ::-1])
        pan = np.ascontiguousarray(pan[::-1, ::-1])
    return apply_test_corruptions(img, rng, np_rng), pan


def apply_val_corruption_v1(img: np.ndarray, pan: np.ndarray, idx: int):
    """Original deterministic corruption benchmark (6 fixed modes); kept for comparing old runs."""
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
