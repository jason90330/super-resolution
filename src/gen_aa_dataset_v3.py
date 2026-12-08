import os
import glob
import math
import time
import random
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2

from gen_aa_dataset_v2 import (
    _srgb_to_lin,
    _lin_to_srgb,
    _smooth_coverage_from_sdf,
    _sdf_polygon,
)


def _sample_real_crop(img_paths: list[str], size: int, rng: random.Random) -> np.ndarray:
    """Loads a random high-edge-energy crop of shape (size, size, 3) float32 [0,1] BGR."""
    for _ in range(5):
        p = img_paths[rng.randint(0, len(img_paths) - 1)]
        im = cv2.imread(p, cv2.IMREAD_COLOR)
        if im is None:
            continue
        h, w = im.shape[:2]
        if h < size or w < size:
            im = cv2.resize(im, (max(w, size), max(h, size)), interpolation=cv2.INTER_AREA)
            h, w = im.shape[:2]
        # Pick best of 2 random crops by gradient energy
        best_crop, best_e = None, -1.0
        for _ in range(2):
            y = rng.randint(0, h - size)
            x = rng.randint(0, w - size)
            c = im[y : y + size, x : x + size]
            e = float(np.abs(c[::4, 1::4].astype(np.float32) - c[::4, :-1:4].astype(np.float32)).mean())
            if e > best_e:
                best_e, best_crop = e, c
        return best_crop.astype(np.float32) / 255.0
    return np.full((size, size, 3), 0.2, dtype=np.float32)


def _darken_real(img_f: np.ndarray, rng: random.Random, scale_range=(0.12, 0.42), gamma_range=(1.8, 3.2)) -> np.ndarray:
    g = rng.uniform(*gamma_range)
    s = rng.uniform(*scale_range)
    return np.clip(np.power(np.clip(img_f, 0.0, 1.0), g) * s, 0.0, 1.0)


def _blend_textures_linear(bg_srgb: np.ndarray, fg_srgb: np.ndarray, cov: np.ndarray) -> np.ndarray:
    bg_lin = _srgb_to_lin(bg_srgb)
    fg_lin = _srgb_to_lin(fg_srgb)
    c = cov[:, :, None]
    return _lin_to_srgb(bg_lin * (1.0 - c) + fg_lin * c)


def _add_specular_glints(img_hr: np.ndarray, img_lr: np.ndarray, xh, yh, xl, yl, rng: random.Random):
    """Adds 1-3 tiny bright specular glints / night lamp edges (Specular Aliasing)."""
    H, W = img_hr.shape[:2]
    n_glints = rng.randint(1, 3)
    for _ in range(n_glints):
        col = np.array([rng.uniform(0.85, 1.0), rng.uniform(0.88, 1.0), rng.uniform(0.92, 1.0)], dtype=np.float32)
        cx, cy = rng.uniform(W * 0.1, W * 0.9), rng.uniform(H * 0.1, H * 0.9)
        if rng.random() < 0.5:
            # Tiny glowing point / lamp / headlight
            r = rng.uniform(1.8, 5.5)
            d_hr = np.sqrt((xh - cx) ** 2 + (yh - cy) ** 2) - r
            d_lr = np.sqrt((xl - cx) ** 2 + (yl - cy) ** 2) - r
        else:
            # Thin bright neon / rim highlight bar
            rad = math.radians(rng.uniform(0, 180))
            half_len = rng.uniform(12.0, 48.0)
            half_w = rng.uniform(0.7, 1.8)
            dxh, dyh = xh - cx, yh - cy
            dxl, dyl = xl - cx, yl - cy
            ca, sa = math.cos(rad), math.sin(rad)
            uh = np.abs(dxh * ca + dyh * sa) - half_len
            vh = np.abs(-dxh * sa + dyh * ca) - half_w
            d_hr = np.maximum(uh, vh)
            ul = np.abs(dxl * ca + dyl * sa) - half_len
            vl = np.abs(-dxl * sa + dyl * ca) - half_w
            d_lr = np.maximum(ul, vl)
        cov_hr = _smooth_coverage_from_sdf(d_hr, aa_width=1.4)
        img_hr = _blend_textures_linear(img_hr, np.broadcast_to(col, img_hr.shape), cov_hr)
        cov_lr = (d_lr <= 0.0).astype(np.float32)[:, :, None]
        img_lr = img_lr * (1.0 - cov_lr) + col[None, None, :] * cov_lr
    return img_hr, img_lr


def _render_textured_occlusion(img_paths: list[str], rng: random.Random, lr_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Mode A: Real textured foreground occluding real textured background + optional dark-on-dark & specular."""
    H = W = lr_size * 2
    yy_hr, xx_hr = np.mgrid[0:H, 0:W].astype(np.float32)
    xh, yh = xx_hr + 0.5, yy_hr + 0.5
    off = rng.choice([0, 1])
    yy_lr, xx_lr = np.mgrid[0:lr_size, 0:lr_size].astype(np.float32)
    xl, yl = xx_lr * 2.0 + off + 0.5, yy_lr * 2.0 + off + 0.5

    bg_hr = _sample_real_crop(img_paths, H, rng)
    fg_hr = _sample_real_crop(img_paths, H, rng)

    is_dark = rng.random() < 0.45
    if is_dark:
        bg_hr = _darken_real(bg_hr, rng, (0.10, 0.34), (2.0, 3.4))
        fg_hr = _darken_real(fg_hr, rng, (0.12, 0.42), (1.8, 3.0))

    bg_lr = bg_hr[off::2, off::2].copy()
    fg_lr = fg_hr[off::2, off::2].copy()

    # Build 1-3 overlapping geometric occlusion polygons / curved silhouettes
    d_hr = np.full((H, W), 1e6, dtype=np.float32)
    d_lr = np.full((lr_size, lr_size), 1e6, dtype=np.float32)
    for _ in range(rng.randint(1, 3)):
        nv = rng.randint(3, 6)
        cx, cy = rng.uniform(W * 0.15, W * 0.85), rng.uniform(H * 0.15, H * 0.85)
        rmax = rng.uniform(W * 0.20, W * 0.55)
        angs = sorted([rng.uniform(0, 2 * math.pi) for _ in range(nv)])
        pts = [(cx + rng.uniform(0.45, 1.0) * rmax * math.cos(a), cy + rng.uniform(0.45, 1.0) * rmax * math.sin(a)) for a in angs]
        d_hr = np.minimum(d_hr, _sdf_polygon(xh, yh, pts))
        d_lr = np.minimum(d_lr, _sdf_polygon(xl, yl, pts))

    cov_hr = _smooth_coverage_from_sdf(d_hr, aa_width=1.25)
    img_hr = _blend_textures_linear(bg_hr, fg_hr, cov_hr)
    cov_lr = (d_lr <= 0.0).astype(np.float32)[:, :, None]
    img_lr = bg_lr * (1.0 - cov_lr) + fg_lr * cov_lr

    if is_dark and rng.random() < 0.65:
        img_hr, img_lr = _add_specular_glints(img_hr, img_lr, xh, yh, xl, yl, rng)

    return img_lr, img_hr


def _render_foliage_fence_cutout(img_paths: list[str], rng: random.Random, lr_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Mode B: Thin fence / barbed wire / branch cutout textured foreground over real textured background."""
    H = W = lr_size * 2
    yy_hr, xx_hr = np.mgrid[0:H, 0:W].astype(np.float32)
    xh, yh = xx_hr + 0.5, yy_hr + 0.5
    off = rng.choice([0, 1])
    yy_lr, xx_lr = np.mgrid[0:lr_size, 0:lr_size].astype(np.float32)
    xl, yl = xx_lr * 2.0 + off + 0.5, yy_lr * 2.0 + off + 0.5

    bg_hr = _sample_real_crop(img_paths, H, rng)
    fg_hr = _sample_real_crop(img_paths, H, rng)
    is_dark = rng.random() < 0.45
    if is_dark:
        bg_hr = _darken_real(bg_hr, rng, (0.12, 0.38), (1.8, 3.0))
        fg_hr = _darken_real(fg_hr, rng, (0.06, 0.25), (2.2, 3.4))

    bg_lr = bg_hr[off::2, off::2].copy()
    fg_lr = fg_hr[off::2, off::2].copy()

    sub = rng.choice(["chainlink", "shutters", "branches"])
    d_hr = np.full((H, W), 1e6, dtype=np.float32)
    d_lr = np.full((lr_size, lr_size), 1e6, dtype=np.float32)

    if sub == "chainlink":
        # Two crossed sets of thin parallel diagonal wires
        period = rng.uniform(10.0, 22.0)
        hw = rng.uniform(0.75, 1.6)
        for deg in [rng.uniform(25, 65), rng.uniform(115, 155)]:
            rad = math.radians(deg)
            uh = xh * math.cos(rad) + yh * math.sin(rad)
            ul = xl * math.cos(rad) + yl * math.sin(rad)
            d_hr = np.minimum(d_hr, np.abs(((uh + 0.5 * period) % period) - 0.5 * period) - hw)
            d_lr = np.minimum(d_lr, np.abs(((ul + 0.5 * period) % period) - 0.5 * period) - hw)
    elif sub == "shutters":
        deg = rng.choice([rng.uniform(4, 24), rng.uniform(66, 86), rng.uniform(94, 176)])
        rad = math.radians(deg)
        period = rng.uniform(7.0, 16.0)
        hw = rng.uniform(1.0, period * 0.32)
        uh = xh * math.cos(rad) + yh * math.sin(rad)
        ul = xl * math.cos(rad) + yl * math.sin(rad)
        d_hr = np.abs(((uh + 0.5 * period) % period) - 0.5 * period) - hw
        d_lr = np.abs(((ul + 0.5 * period) % period) - 0.5 * period) - hw
    else:
        # Thin random intersecting branches / barbed wires
        for _ in range(rng.randint(8, 16)):
            rad = math.radians(rng.uniform(0, 180))
            cx, cy = rng.uniform(0, W), rng.uniform(0, H)
            hw = rng.uniform(0.65, 1.8)
            nx, ny = -math.sin(rad), math.cos(rad)
            d_hr = np.minimum(d_hr, np.abs((xh - cx) * nx + (yh - cy) * ny) - hw)
            d_lr = np.minimum(d_lr, np.abs((xl - cx) * nx + (yl - cy) * ny) - hw)

    cov_hr = _smooth_coverage_from_sdf(d_hr, aa_width=1.25)
    img_hr = _blend_textures_linear(bg_hr, fg_hr, cov_hr)
    cov_lr = (d_lr <= 0.0).astype(np.float32)[:, :, None]
    img_lr = bg_lr * (1.0 - cov_lr) + fg_lr * cov_lr

    if is_dark and rng.random() < 0.5:
        img_hr, img_lr = _add_specular_glints(img_hr, img_lr, xh, yh, xl, yl, rng)
    return img_lr, img_hr


def _render_perspective_warp(img_paths: list[str], rng: random.Random, lr_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Mode C: 3D perspective homography warp of real textures (16x AF+SSAA HR vs 1-spp Nearest LR)."""
    ss_size = lr_size * 4
    src = _sample_real_crop(img_paths, ss_size, rng)
    if rng.random() < 0.35:
        src = _darken_real(src, rng, (0.14, 0.45), (1.7, 2.8))

    # Random perspective quad distortion (receding wall / street / roof tile)
    m = ss_size * 0.28
    src_pts = np.array([[0, 0], [ss_size - 1, 0], [ss_size - 1, ss_size - 1], [0, ss_size - 1]], dtype=np.float32)
    dst_pts = np.array([
        [rng.uniform(-m, m * 0.6), rng.uniform(-m, m * 0.6)],
        [ss_size - 1 + rng.uniform(-m * 0.6, m), rng.uniform(-m, m * 0.6)],
        [ss_size - 1 + rng.uniform(-m * 0.6, m), ss_size - 1 + rng.uniform(-m * 0.6, m)],
        [rng.uniform(-m, m * 0.6), ss_size - 1 + rng.uniform(-m * 0.6, m)],
    ], dtype=np.float32)
    Hmat = cv2.getPerspectiveTransform(src_pts, dst_pts)

    # Render in Linear Light at 4x, then Area-SSAA to 2x HR
    warped_lin = cv2.warpPerspective(_srgb_to_lin(src), Hmat, (ss_size, ss_size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
    hr_lin = cv2.resize(warped_lin, (lr_size * 2, lr_size * 2), interpolation=cv2.INTER_AREA)
    img_hr = _lin_to_srgb(hr_lin)

    # LR: un-filtered 1-spp nearest point-sample (severe perspective Moire & staircasing!)
    warped_srgb = cv2.warpPerspective(src, Hmat, (ss_size, ss_size), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
    off = rng.randint(1, 2)
    img_lr = warped_srgb[off::4, off::4].copy()
    return img_lr, img_hr


def _render_hud_over_real(img_paths: list[str], rng: random.Random, lr_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Mode D: Crisp HUD text + minimap rings + crosshairs over real darkened DF2K gameplay-like background."""
    ss = 4
    S = lr_size * 2 * ss  # 4x of HR = 8x of LR
    bg_hr = _sample_real_crop(img_paths, lr_size * 2, rng)
    if rng.random() < 0.65:
        bg_hr = _darken_real(bg_hr, rng, (0.12, 0.45), (1.7, 2.8))
    canvas = (cv2.resize(bg_hr, (S, S), interpolation=cv2.INTER_CUBIC) * 255.0).clip(0, 255).astype(np.uint8)
    bg_mean = float(bg_hr.mean())

    words = ["SNIPER", "4K SR", "128x128", "0123456789", "AIM +50m", "HUD-AA", "MINIMAP", "TARGET", "FPS 60", "LV.18"]
    fonts = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_TRIPLEX]
    for _ in range(rng.randint(3, 6)):
        col = tuple(int(rng.uniform(0.75, 1.0) * 255) if bg_mean < 0.5 else int(rng.uniform(0.0, 0.25) * 255) for _ in range(3))
        txt = rng.choice(words)
        font = rng.choice(fonts)
        fscale = rng.uniform(1.0, 2.5)
        thick = max(2, int(fscale * 2.2))
        cv2.putText(canvas, txt, (rng.randint(0, S * 3 // 4), rng.randint(S // 8, S * 7 // 8)), font, fscale, col, thick, lineType=cv2.LINE_8)

    col_c = (230, 240, 255) if bg_mean < 0.5 else (20, 20, 30)
    cv2.line(canvas, (0, S // 2), (S, S // 2), col_c, 4, lineType=cv2.LINE_8)
    cv2.line(canvas, (S // 2, 0), (S // 2, S), col_c, 4, lineType=cv2.LINE_8)
    for _ in range(rng.randint(2, 4)):
        cv2.circle(canvas, (rng.randint(S // 8, S * 7 // 8), rng.randint(S // 8, S * 7 // 8)), rng.randint(24, 64), col_c, 6, lineType=cv2.LINE_8)

    hr_lin = cv2.resize(_srgb_to_lin(canvas.astype(np.float32) / 255.0), (lr_size * 2, lr_size * 2), interpolation=cv2.INTER_AREA)
    img_hr = _lin_to_srgb(hr_lin)
    off = rng.randint(3, 4)
    img_lr = canvas[off::8, off::8].astype(np.float32) / 255.0
    return img_lr, img_hr


def _gen_one_v3(args):
    idx, seed, lr_size, img_paths, lr_dir, hr_dir = args
    rng = random.Random(seed)
    r = rng.random()
    if r < 0.40:
        img_lr, img_hr = _render_textured_occlusion(img_paths, rng, lr_size)
    elif r < 0.65:
        img_lr, img_hr = _render_foliage_fence_cutout(img_paths, rng, lr_size)
    elif r < 0.85:
        img_lr, img_hr = _render_perspective_warp(img_paths, rng, lr_size)
    else:
        img_lr, img_hr = _render_hud_over_real(img_paths, rng, lr_size)

    # Mild realistic dark/sensor Poisson-Gaussian noise on 35% of LR inputs
    if rng.random() < 0.35:
        np_rng = np.random.default_rng(seed + 12345)
        sigma = rng.uniform(0.002, 0.012)
        noise = np_rng.normal(0.0, sigma, size=img_lr.shape).astype(np.float32)
        img_lr = np.clip(img_lr + noise, 0.0, 1.0)

    lr_u8 = np.clip(img_lr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    hr_u8 = np.clip(img_hr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    cv2.imwrite(os.path.join(lr_dir, f"{idx:05d}.png"), lr_u8)
    cv2.imwrite(os.path.join(hr_dir, f"{idx:05d}.png"), hr_u8)


def main():
    train_imgs = sorted(
        glob.glob("/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_train_HR/*.png")
        + glob.glob("/home/jason/Project/SuperResolution/data/Flickr2K/*.png")
    )
    val_imgs = sorted(glob.glob("/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_valid_HR/*.png"))
    print(f"[AA_SYNTH_V3] Real texture pools: train={len(train_imgs)} (DF2K), val={len(val_imgs)} (DIV2K Valid)", flush=True)

    root = "/home/jason/Project/SuperResolution/data/AA_Synth_v3"
    for split, n_imgs, lr_size, seed_base, pool_imgs in [
        ("train", 2000, 128, 30000, train_imgs),
        ("val", 20, 256, 98000, val_imgs),
    ]:
        lr_dir = os.path.join(root, split, "LR")
        hr_dir = os.path.join(root, split, "HR")
        os.makedirs(lr_dir, exist_ok=True)
        os.makedirs(hr_dir, exist_ok=True)
        t0 = time.time()
        tasks = [(i, seed_base + i, lr_size, pool_imgs, lr_dir, hr_dir) for i in range(n_imgs)]
        with ProcessPoolExecutor(max_workers=12) as pool:
            list(pool.map(_gen_one_v3, tasks, chunksize=16))
        print(f"[AA_SYNTH_V3] Generated {n_imgs} {split} pairs ({lr_size}->{lr_size*2}) in {time.time() - t0:.1f}s -> {root}/{split}", flush=True)


if __name__ == "__main__":
    main()
