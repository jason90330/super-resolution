import os
import math
import time
import random
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2


def _srgb_to_lin(x: np.ndarray) -> np.ndarray:
    return np.power(np.clip(x, 0.0, 1.0), 2.2)


def _lin_to_srgb(x: np.ndarray) -> np.ndarray:
    return np.power(np.clip(x, 0.0, 1.0), 1.0 / 2.2)


def _random_bg_float(h: int, w: int, rng: random.Random) -> np.ndarray:
    """Smooth gradient or dark/architectural solid background in float32 [0, 1] BGR."""
    mode = rng.choice(["dark_grad", "mid_grad", "light_grad", "solid"])
    if mode == "dark_grad":
        c1 = np.array([rng.uniform(0.03, 0.18) for _ in range(3)], dtype=np.float32)
        c2 = np.array([rng.uniform(0.08, 0.32) for _ in range(3)], dtype=np.float32)
    elif mode == "light_grad":
        c1 = np.array([rng.uniform(0.65, 0.96) for _ in range(3)], dtype=np.float32)
        c2 = np.array([rng.uniform(0.55, 0.92) for _ in range(3)], dtype=np.float32)
    elif mode == "mid_grad":
        c1 = np.array([rng.uniform(0.16, 0.72) for _ in range(3)], dtype=np.float32)
        c2 = np.array([rng.uniform(0.16, 0.72) for _ in range(3)], dtype=np.float32)
    else:
        c = np.array([rng.uniform(0.04, 0.96) for _ in range(3)], dtype=np.float32)
        return np.broadcast_to(c, (h, w, 3)).copy()

    ang = rng.uniform(0, 2 * math.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = (xx / max(w - 1, 1)) * math.cos(ang) + (yy / max(h - 1, 1)) * math.sin(ang)
    t = (t - t.min()) / max(t.max() - t.min(), 1e-6)
    return np.clip(c1[None, None, :] * (1.0 - t[:, :, None]) + c2[None, None, :] * t[:, :, None], 0.0, 1.0)


def _contrast_color_float(bg_mean: float, rng: random.Random) -> np.ndarray:
    if bg_mean < 0.47:
        return np.array([rng.uniform(0.50, 1.00) for _ in range(3)], dtype=np.float32)
    return np.array([rng.uniform(0.02, 0.42) for _ in range(3)], dtype=np.float32)


def _smooth_coverage_from_sdf(d: np.ndarray, aa_width: float = 1.25) -> np.ndarray:
    """C1-smooth Hermite analytic sub-pixel coverage in [0, 1]."""
    t = np.clip(0.5 - d / aa_width, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _blend_linear(bg_srgb: np.ndarray, fg_color_srgb: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Blends foreground over background in Linear Light (gamma=2.2) to eliminate sRGB beading."""
    bg_lin = _srgb_to_lin(bg_srgb)
    fg_lin = _srgb_to_lin(fg_color_srgb)[None, None, :]
    c = cov[:, :, None]
    out_lin = bg_lin * (1.0 - c) + fg_lin * c
    return _lin_to_srgb(out_lin)


def _sdf_segment(x: np.ndarray, y: np.ndarray, x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
    pax, pay = x - x1, y - y1
    bax, bay = x2 - x1, y2 - y1
    h = np.clip((pax * bax + pay * bay) / max(bax * bax + bay * bay, 1e-8), 0.0, 1.0)
    dx = pax - bax * h
    dy = pay - bay * h
    return np.sqrt(dx * dx + dy * dy + 1e-12)


def _sdf_polygon(x: np.ndarray, y: np.ndarray, pts: list[tuple[float, float]]) -> np.ndarray:
    """Exact signed distance to a simple convex/star polygon (negative inside, positive outside)."""
    n = len(pts)
    min_d2 = np.full_like(x, 1e12, dtype=np.float32)
    inside = np.zeros_like(x, dtype=bool)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        # Edge distance
        ex, ey = x2 - x1, y2 - y1
        wx, wy = x - x1, y - y1
        t = np.clip((wx * ex + wy * ey) / max(ex * ex + ey * ey, 1e-8), 0.0, 1.0)
        bx, by = wx - ex * t, wy - ey * t
        min_d2 = np.minimum(min_d2, bx * bx + by * by)
        # Ray-casting parity check
        cond = ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-12) + x1)
        inside ^= cond
    d = np.sqrt(min_d2 + 1e-12)
    return np.where(inside, -d, d)


def render_sdf_scene(rng: random.Random, lr_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """
    Renders Vector-Grade Linear-Light Analytic SDF HR (lr_size*2) and exact 1-spp Aliased LR (lr_size).
    Zero sRGB rope/beading artifacts!
    """
    H = W = lr_size * 2
    yy_hr, xx_hr = np.mgrid[0:H, 0:W].astype(np.float32)
    xh, yh = xx_hr + 0.5, yy_hr + 0.5

    # Exact 1-spp LR pixel sample coordinates in HR space
    off = rng.uniform(0.25, 1.75)
    yy_lr, xx_lr = np.mgrid[0:lr_size, 0:lr_size].astype(np.float32)
    xl, yl = xx_lr * 2.0 + off, yy_lr * 2.0 + off

    bg_hr = _random_bg_float(H, W, rng)
    bg_lr = cv2.resize(bg_hr, (lr_size, lr_size), interpolation=cv2.INTER_AREA)
    bg_mean = float(bg_hr.mean())

    img_hr = bg_hr.copy()
    img_lr = bg_lr.copy()

    scene_type = rng.choices(
        ["shallow_lines", "parallel_grille", "arcs_rings", "polygons", "mixed"],
        weights=[0.26, 0.24, 0.18, 0.20, 0.12],
        k=1,
    )[0]

    def apply_layer(d_hr: np.ndarray, d_lr: np.ndarray, color: np.ndarray):
        nonlocal img_hr, img_lr
        cov_hr = _smooth_coverage_from_sdf(d_hr, aa_width=1.25)
        img_hr = _blend_linear(img_hr, color, cov_hr)
        cov_lr = (d_lr <= 0.0).astype(np.float32)
        img_lr = img_lr * (1.0 - cov_lr[:, :, None]) + color[None, None, :] * cov_lr[:, :, None]

    def add_shallow_lines(n_lines: int):
        for _ in range(n_lines):
            col = _contrast_color_float(bg_mean, rng)
            if rng.random() < 0.75:
                deg = rng.choice([rng.uniform(4, 26), rng.uniform(64, 86), rng.uniform(94, 116), rng.uniform(154, 176)])
            else:
                deg = rng.uniform(0, 180)
            rad = math.radians(deg)
            cx, cy = rng.uniform(0, W), rng.uniform(0, H)
            half_w = rng.uniform(0.65, 2.4)
            nx, ny = -math.sin(rad), math.cos(rad)
            d_hr = np.abs((xh - cx) * nx + (yh - cy) * ny) - half_w
            d_lr = np.abs((xl - cx) * nx + (yl - cy) * ny) - half_w
            apply_layer(d_hr, d_lr, col)

    def add_parallel_grille():
        col = _contrast_color_float(bg_mean, rng)
        deg = rng.choice([rng.uniform(4, 32), rng.uniform(58, 86), rng.uniform(94, 176)])
        rad = math.radians(deg)
        period = rng.uniform(5.5, 16.0)
        half_w = rng.uniform(0.75, period * 0.28)
        phase = rng.uniform(0, period)
        uh = xh * math.cos(rad) + yh * math.sin(rad) + phase
        ul = xl * math.cos(rad) + yl * math.sin(rad) + phase
        d_hr = np.abs(((uh + 0.5 * period) % period) - 0.5 * period) - half_w
        d_lr = np.abs(((ul + 0.5 * period) % period) - 0.5 * period) - half_w
        apply_layer(d_hr, d_lr, col)

    def add_arcs_rings(n_rings: int):
        if rng.random() < 0.5:
            # Concentric thin rings (scope / gauge / target pattern)
            col = _contrast_color_float(bg_mean, rng)
            cx, cy = rng.uniform(W * 0.2, W * 0.8), rng.uniform(H * 0.2, H * 0.8)
            period = rng.uniform(10.0, 22.0)
            half_w = rng.uniform(0.75, 2.0)
            rh = np.sqrt((xh - cx) ** 2 + (yh - cy) ** 2)
            rl = np.sqrt((xl - cx) ** 2 + (yl - cy) ** 2)
            d_hr = np.abs(((rh + 0.5 * period) % period) - 0.5 * period) - half_w
            d_lr = np.abs(((rl + 0.5 * period) % period) - 0.5 * period) - half_w
            apply_layer(d_hr, d_lr, col)
        else:
            for _ in range(n_rings):
                col = _contrast_color_float(bg_mean, rng)
                cx, cy = rng.uniform(0, W), rng.uniform(0, H)
                r = rng.uniform(14.0, W * 0.55)
                half_w = rng.uniform(0.75, 2.5)
                d_hr = np.abs(np.sqrt((xh - cx) ** 2 + (yh - cy) ** 2) - r) - half_w
                d_lr = np.abs(np.sqrt((xl - cx) ** 2 + (yl - cy) ** 2) - r) - half_w
                apply_layer(d_hr, d_lr, col)

    def add_polygons(n_poly: int):
        for _ in range(n_poly):
            col = _contrast_color_float(bg_mean, rng)
            nv = rng.randint(3, 6)
            cx, cy = rng.uniform(W * 0.15, W * 0.85), rng.uniform(H * 0.15, H * 0.85)
            rmax = rng.uniform(W * 0.14, W * 0.45)
            angs = sorted([rng.uniform(0, 2 * math.pi) for _ in range(nv)])
            pts = [(cx + rng.uniform(0.45, 1.0) * rmax * math.cos(a), cy + rng.uniform(0.45, 1.0) * rmax * math.sin(a)) for a in angs]
            d_hr = _sdf_polygon(xh, yh, pts)
            d_lr = _sdf_polygon(xl, yl, pts)
            if rng.random() < 0.35:
                # Wireframe polygon outline
                hw = rng.uniform(0.8, 2.2)
                d_hr = np.abs(d_hr) - hw
                d_lr = np.abs(d_lr) - hw
            apply_layer(d_hr, d_lr, col)

    if scene_type == "shallow_lines":
        add_shallow_lines(rng.randint(8, 16))
    elif scene_type == "parallel_grille":
        add_parallel_grille()
        if rng.random() < 0.35:
            add_polygons(2)
    elif scene_type == "arcs_rings":
        add_arcs_rings(rng.randint(5, 10))
        if rng.random() < 0.5:
            add_shallow_lines(3)
    elif scene_type == "polygons":
        add_polygons(rng.randint(3, 6))
        add_shallow_lines(rng.randint(2, 5))
    else:
        add_polygons(2)
        add_shallow_lines(5)
        add_arcs_rings(3)

    hr_u8 = np.clip(img_hr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    # 75% exact 1-spp analytic point-sampled LR, 25% HR[::2, ::2] point-sampled LR
    if rng.random() < 0.75:
        lr_u8 = np.clip(img_lr * 255.0 + 0.5, 0, 255).astype(np.uint8)
    else:
        lr_u8 = hr_u8[::2, ::2].copy()
    return lr_u8, hr_u8


def render_hud_text_linear_ssaa(rng: random.Random, lr_size: int = 128, ss: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """
    Renders crisp HUD/UI text + minimap-like icons + crosshairs at 8x resolution,
    then downscales to 2x HR in LINEAR LIGHT (gamma=2.2) using INTER_AREA -> Vector-Grade Linear 16-spp SSAA!
    """
    H = W = lr_size * ss
    bg = (_random_bg_float(H, W, rng) * 255.0).astype(np.uint8)
    bg_mean = float(bg.mean()) / 255.0
    canvas = bg

    words = ["SNIPER", "4K SR", "128x128", "0123456789", "AIM +50m", "HUD-AA", "MINIMAP", "TARGET", "FPS 60", "LV.18"]
    fonts = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_COMPLEX]
    for _ in range(rng.randint(4, 8)):
        col = tuple(int(c * 255) for c in _contrast_color_float(bg_mean, rng))
        txt = rng.choice(words)
        font = rng.choice(fonts)
        fscale = rng.uniform(1.1, 2.8) * (ss / 8.0)
        thick = max(2, int(fscale * 2.2))
        x = rng.randint(-W // 10, W * 3 // 4)
        y = rng.randint(H // 8, H * 7 // 8)
        cv2.putText(canvas, txt, (x, y), font, fscale, col, thick, lineType=cv2.LINE_8)

    # Scope crosshair + circular minimap ring icons
    col = tuple(int(c * 255) for c in _contrast_color_float(bg_mean, rng))
    cv2.line(canvas, (0, H // 2), (W, H // 2), col, max(2, ss // 2), lineType=cv2.LINE_8)
    cv2.line(canvas, (W // 2, 0), (W // 2, H), col, max(2, ss // 2), lineType=cv2.LINE_8)
    for _ in range(rng.randint(2, 5)):
        c2 = tuple(int(c * 255) for c in _contrast_color_float(bg_mean, rng))
        cv2.circle(canvas, (rng.randint(W // 8, W * 7 // 8), rng.randint(H // 8, H * 7 // 8)), rng.randint(ss * 3, ss * 8), c2, max(2, ss), lineType=cv2.LINE_8)

    # Linear-Light 16-spp Optical SSAA downsample -> 2x HR GT!
    canvas_lin = _srgb_to_lin(canvas.astype(np.float32) / 255.0)
    hr_lin = cv2.resize(canvas_lin, (lr_size * 2, lr_size * 2), interpolation=cv2.INTER_AREA)
    hr_u8 = np.clip(_lin_to_srgb(hr_lin) * 255.0 + 0.5, 0, 255).astype(np.uint8)

    # Exact 1-spp point-sampled aliased LR
    off_y = rng.randint(ss // 2 - 1, ss // 2)
    off_x = rng.randint(ss // 2 - 1, ss // 2)
    lr_u8 = canvas[off_y::ss, off_x::ss].copy()
    return lr_u8, hr_u8


def render_scene_v2(seed: int, lr_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    rng = random.Random(seed)
    # 75% Exact Analytic Linear-Light SDF scenes + 25% Linear-Light 8x-SSAA HUD/Text scenes
    if rng.random() < 0.75:
        return render_sdf_scene(rng, lr_size=lr_size)
    return render_hud_text_linear_ssaa(rng, lr_size=lr_size, ss=8)


def _gen_one(args):
    idx, seed, lr_size, lr_dir, hr_dir = args
    lr, hr = render_scene_v2(seed, lr_size=lr_size)
    cv2.imwrite(os.path.join(lr_dir, f"{idx:05d}.png"), lr)
    cv2.imwrite(os.path.join(hr_dir, f"{idx:05d}.png"), hr)


def main():
    root = "/home/jason/Project/SuperResolution/data/AA_Synth_v2"
    for split, n_imgs, lr_size, seed_base in [
        ("train", 2000, 128, 20000),
        ("val", 20, 256, 95000),
    ]:
        lr_dir = os.path.join(root, split, "LR")
        hr_dir = os.path.join(root, split, "HR")
        os.makedirs(lr_dir, exist_ok=True)
        os.makedirs(hr_dir, exist_ok=True)
        t0 = time.time()
        tasks = [(i, seed_base + i, lr_size, lr_dir, hr_dir) for i in range(n_imgs)]
        with ProcessPoolExecutor(max_workers=12) as pool:
            list(pool.map(_gen_one, tasks, chunksize=16))
        print(f"[AA_SYNTH_V2] Generated {n_imgs} {split} pairs ({lr_size}->{lr_size*2}) in {time.time() - t0:.1f}s -> {root}/{split}", flush=True)


if __name__ == "__main__":
    main()
