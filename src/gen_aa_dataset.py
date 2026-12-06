import os
import math
import time
import random
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import cv2


def _random_bg(h: int, w: int, rng: random.Random) -> np.ndarray:
    """Generates varied smooth gradient or dark/architectural solid backgrounds (BGR u8)."""
    mode = rng.choice(["dark_grad", "mid_grad", "light_grad", "solid"])
    if mode == "dark_grad":
        c1 = np.array([rng.randint(8, 45) for _ in range(3)], dtype=np.float32)
        c2 = np.array([rng.randint(20, 80) for _ in range(3)], dtype=np.float32)
    elif mode == "light_grad":
        c1 = np.array([rng.randint(170, 245) for _ in range(3)], dtype=np.float32)
        c2 = np.array([rng.randint(140, 235) for _ in range(3)], dtype=np.float32)
    elif mode == "mid_grad":
        c1 = np.array([rng.randint(40, 180) for _ in range(3)], dtype=np.float32)
        c2 = np.array([rng.randint(40, 180) for _ in range(3)], dtype=np.float32)
    else:
        c = np.array([rng.randint(10, 245) for _ in range(3)], dtype=np.uint8)
        return np.broadcast_to(c, (h, w, 3)).copy()

    ang = rng.uniform(0, 2 * math.pi)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = (xx / max(w - 1, 1)) * math.cos(ang) + (yy / max(h - 1, 1)) * math.sin(ang)
    t = (t - t.min()) / max(t.max() - t.min(), 1e-6)
    bg = c1[None, None, :] * (1.0 - t[:, :, None]) + c2[None, None, :] * t[:, :, None]
    return np.clip(bg, 0, 255).astype(np.uint8)


def _contrast_color(bg_mean: float, rng: random.Random) -> tuple[int, int, int]:
    """Picks a color with realistic contrast against background."""
    if bg_mean < 120:
        return (rng.randint(120, 255), rng.randint(120, 255), rng.randint(120, 255))
    return (rng.randint(5, 110), rng.randint(5, 110), rng.randint(5, 110))


def render_aa_scene(seed: int, lr_size: int = 128, ss: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """
    Renders a rich high-contrast vector scene at (lr_size * ss)^2 (8x supersampled),
    then produces:
      - HR GT (lr_size * 2): exact 4x4 optical box-filter Area-SSAA
      - LR Aliased (lr_size): exact 1-spp point-sampled (nearest) or no-AA downsample
    Returns (lr_bgr_u8, hr_bgr_u8).
    """
    rng = random.Random(seed)
    H = W = lr_size * ss
    canvas = _random_bg(H, W, rng)
    bg_mean = float(canvas.mean())

    scene_type = rng.choices(
        ["shallow_lines", "parallel_grille", "polygons_silhouettes", "arcs_rings", "ui_text_hud", "mixed"],
        weights=[0.22, 0.20, 0.18, 0.15, 0.15, 0.10],
        k=1,
    )[0]

    def draw_shallow_lines(n_lines: int):
        for _ in range(n_lines):
            col = _contrast_color(bg_mean, rng)
            # Bias heavily toward 4°..28° & 62°..86° where staircasing is most severe
            if rng.random() < 0.7:
                deg = rng.choice([rng.uniform(4, 28), rng.uniform(62, 86), rng.uniform(94, 118), rng.uniform(152, 176)])
            else:
                deg = rng.uniform(0, 180)
            rad = math.radians(deg)
            cx, cy = rng.randint(0, W), rng.randint(0, H)
            length = W * 1.5
            x1, y1 = int(cx - length * math.cos(rad)), int(cy - length * math.sin(rad))
            x2, y2 = int(cx + length * math.cos(rad)), int(cy + length * math.sin(rad))
            thick = rng.randint(max(2, ss // 2), ss * 3)
            cv2.line(canvas, (x1, y1), (x2, y2), col, thick, lineType=cv2.LINE_8)

    def draw_parallel_grille():
        col = _contrast_color(bg_mean, rng)
        deg = rng.choice([rng.uniform(5, 35), rng.uniform(55, 85), rng.uniform(95, 175)])
        rad = math.radians(deg)
        nx, ny = -math.sin(rad), math.cos(rad)
        dx, dy = math.cos(rad), math.sin(rad)
        spacing = rng.randint(ss * 2, ss * 6)
        thick = rng.randint(max(2, ss // 2), max(3, spacing // 2))
        cx, cy = W // 2, H // 2
        for k in range(-W // spacing, W // spacing + 1):
            px, py = cx + k * spacing * nx, cy + k * spacing * ny
            x1, y1 = int(px - W * dx), int(py - W * dy)
            x2, y2 = int(px + W * dx), int(py + W * dy)
            cv2.line(canvas, (x1, y1), (x2, y2), col, thick, lineType=cv2.LINE_8)

    def draw_polygons(n_poly: int):
        for _ in range(n_poly):
            col = _contrast_color(bg_mean, rng)
            n_v = rng.randint(3, 6)
            cx, cy = rng.randint(W // 6, W * 5 // 6), rng.randint(H // 6, H * 5 // 6)
            rad_max = rng.randint(W // 6, W // 2)
            angles = sorted([rng.uniform(0, 2 * math.pi) for _ in range(n_v)])
            pts = np.array(
                [[int(cx + rng.uniform(0.4, 1.0) * rad_max * math.cos(a)), int(cy + rng.uniform(0.4, 1.0) * rad_max * math.sin(a))] for a in angles],
                dtype=np.int32,
            )
            if rng.random() < 0.7:
                cv2.fillPoly(canvas, [pts], col, lineType=cv2.LINE_8)
            else:
                cv2.polylines(canvas, [pts], True, col, rng.randint(ss, ss * 3), lineType=cv2.LINE_8)

    def draw_arcs(n_arcs: int):
        for _ in range(n_arcs):
            col = _contrast_color(bg_mean, rng)
            cx, cy = rng.randint(0, W), rng.randint(0, H)
            r = rng.randint(ss * 4, W // 2)
            thick = rng.randint(max(2, ss // 2), ss * 3)
            if rng.random() < 0.5:
                cv2.circle(canvas, (cx, cy), r, col, thick, lineType=cv2.LINE_8)
            else:
                ax1, ax2 = r, int(r * rng.uniform(0.35, 0.9))
                ang = rng.uniform(0, 180)
                cv2.ellipse(canvas, (cx, cy), (ax1, ax2), ang, 0, 360, col, thick, lineType=cv2.LINE_8)

    def draw_text_hud():
        words = ["SNIPER", "4K SR", "128x128", "0123456789", "AIM +50m", "HUD-AA", "ABCDEF", "TARGET"]
        fonts = [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX, cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_COMPLEX]
        for _ in range(rng.randint(4, 8)):
            col = _contrast_color(bg_mean, rng)
            txt = rng.choice(words)
            font = rng.choice(fonts)
            fscale = rng.uniform(1.2, 3.2) * (ss / 8.0)
            thick = max(2, int(fscale * 2.2))
            x = rng.randint(-W // 8, W * 3 // 4)
            y = rng.randint(H // 8, H * 7 // 8)
            cv2.putText(canvas, txt, (x, y), font, fscale, col, thick, lineType=cv2.LINE_8)
        # Add thin scope crosshair / tick marks
        col = _contrast_color(bg_mean, rng)
        cv2.line(canvas, (0, H // 2), (W, H // 2), col, max(2, ss // 2), lineType=cv2.LINE_8)
        cv2.line(canvas, (W // 2, 0), (W // 2, H), col, max(2, ss // 2), lineType=cv2.LINE_8)

    if scene_type == "shallow_lines":
        draw_shallow_lines(rng.randint(8, 18))
    elif scene_type == "parallel_grille":
        draw_parallel_grille()
        if rng.random() < 0.4:
            draw_polygons(2)
    elif scene_type == "polygons_silhouettes":
        draw_polygons(rng.randint(4, 8))
        draw_shallow_lines(rng.randint(3, 6))
    elif scene_type == "arcs_rings":
        draw_arcs(rng.randint(6, 14))
    elif scene_type == "ui_text_hud":
        draw_text_hud()
    else:
        draw_polygons(3)
        draw_shallow_lines(6)
        draw_arcs(4)

    # Exact 4x4 optical box-filter SSAA -> 2x HR GT
    hr_size = lr_size * 2
    hr_gt = cv2.resize(canvas, (hr_size, hr_size), interpolation=cv2.INTER_AREA)

    # Aliased LR (1-spp point-sampling matching 3D GPU rasterizer with MSAA OFF!)
    if rng.random() < 0.70:
        off_y = rng.randint(ss // 2 - 1, ss // 2)
        off_x = rng.randint(ss // 2 - 1, ss // 2)
        lr_aliased = canvas[off_y::ss, off_x::ss].copy()
    else:
        # Non-antialiased 2x point-sample from HR
        lr_aliased = hr_gt[::2, ::2].copy()

    return lr_aliased, hr_gt


def _gen_one(args):
    idx, seed, lr_size, lr_dir, hr_dir = args
    lr, hr = render_aa_scene(seed, lr_size=lr_size, ss=8)
    cv2.imwrite(os.path.join(lr_dir, f"{idx:05d}.png"), lr)
    cv2.imwrite(os.path.join(hr_dir, f"{idx:05d}.png"), hr)


def main():
    root = "/home/jason/Project/SuperResolution/data/AA_Synth"
    for split, n_imgs, lr_size, seed_base in [
        ("train", 2000, 128, 10000),
        ("val", 20, 256, 90000),
    ]:
        lr_dir = os.path.join(root, split, "LR")
        hr_dir = os.path.join(root, split, "HR")
        os.makedirs(lr_dir, exist_ok=True)
        os.makedirs(hr_dir, exist_ok=True)
        t0 = time.time()
        tasks = [(i, seed_base + i, lr_size, lr_dir, hr_dir) for i in range(n_imgs)]
        with ProcessPoolExecutor(max_workers=12) as pool:
            list(pool.map(_gen_one, tasks, chunksize=16))
        print(f"[AA_SYNTH] Generated {n_imgs} {split} pairs ({lr_size}->{lr_size*2}) in {time.time() - t0:.1f}s -> {root}/{split}", flush=True)


if __name__ == "__main__":
    main()
