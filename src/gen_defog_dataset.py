import os
import glob
import time
import random
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cv2
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


def make_perlin_like_noise(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    """Fast multi-octave smooth volumetric mist noise in [0, 1]."""
    acc = np.zeros((h, w), dtype=np.float32)
    weights = [(8, 0.50), (16, 0.30), (32, 0.20)]
    for grid, wt in weights:
        gh = max(2, grid)
        gw = max(2, int(grid * w / max(h, 1)))
        coarse = rng.random((gh, gw), dtype=np.float32)
        up = cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC)
        acc += wt * up
    acc = (acc - acc.min()) / max(acc.max() - acc.min(), 1e-6)
    return acc


def apply_game_fog(clean_rgb_01: np.ndarray, depth_01: np.ndarray, mode: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """
    Applies physically grounded Game Fog / Volumetric Mist (ASM + Perlin):
      t(x) = exp(-beta * depth(x) * (1 + gamma * perlin(x)))
      I_fog = J * t + A * (1 - t)
    Returns (hazy_rgb_01, target_clean_rgb_01).
    """
    h, w = depth_01.shape
    J = clean_rgb_01.copy()

    if mode == "clear":
        return J, J

    perlin = make_perlin_like_noise(h, w, rng)

    if mode == "day_fog":
        # Bright daylight distant haze (PUBG / Sniper Elite daylight maps)
        beta = float(rng.uniform(0.7, 2.4))
        gamma = float(rng.uniform(0.0, 0.35))
        a_base = float(rng.uniform(0.72, 0.95))
        A = np.array([a_base + rng.uniform(-0.03, 0.03), a_base + rng.uniform(-0.02, 0.02), a_base + rng.uniform(-0.02, 0.04)], dtype=np.float32)
        d_eff = np.clip(depth_01 * (1.0 + gamma * (perlin - 0.3)), 0.0, 1.5)
        t = np.exp(-beta * d_eff)[:, :, None]
        I_fog = J * t + np.clip(A, 0.0, 1.0)[None, None, :] * (1.0 - t)
        return np.clip(I_fog, 0.0, 1.0), J

    elif mode == "night_mist":
        # Dark night game scene + cold-blue / dark-gray mist (Tarkov / Silent Hill)
        g_dark = float(rng.uniform(1.6, 2.5))
        s_dark = float(rng.uniform(0.38, 0.72))
        J_night = np.clip(np.power(np.clip(J, 0.0, 1.0), g_dark) * s_dark, 0.0, 1.0)
        beta = float(rng.uniform(0.65, 2.2))
        gamma = float(rng.uniform(0.10, 0.45))
        a_r = float(rng.uniform(0.14, 0.34))
        a_g = float(rng.uniform(a_r + 0.01, a_r + 0.08))
        a_b = float(rng.uniform(a_g + 0.02, a_g + 0.12))
        A = np.array([a_r, a_g, a_b], dtype=np.float32)
        d_eff = np.clip((0.20 + 0.80 * depth_01) * (1.0 + gamma * (perlin - 0.3)), 0.0, 1.6)
        t = np.exp(-beta * d_eff)[:, :, None]
        I_fog = J_night * t + np.clip(A, 0.0, 1.0)[None, None, :] * (1.0 - t)
        return np.clip(I_fog, 0.0, 1.0), J_night

    else:  # battle_smoke (non-homogeneous volumetric smoke / colored haze)
        beta = float(rng.uniform(0.8, 2.2))
        # Strong volumetric clouding independent of pure depth
        vol = np.clip(0.45 * depth_01 + 0.75 * perlin, 0.0, 1.4)
        tint = rng.choice(["warm_dust", "toxic_teal", "gray_smoke"])
        if tint == "warm_dust":
            A = np.array([rng.uniform(0.65, 0.88), rng.uniform(0.55, 0.78), rng.uniform(0.42, 0.65)], dtype=np.float32)
        elif tint == "toxic_teal":
            A = np.array([rng.uniform(0.32, 0.55), rng.uniform(0.55, 0.78), rng.uniform(0.50, 0.72)], dtype=np.float32)
        else:
            v = float(rng.uniform(0.50, 0.82))
            A = np.array([v, v, v], dtype=np.float32)
        t = np.exp(-beta * vol)[:, :, None]
        I_fog = J * t + np.clip(A, 0.0, 1.0)[None, None, :] * (1.0 - t)
        return np.clip(I_fog, 0.0, 1.0), J


@torch.inference_mode()
def compute_depth_map(model, proc, pil_img: Image.Image, device: torch.device) -> np.ndarray:
    """Computes normalized relative depth in [0, 1] where 0=nearest and 1=farthest."""
    w, h = pil_img.size
    inputs = proc(images=pil_img, return_tensors="pt").to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        pred = model(**inputs).predicted_depth  # disparity (higher = closer)
    disp = F.interpolate(pred.unsqueeze(1).float(), size=(h, w), mode="bilinear", align_corners=False).squeeze().cpu().numpy()
    dmin, dmax = float(np.percentile(disp, 2)), float(np.percentile(disp, 98))
    disp_norm = np.clip((disp - dmin) / max(dmax - dmin, 1e-6), 0.0, 1.0)
    # Convert disparity -> relative distance (0=near, 1=far)
    return (1.0 - disp_norm).astype(np.float32)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mid = "depth-anything/Depth-Anything-V2-Small-hf"
    print(f"[DEFOG GEN] Loading {mid}...", flush=True)
    proc = AutoImageProcessor.from_pretrained(mid)
    depth_model = AutoModelForDepthEstimation.from_pretrained(mid).to(device).eval()

    root = "/home/jason/Project/SuperResolution/data/Defog_Synth"
    div2k_train = sorted(glob.glob("/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_train_HR/*.png"))
    div2k_val = sorted(glob.glob("/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_valid_HR/*.png"))

    # 1. Generate 1,600 train pairs (512x512 crops from 800 DIV2K Train HR, 2 crops/img)
    tr_in = os.path.join(root, "train", "hazy")
    tr_gt = os.path.join(root, "train", "clean")
    os.makedirs(tr_in, exist_ok=True)
    os.makedirs(tr_gt, exist_ok=True)

    t0 = time.time()
    rng = np.random.default_rng(2026)
    modes = ["day_fog", "night_mist", "battle_smoke", "clear"]
    probs = [0.35, 0.35, 0.15, 0.15]

    idx = 0
    for i, hp in enumerate(div2k_train, 1):
        pil = Image.open(hp).convert("RGB")
        # Resize to max side 1024 for fast depth + crisp 512 crops
        w, h = pil.size
        scale = 1024.0 / max(w, h)
        nw, nh = max(512, int(w * scale)), max(512, int(h * scale))
        pil_r = pil.resize((nw, nh), Image.BICUBIC)
        depth = compute_depth_map(depth_model, proc, pil_r, device)
        img_rgb = np.array(pil_r, dtype=np.float32) / 255.0

        for _ in range(2):
            y0 = int(rng.integers(0, max(1, nh - 512 + 1)))
            x0 = int(rng.integers(0, max(1, nw - 512 + 1)))
            c_img = img_rgb[y0 : y0 + 512, x0 : x0 + 512]
            c_dep = depth[y0 : y0 + 512, x0 : x0 + 512]
            mode = str(rng.choice(modes, p=probs))
            hazy, clean = apply_game_fog(c_img, c_dep, mode, rng)
            cv2.imwrite(os.path.join(tr_in, f"{idx:05d}_{mode}.png"), np.clip(hazy[:, :, ::-1] * 255.0 + 0.5, 0, 255).astype(np.uint8))
            cv2.imwrite(os.path.join(tr_gt, f"{idx:05d}_{mode}.png"), np.clip(clean[:, :, ::-1] * 255.0 + 0.5, 0, 255).astype(np.uint8))
            idx += 1

        if i % 100 == 0 or i == len(div2k_train):
            print(f"  [TRAIN] {i}/{len(div2k_train)} imgs -> {idx} pairs | {time.time()-t0:.1f}s", flush=True)

    # 2. Generate 100 fixed val pairs (40 day_fog, 30 night_mist, 15 battle_smoke, 15 clear)
    va_in = os.path.join(root, "val", "hazy")
    va_gt = os.path.join(root, "val", "clean")
    os.makedirs(va_in, exist_ok=True)
    os.makedirs(va_gt, exist_ok=True)

    val_modes = ["day_fog"] * 40 + ["night_mist"] * 30 + ["battle_smoke"] * 15 + ["clear"] * 15
    for i, (hp, mode) in enumerate(zip(div2k_val, val_modes)):
        pil = Image.open(hp).convert("RGB")
        w, h = pil.size
        scale = 768.0 / max(w, h)
        nw, nh = (int(w * scale) // 4) * 4, (int(h * scale) // 4) * 4
        pil_r = pil.resize((nw, nh), Image.BICUBIC)
        depth = compute_depth_map(depth_model, proc, pil_r, device)
        img_rgb = np.array(pil_r, dtype=np.float32) / 255.0
        hazy, clean = apply_game_fog(img_rgb, depth, mode, rng)
        cv2.imwrite(os.path.join(va_in, f"{i:04d}_{mode}.png"), np.clip(hazy[:, :, ::-1] * 255.0 + 0.5, 0, 255).astype(np.uint8))
        cv2.imwrite(os.path.join(va_gt, f"{i:04d}_{mode}.png"), np.clip(clean[:, :, ::-1] * 255.0 + 0.5, 0, 255).astype(np.uint8))

    print(f"[DEFOG GEN] Completed 1600 train + 100 val pairs in {time.time()-t0:.1f}s -> {root}", flush=True)


if __name__ == "__main__":
    main()
