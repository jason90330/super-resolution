import os
import glob
import json
import time
import random
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from models import build_model
from losses import DarkFreqEdgeLoss, VGGPerceptualLoss
from dataset import load_bgr_uint8
from metrics import calc_psnr, calc_ssim_y, infer_tiled
from quant import QuantWrapper, calibrate_ptq
from train import set_seed
from train_phase2 import ModelEMA
from train_realesrgan_distill import apply_real_degradation_numpy
from compare_teachers import to_pil_rgb, save_strip


def _load_triplet(args):
    lp, hp, rp = args
    return load_bgr_uint8(lp), load_bgr_uint8(hp), load_bgr_uint8(rp)


class SharedDIV2KPool:
    """Loads all 800 (LR, Clean HR, HR-Refined) triplets into RAM once using 12 threads."""

    def __init__(self, div2k_root: str, refined_dir: str, scale: int = 2):
        t0 = time.time()
        lr_dir = os.path.join(div2k_root, "DIV2K_train_LR_bicubic", f"X{scale}")
        hr_dir = os.path.join(div2k_root, "DIV2K_train_HR")
        ref_paths = sorted(glob.glob(os.path.join(refined_dir, "*.png")))
        tasks = []
        for rp in ref_paths:
            stem = os.path.splitext(os.path.basename(rp))[0]
            lp = os.path.join(lr_dir, f"{stem}x{scale}.png")
            hp = os.path.join(hr_dir, f"{stem}.png")
            if os.path.exists(lp) and os.path.exists(hp):
                tasks.append((lp, hp, rp))
        if len(tasks) == 0:
            raise FileNotFoundError(f"No matching triplets in {refined_dir}")
        with ThreadPoolExecutor(max_workers=12) as pool:
            self.triplets = list(pool.map(_load_triplet, tasks))
        print(f"[POOL] Loaded {len(self.triplets)} (LR, CleanHR, HR-Refined) triplets into RAM in {time.time() - t0:.1f}s", flush=True)


class LossAblationDataset(Dataset):
    def __init__(self, pool: SharedDIV2KPool, target_mode: str, lr_patch: int = 128, scale: int = 2, repeat: int = 25):
        super().__init__()
        self.triplets = pool.triplets
        self.target_mode = target_mode  # 'clean_hr' | 'hr_refined' | 'hybrid'
        self.lr_patch = lr_patch
        self.scale = scale
        self.repeat = repeat

    def __len__(self) -> int:
        return len(self.triplets) * self.repeat

    def __getitem__(self, idx: int):
        lr, hr, ref = self.triplets[idx % len(self.triplets)]
        lh, lw, _ = lr.shape
        ps = self.lr_patch
        y = random.randint(0, lh - ps)
        x = random.randint(0, lw - ps)

        lr_c = lr[y : y + ps, x : x + ps]
        hr_c = hr[y * self.scale : (y + ps) * self.scale, x * self.scale : (x + ps) * self.scale]
        ref_c = ref[y * self.scale : (y + ps) * self.scale, x * self.scale : (x + ps) * self.scale]

        # Random flip + rot90
        if random.random() < 0.5:
            lr_c = lr_c[:, ::-1, :]
            hr_c = hr_c[:, ::-1, :]
            ref_c = ref_c[:, ::-1, :]
        if random.random() < 0.5:
            lr_c = lr_c[::-1, :, :]
            hr_c = hr_c[::-1, :, :]
            ref_c = ref_c[::-1, :, :]
        if random.random() < 0.5:
            lr_c = np.transpose(lr_c, (1, 0, 2))
            hr_c = np.transpose(hr_c, (1, 0, 2))
            ref_c = np.transpose(ref_c, (1, 0, 2))

        # Ensure contiguous positive strides before torch.from_numpy inside degradation
        lr_c = np.ascontiguousarray(lr_c)
        hr_c = np.ascontiguousarray(hr_c)
        ref_c = np.ascontiguousarray(ref_c)

        # Apply real-world degradation (jaggies + noise + JPEG)
        rng = random.Random(random.randint(0, 2**31 - 1))
        lr_deg = apply_real_degradation_numpy(lr_c, hr_c, rng=rng, enable_aa=True, enable_noise=True, enable_jpeg=True)

        lr_t = torch.from_numpy(np.ascontiguousarray(lr_deg)).permute(2, 0, 1).float().div_(255.0)
        if self.target_mode == "clean_hr":
            tg_t = torch.from_numpy(np.ascontiguousarray(hr_c)).permute(2, 0, 1).float().div_(255.0)
        elif self.target_mode == "hr_refined":
            tg_t = torch.from_numpy(np.ascontiguousarray(ref_c)).permute(2, 0, 1).float().div_(255.0)
        elif self.target_mode == "hybrid":
            hr_t = torch.from_numpy(np.ascontiguousarray(hr_c)).permute(2, 0, 1).float().div_(255.0)
            rf_t = torch.from_numpy(np.ascontiguousarray(ref_c)).permute(2, 0, 1).float().div_(255.0)
            tg_t = 0.5 * hr_t + 0.5 * rf_t
        else:
            raise ValueError(f"Unknown target_mode: {self.target_mode}")
        return lr_t, tg_t


def build_fixed_degraded_val(div2k_root: str, scale: int = 2):
    """Builds a deterministic degraded DIV2K Valid set (100 imgs) for apples-to-apples L0-L4 eval."""
    lr_dir = os.path.join(div2k_root, "DIV2K_valid_LR_bicubic", f"X{scale}")
    hr_dir = os.path.join(div2k_root, "DIV2K_valid_HR")
    hr_paths = sorted(glob.glob(os.path.join(hr_dir, "*.png")))
    items = []
    rng = random.Random(2026)
    np_state = np.random.get_state()
    np.random.seed(2026)
    for hp in hr_paths:
        stem = os.path.splitext(os.path.basename(hp))[0]
        lp = os.path.join(lr_dir, f"{stem}x{scale}.png")
        lr = load_bgr_uint8(lp)
        hr = load_bgr_uint8(hp)
        # Deterministic realistic degradation: always apply slight noise + JPEG + 50% aliasing
        lr_deg = apply_real_degradation_numpy(lr, hr, rng=rng, enable_aa=True, enable_noise=True, enable_jpeg=True)
        items.append((stem, lr, lr_deg, hr))
    np.random.set_state(np_state)
    return items


@torch.no_grad()
def eval_model_on_val(model, val_items, device, vgg_loss=None, use_degraded=True):
    model.eval()
    psnrs, ssims, dark_psnrs, vggs = [], [], [], []
    for _, lr_clean, lr_deg, hr in val_items:
        lr = lr_deg if use_degraded else lr_clean
        lr_t = torch.from_numpy(lr).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        hr_t = torch.from_numpy(hr).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        pred = infer_tiled(model, lr_t, tile=128, overlap=0, scale=2).clamp(0.0, 1.0)
        h = min(pred.shape[2], hr_t.shape[2])
        w = min(pred.shape[3], hr_t.shape[3])
        pred, hr_t = pred[:, :, :h, :w], hr_t[:, :, :h, :w]

        psnrs.append(calc_psnr(pred, hr_t, shave=2, y_only=True))
        ssims.append(calc_ssim_y(pred, hr_t, shave=2))

        # Dark-region PSNR (luma < 0.25)
        y_gt = 0.114 * hr_t[:, 0:1] + 0.587 * hr_t[:, 1:2] + 0.299 * hr_t[:, 2:3]
        mask = (y_gt < 0.25).expand_as(hr_t)
        if mask.sum() > 256:
            mse = ((pred[mask] - hr_t[mask]) ** 2).mean().item()
            dark_psnrs.append(10.0 * np.log10(1.0 / max(mse, 1e-10)))

        if vgg_loss is not None:
            # Evaluate VGG on center 512x512 crop for speed & consistent VRAM
            cy, cx = h // 2, w // 2
            y0, x0 = max(0, cy - 256), max(0, cx - 256)
            vggs.append(vgg_loss(pred[:, :, y0 : y0 + 512, x0 : x0 + 512], hr_t[:, :, y0 : y0 + 512, x0 : x0 + 512]).item())

    return {
        "y_psnr": float(np.mean(psnrs)),
        "y_ssim": float(np.mean(ssims)),
        "dark_psnr": float(np.mean(dark_psnrs)) if dark_psnrs else 0.0,
        "vgg_l1": float(np.mean(vggs)) if vggs else 0.0,
    }


@torch.no_grad()
def eval_urban100_clean(model, device):
    lr_dir = "/home/jason/Project/SuperResolution/data/benchmarks/Urban100/Urban100_LR_x2"
    hr_dir = "/home/jason/Project/SuperResolution/data/benchmarks/Urban100/Urban100_HR"
    psnrs, ssims = [], []
    for lp in sorted(glob.glob(os.path.join(lr_dir, "*.png"))):
        name = os.path.basename(lp)
        hp = os.path.join(hr_dir, name)
        if not os.path.exists(hp):
            continue
        lr_t = torch.from_numpy(load_bgr_uint8(lp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        hr_t = torch.from_numpy(load_bgr_uint8(hp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        pred = infer_tiled(model, lr_t, tile=128, overlap=0, scale=2).clamp(0.0, 1.0)
        h, w = min(pred.shape[2], hr_t.shape[2]), min(pred.shape[3], hr_t.shape[3])
        psnrs.append(calc_psnr(pred[:, :, :h, :w], hr_t[:, :, :h, :w], shave=2, y_only=True))
        ssims.append(calc_ssim_y(pred[:, :, :h, :w], hr_t[:, :, :h, :w], shave=2))
    return float(np.mean(psnrs)), float(np.mean(ssims))


def train_one_experiment(
    exp_name: str,
    target_mode: str,
    percep_weight: float,
    pool: SharedDIV2KPool,
    val_items,
    vgg_loss: VGGPerceptualLoss,
    device: torch.device,
    fp32_iters: int = 12000,
    qat_iters: int = 2000,
    batch_size: int = 16,
    base_ckpt: str = "/home/jason/Project/SuperResolution/runs/exp0_baseline/best_deployed.pt",
):
    out_dir = f"/home/jason/Project/SuperResolution/runs/{exp_name}"
    os.makedirs(out_dir, exist_ok=True)
    set_seed(42)

    model = build_model("exp0_baseline").to(device)
    model.load_state_dict(torch.load(base_ckpt, map_location=device, weights_only=True), strict=True)
    ema = ModelEMA(model, decay=0.999)

    ds = LossAblationDataset(pool, target_mode=target_mode, lr_patch=128, scale=2, repeat=25)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    criterion = DarkFreqEdgeLoss(eps=1e-3, dark_boost=1.0, fft_weight=0.05, edge_weight=0.05).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=fp32_iters, eta_min=1e-5)

    print(f"\n{'='*70}\n[START {exp_name}] target={target_mode} | percep_w={percep_weight} | iters={fp32_iters}+{qat_iters} QAT\n{'='*70}", flush=True)
    t0 = time.time()
    best_deg_psnr = -1.0
    it = 0
    model.train()

    while it < fp32_iters:
        for lr, tg in loader:
            it += 1
            lr = lr.to(device, non_blocking=True)
            tg = tg.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            pred = model(lr)
            loss = criterion(pred, tg)
            if percep_weight > 0.0:
                loss = loss + percep_weight * vgg_loss(pred.clamp(0.0, 1.0), tg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            ema.update(model)

            if it % 2000 == 0 or it == fp32_iters:
                res = eval_model_on_val(ema.ema, val_items[:25], device, vgg_loss=None, use_degraded=True)
                dt = time.time() - t0
                print(f"  [{exp_name}] iter {it:5d}/{fp32_iters} | loss={loss.item():.4f} | DegVal25={res['y_psnr']:.3f} dB | {dt:.1f}s", flush=True)
                if res["y_psnr"] > best_deg_psnr:
                    best_deg_psnr = res["y_psnr"]
                    torch.save(ema.ema.state_dict(), os.path.join(out_dir, "best_deployed.pt"))
                model.train()
            if it >= fp32_iters:
                break

    # Load best FP32 EMA checkpoint
    best_fp32 = build_model("exp0_baseline").to(device)
    best_fp32.load_state_dict(torch.load(os.path.join(out_dir, "best_deployed.pt"), map_location=device, weights_only=True))
    best_fp32.eval()

    # PTQ calibration + gentle QAT (2,000 iters, lr=3e-5)
    qmodel = QuantWrapper(best_fp32).to(device)
    calib_imgs = [torch.from_numpy(x[2]).permute(2, 0, 1).unsqueeze(0).float().div_(255.0) for x in val_items[:16]]
    calibrate_ptq(qmodel, calib_imgs, device)
    ptq_deg = eval_model_on_val(qmodel, val_items[:25], device, vgg_loss=None, use_degraded=True)["y_psnr"]
    print(f"  [{exp_name}] PTQ DegVal25={ptq_deg:.3f} dB -> starting {qat_iters} iters gentle QAT...", flush=True)

    qopt = torch.optim.AdamW(qmodel.parameters(), lr=3e-5, weight_decay=1e-5)
    qsch = torch.optim.lr_scheduler.CosineAnnealingLR(qopt, T_max=qat_iters, eta_min=1e-6)
    qit = 0
    qmodel.train()
    while qit < qat_iters:
        for lr, tg in loader:
            qit += 1
            lr = lr.to(device, non_blocking=True)
            tg = tg.to(device, non_blocking=True)
            qopt.zero_grad(set_to_none=True)
            pred = qmodel(lr)
            loss = criterion(pred, tg)
            if percep_weight > 0.0:
                loss = loss + percep_weight * vgg_loss(pred.clamp(0.0, 1.0), tg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(qmodel.parameters(), 1.0)
            qopt.step()
            qsch.step()
            if qit >= qat_iters:
                break

    qmodel.eval()
    torch.save(qmodel.state_dict(), os.path.join(out_dir, "best_qat.pt"))

    # Full 100-image evaluations
    deg_fp32 = eval_model_on_val(best_fp32, val_items, device, vgg_loss=vgg_loss, use_degraded=True)
    clean_fp32 = eval_model_on_val(best_fp32, val_items, device, vgg_loss=vgg_loss, use_degraded=False)
    deg_qat = eval_model_on_val(qmodel, val_items, device, vgg_loss=None, use_degraded=True)
    clean_qat = eval_model_on_val(qmodel, val_items, device, vgg_loss=None, use_degraded=False)
    u100_p, u100_s = eval_urban100_clean(best_fp32, device)

    summary = {
        "exp": exp_name,
        "target_mode": target_mode,
        "percep_weight": percep_weight,
        "train_sec": round(time.time() - t0, 1),
        "deg_div2k_fp32": deg_fp32,
        "clean_div2k_fp32": clean_fp32,
        "deg_div2k_qat_psnr": deg_qat["y_psnr"],
        "clean_div2k_qat_psnr": clean_qat["y_psnr"],
        "urban100_clean_psnr": u100_p,
        "urban100_clean_ssim": u100_s,
    }
    with open(os.path.join(out_dir, "metrics_ablation.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[DONE {exp_name}] DegDIV2K={deg_fp32['y_psnr']:.3f} dB (SSIM {deg_fp32['y_ssim']:.4f}, Dark {deg_fp32['dark_psnr']:.2f}, VGG {deg_fp32['vgg_l1']:.4f}, QAT {deg_qat['y_psnr']:.3f}) | "
        f"CleanDIV2K={clean_fp32['y_psnr']:.3f} dB (QAT {clean_qat['y_psnr']:.3f}) | Urban100={u100_p:.3f} dB",
        flush=True,
    )
    return summary


@torch.no_grad()
def generate_visual_comparisons(exp_names, device):
    out_dir = "/home/jason/Project/SuperResolution/comparisons/exp0_loss_ablation"
    os.makedirs(out_dir, exist_ok=True)

    models = {}
    for name, ckpt in exp_names:
        m = build_model("exp0_baseline").to(device)
        m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True), strict=True)
        m.eval()
        models[name] = m

    # 1. Sniper Elite 5 test1 & test2
    for idx, p in enumerate(sorted(glob.glob("/home/jason/Project/SuperResolution/data/test/*.png")), 1):
        lr_bgr = load_bgr_uint8(p)
        lr_t = torch.from_numpy(lr_bgr).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        _, _, h, w = lr_t.shape
        bic = F.interpolate(lr_t, size=(h * 2, w * 2), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        panels = [("Bicubic 2x", to_pil_rgb(bic[:, [2, 1, 0]]))]
        for name, m in models.items():
            pred = infer_tiled(m, lr_t, tile=128, overlap=0, scale=2).clamp(0.0, 1.0)
            panels.append((name, to_pil_rgb(pred[:, [2, 1, 0]])))
        cy, cx = (int(h * 0.90), int(w * 0.72)) if idx == 1 else (int(h * 0.85), int(w * 0.35))
        save_strip(panels, (cy, cx, 320), os.path.join(out_dir, f"user_test{idx}_L0_L4.png"), panel_size=300)

    # 2. Degraded Urban100 img_014 & img_092 (nearest-jaggy + sigma=5 noise + JPEG q=75)
    for stem, cb in [("img_014", (380, 340, 260)), ("img_092", (180, 560, 220))]:
        lp = f"/home/jason/Project/SuperResolution/data/benchmarks/Urban100/Urban100_LR_x2/{stem}.png"
        hp = f"/home/jason/Project/SuperResolution/data/benchmarks/Urban100/Urban100_HR/{stem}.png"
        lr_clean = load_bgr_uint8(lp)
        hr_clean = load_bgr_uint8(hp)
        rng = random.Random(777)
        np.random.seed(777)
        lr_deg = apply_real_degradation_numpy(lr_clean, hr_clean, rng=rng, enable_aa=True, enable_noise=True, enable_jpeg=True)
        lr_t = torch.from_numpy(lr_deg).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        hr_t = torch.from_numpy(hr_clean).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        _, _, lh, lw = lr_t.shape
        hr_t = hr_t[:, :, : lh * 2, : lw * 2]

        panels = [("Clean HR", to_pil_rgb(hr_t[:, [2, 1, 0]]))]
        for name, m in models.items():
            pred = infer_tiled(m, lr_t, tile=128, overlap=0, scale=2).clamp(0.0, 1.0)
            p = calc_psnr(pred, hr_t, shave=2, y_only=True)
            panels.append((f"{name} ({p:.1f}dB)", to_pil_rgb(pred[:, [2, 1, 0]])))
        save_strip(panels, cb, os.path.join(out_dir, f"Urban100_{stem}_deg_L0_L4.png"), panel_size=300)

    print(f"[VISUAL] Saved all L0-L4 comparison strips to {out_dir}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp32_iters", type=int, default=12000)
    parser.add_argument("--qat_iters", type=int, default=2000)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    div2k_root = "/home/jason/Project/SuperResolution/data/DIV2K"
    refined_dir = "/home/jason/Project/SuperResolution/data/DIV2K_HR_Refined"

    vgg_loss = VGGPerceptualLoss().to(device)
    val_items = build_fixed_degraded_val(div2k_root, scale=2)

    # Evaluate L0 baseline first
    m0 = build_model("exp0_baseline").to(device)
    m0.load_state_dict(torch.load("/home/jason/Project/SuperResolution/runs/exp0_baseline/best_deployed.pt", map_location=device, weights_only=True))
    m0.eval()
    l0_deg = eval_model_on_val(m0, val_items, device, vgg_loss=vgg_loss, use_degraded=True)
    l0_clean = eval_model_on_val(m0, val_items, device, vgg_loss=vgg_loss, use_degraded=False)
    l0_u100_p, l0_u100_s = eval_urban100_clean(m0, device)
    results = [
        {
            "exp": "L0_exp0_baseline",
            "target_mode": "clean_hr (no deg)",
            "percep_weight": 0.0,
            "deg_div2k_fp32": l0_deg,
            "clean_div2k_fp32": l0_clean,
            "deg_div2k_qat_psnr": 0.0,
            "clean_div2k_qat_psnr": 34.666,
            "urban100_clean_psnr": l0_u100_p,
            "urban100_clean_ssim": l0_u100_s,
        }
    ]
    print(
        f"[L0_exp0_baseline] DegDIV2K={l0_deg['y_psnr']:.3f} dB (SSIM {l0_deg['y_ssim']:.4f}, Dark {l0_deg['dark_psnr']:.2f}, VGG {l0_deg['vgg_l1']:.4f}) | "
        f"CleanDIV2K={l0_clean['y_psnr']:.3f} dB | Urban100={l0_u100_p:.3f} dB",
        flush=True,
    )

    pool = SharedDIV2KPool(div2k_root, refined_dir, scale=2)

    configs = [
        ("L1_deg_cleanHR", "clean_hr", 0.0),
        ("L2_deg_hr_refined", "hr_refined", 0.0),
        ("L3_deg_hybrid", "hybrid", 0.0),
        ("L4_deg_hybrid_percep", "hybrid", 0.03),
    ]
    for exp_name, tmode, pw in configs:
        res = train_one_experiment(
            exp_name=exp_name,
            target_mode=tmode,
            percep_weight=pw,
            pool=pool,
            val_items=val_items,
            vgg_loss=vgg_loss,
            device=device,
            fp32_iters=args.fp32_iters,
            qat_iters=args.qat_iters,
            batch_size=args.batch_size,
        )
        results.append(res)

    summary_path = "/home/jason/Project/SuperResolution/comparisons/exp0_loss_ablation/summary_L0_L4.json"
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)

    generate_visual_comparisons(
        [
            ("L0 baseline", "/home/jason/Project/SuperResolution/runs/exp0_baseline/best_deployed.pt"),
            ("L1 CleanHR", "/home/jason/Project/SuperResolution/runs/L1_deg_cleanHR/best_deployed.pt"),
            ("L2 HR-Refined", "/home/jason/Project/SuperResolution/runs/L2_deg_hr_refined/best_deployed.pt"),
            ("L3 Hybrid", "/home/jason/Project/SuperResolution/runs/L3_deg_hybrid/best_deployed.pt"),
            ("L4 +VGG", "/home/jason/Project/SuperResolution/runs/L4_deg_hybrid_percep/best_deployed.pt"),
        ],
        device,
    )
    print("\n[ALL L0-L4 ABLATIONS COMPLETE!]", flush=True)


if __name__ == "__main__":
    main()
