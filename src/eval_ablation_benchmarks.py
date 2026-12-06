import os
import glob
import json
import random
import numpy as np
import torch
import torch.nn.functional as F

from models import build_model
from dataset import load_bgr_uint8
from metrics import calc_psnr, calc_ssim_y, infer_tiled
from train_realesrgan_distill import apply_real_degradation_numpy
from compare_teachers import to_pil_rgb, save_strip


@torch.no_grad()
def eval_dataset(ds_name: str, lr_dir: str, hr_dir: str, models: dict, device: torch.device, visual_picks: dict, out_dir: str):
    lr_paths = sorted(glob.glob(os.path.join(lr_dir, "*.png")))
    results = {
        mode: {mname: {"psnr": [], "ssim": []} for mname in ["Bicubic 2x"] + list(models.keys())}
        for mode in ["clean", "degraded"]
    }

    rng = random.Random(2026)
    np_state = np.random.get_state()
    np.random.seed(2026)

    for lp in lr_paths:
        fname = os.path.basename(lp)
        stem = os.path.splitext(fname)[0]
        hp = os.path.join(hr_dir, fname)
        if not os.path.exists(hp):
            continue

        lr_clean = load_bgr_uint8(lp)
        hr_clean = load_bgr_uint8(hp)
        lr_deg = apply_real_degradation_numpy(lr_clean, hr_clean, rng=rng, enable_aa=True, enable_noise=True, enable_jpeg=True)

        hr_t = torch.from_numpy(hr_clean).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)

        for mode, lr_np in [("clean", lr_clean), ("degraded", lr_deg)]:
            lr_t = torch.from_numpy(lr_np).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            _, _, lh, lw = lr_t.shape
            hr_crop = hr_t[:, :, : lh * 2, : lw * 2]

            bic = F.interpolate(lr_t, size=(lh * 2, lw * 2), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
            p_bic = calc_psnr(bic, hr_crop, shave=2, y_only=True)
            s_bic = calc_ssim_y(bic, hr_crop, shave=2)
            results[mode]["Bicubic 2x"]["psnr"].append(p_bic)
            results[mode]["Bicubic 2x"]["ssim"].append(s_bic)

            panels = [(f"Bicubic ({p_bic:.1f}dB)", to_pil_rgb(bic[:, [2, 1, 0]]))] if stem in visual_picks else None

            for mname, model in models.items():
                pred = infer_tiled(model, lr_t, tile=128, overlap=0, scale=2).clamp(0.0, 1.0)
                p = calc_psnr(pred, hr_crop, shave=2, y_only=True)
                s = calc_ssim_y(pred, hr_crop, shave=2)
                results[mode][mname]["psnr"].append(p)
                results[mode][mname]["ssim"].append(s)
                if panels is not None:
                    panels.append((f"{mname} ({p:.1f}dB)", to_pil_rgb(pred[:, [2, 1, 0]])))

            if panels is not None:
                panels.append(("Clean HR", to_pil_rgb(hr_crop[:, [2, 1, 0]])))
                crop_box = visual_picks[stem]
                if crop_box is None:
                    H, W = hr_crop.shape[2], hr_crop.shape[3]
                    cs = max(96, min(220, min(H, W) // 2))
                    crop_box = (H // 2 - cs // 2, W // 2 - cs // 2, cs)
                save_path = os.path.join(out_dir, f"{ds_name}_{stem}_{mode}_concat.png")
                save_strip(panels, crop_box, save_path, panel_size=260)

    np.random.set_state(np_state)

    summary = {}
    for mode in ["clean", "degraded"]:
        summary[mode] = {}
        print(f"\n=== {ds_name} ({mode.upper()}, {len(lr_paths)} imgs) ===", flush=True)
        for mname, vals in results[mode].items():
            mp = float(np.mean(vals["psnr"]))
            ms = float(np.mean(vals["ssim"]))
            summary[mode][mname] = {"y_psnr": round(mp, 3), "y_ssim": round(ms, 4)}
            print(f"  {mname:16s} | Y-PSNR={mp:6.3f} dB | Y-SSIM={ms:.4f}", flush=True)
    return summary


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = "/home/jason/Project/SuperResolution/comparisons/exp0_loss_ablation/benchmarks"
    os.makedirs(out_dir, exist_ok=True)

    ckpts = [
        ("L0 baseline", "/home/jason/Project/SuperResolution/runs/exp0_baseline/best_deployed.pt"),
        ("L1 CleanHR", "/home/jason/Project/SuperResolution/runs/L1_deg_cleanHR/best_deployed.pt"),
        ("L2 HR-Refined", "/home/jason/Project/SuperResolution/runs/L2_deg_hr_refined/best_deployed.pt"),
        ("L3 Hybrid", "/home/jason/Project/SuperResolution/runs/L3_deg_hybrid/best_deployed.pt"),
        ("L4 +VGG", "/home/jason/Project/SuperResolution/runs/L4_deg_hybrid_percep/best_deployed.pt"),
    ]
    models = {}
    for name, path in ckpts:
        m = build_model("exp0_baseline").to(device)
        m.load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=True)
        m.eval()
        models[name] = m

    bench_root = "/home/jason/Project/SuperResolution/data/benchmarks"
    datasets = [
        (
            "Set5",
            os.path.join(bench_root, "Set5/Set5_LR_x2"),
            os.path.join(bench_root, "Set5/Set5_HR"),
            {"butterfly": (60, 40, 128), "baby": (160, 180, 160)},
        ),
        (
            "Set14",
            os.path.join(bench_root, "Set14/Set14_LR_x2"),
            os.path.join(bench_root, "Set14/Set14_HR"),
            {"zebra": (120, 180, 180), "baboon": (60, 180, 180), "ppt3": (120, 80, 180)},
        ),
        (
            "Urban100",
            os.path.join(bench_root, "Urban100/Urban100_LR_x2"),
            os.path.join(bench_root, "Urban100/Urban100_HR"),
            {"img_004": (240, 320, 240), "img_014": (380, 340, 260), "img_092": (180, 560, 220)},
        ),
    ]

    all_summary = {}
    for ds_name, lr_dir, hr_dir, picks in datasets:
        all_summary[ds_name] = eval_dataset(ds_name, lr_dir, hr_dir, models, device, picks, out_dir)

    with open(os.path.join(out_dir, "benchmarks_L0_L4.json"), "w") as f:
        json.dump(all_summary, f, indent=2)
    print(f"\n[DONE] Saved all concat images & JSON to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
