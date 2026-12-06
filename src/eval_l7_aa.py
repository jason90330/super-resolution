import os
import sys
import glob
import json
import time
import numpy as np
import torch
import torch.nn.functional as F

from models import build_model
from dataset import load_bgr_uint8
from metrics import calc_psnr, calc_ssim_y, infer_tiled
from eval_nriqa import NRIQAScorer, eval_sniper_elite_nriqa
from train_aa_specialist import eval_aa_val
from compare_teachers import to_pil_rgb, save_strip


@torch.inference_mode()
def eval_point_and_clean(ds_name: str, lr_dir: str, hr_dir: str, models: dict, scorer: NRIQAScorer, device: torch.device):
    lr_paths = sorted(glob.glob(os.path.join(lr_dir, "*.png")))
    all_names = ["Bicubic 2x"] + list(models.keys()) + ["Clean HR"]
    res = {
        mode: {n: {"psnr": [], "ssim": [], "clipiqa": [], "clipiqa+": [], "uvq1p5": []} for n in all_names}
        for mode in ["clean", "point_1spp"]
    }

    for lp in lr_paths:
        fname = os.path.basename(lp)
        hp = os.path.join(hr_dir, fname)
        if not os.path.exists(hp):
            continue
        lr_clean = load_bgr_uint8(lp)
        hr_clean = load_bgr_uint8(hp)
        # Exact 1-spp point-sampled aliased LR (simulating GPU rasterizer without MSAA)
        lh, lw = lr_clean.shape[:2]
        hr_crop_np = hr_clean[: lh * 2, : lw * 2]
        lr_point = hr_crop_np[::2, ::2].copy()
        hr_t = torch.from_numpy(hr_crop_np).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)

        for mode, lr_np in [("clean", lr_clean), ("point_1spp", lr_point)]:
            lr_t = torch.from_numpy(lr_np).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            bic = F.interpolate(lr_t, size=(lh * 2, lw * 2), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
            c1, c2, u = scorer.score(bic[:, [2, 1, 0]])
            res[mode]["Bicubic 2x"]["psnr"].append(calc_psnr(bic, hr_t, shave=2, y_only=True))
            res[mode]["Bicubic 2x"]["ssim"].append(calc_ssim_y(bic, hr_t, shave=2))
            res[mode]["Bicubic 2x"]["clipiqa"].append(c1)
            res[mode]["Bicubic 2x"]["clipiqa+"].append(c2)
            res[mode]["Bicubic 2x"]["uvq1p5"].append(u)

            for mname, model in models.items():
                pred = infer_tiled(model, lr_t, tile=128, overlap=0, scale=2).clamp(0.0, 1.0)
                c1, c2, u = scorer.score(pred[:, [2, 1, 0]])
                res[mode][mname]["psnr"].append(calc_psnr(pred, hr_t, shave=2, y_only=True))
                res[mode][mname]["ssim"].append(calc_ssim_y(pred, hr_t, shave=2))
                res[mode][mname]["clipiqa"].append(c1)
                res[mode][mname]["clipiqa+"].append(c2)
                res[mode][mname]["uvq1p5"].append(u)

            if mode == "clean":
                c1, c2, u = scorer.score(hr_t[:, [2, 1, 0]])
                for m in ["clean", "point_1spp"]:
                    res[m]["Clean HR"]["psnr"].append(99.99)
                    res[m]["Clean HR"]["ssim"].append(1.0)
                    res[m]["Clean HR"]["clipiqa"].append(c1)
                    res[m]["Clean HR"]["clipiqa+"].append(c2)
                    res[m]["Clean HR"]["uvq1p5"].append(u)

    summary = {}
    for mode in ["clean", "point_1spp"]:
        summary[mode] = {}
        print(f"\n=== {ds_name} ({mode.upper()}, {len(lr_paths)} imgs) ===", flush=True)
        for n in all_names:
            d = res[mode][n]
            summary[mode][n] = {k: round(float(np.mean(v)), 4 if k != "psnr" else 3) for k, v in d.items()}
            s = summary[mode][n]
            print(
                f"  {n:16s} | PSNR={s['psnr']:6.3f} | SSIM={s['ssim']:.4f} | "
                f"CLIPIQA={s['clipiqa']:.4f} | CLIPIQA+={s['clipiqa+']:.4f} | UVQ1.5={s['uvq1p5']:.4f}",
                flush=True,
            )
    return summary


@torch.inference_mode()
def save_l7_visuals(models: dict, device: torch.device, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

    # 1. AA_Synth Val samples (00000, 00003, 00007)
    val_root = "/home/jason/Project/SuperResolution/data/AA_Synth/val"
    for sid in ["00000", "00003", "00007"]:
        lp = os.path.join(val_root, "LR", f"{sid}.png")
        hp = os.path.join(val_root, "HR", f"{sid}.png")
        lr_t = torch.from_numpy(load_bgr_uint8(lp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        hr_t = torch.from_numpy(load_bgr_uint8(hp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        bic = F.interpolate(lr_t, size=hr_t.shape[2:], mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        panels = [(f"Bicubic ({calc_psnr(bic, hr_t, 2, True):.1f}dB)", to_pil_rgb(bic[:, [2, 1, 0]]))]
        for name, m in models.items():
            pred = infer_tiled(m, lr_t, tile=128, overlap=0, scale=2).clamp(0.0, 1.0)
            panels.append((f"{name} ({calc_psnr(pred, hr_t, 2, True):.1f}dB)", to_pil_rgb(pred[:, [2, 1, 0]])))
        panels.append(("16x-SSAA GT", to_pil_rgb(hr_t[:, [2, 1, 0]])))
        save_strip(panels, (160, 160, 180), os.path.join(out_dir, f"AA_Synth_{sid}_L0_L6_L7.png"), panel_size=300)

    # 2. 1-spp Point-Sampled Urban100 (img_014, img_092) & Set14 (ppt3)
    picks = [
        ("Urban100_014", "/home/jason/Project/SuperResolution/data/benchmarks/Urban100/Urban100_HR/img_014.png", (380, 340, 260)),
        ("Urban100_092", "/home/jason/Project/SuperResolution/data/benchmarks/Urban100/Urban100_HR/img_092.png", (180, 560, 220)),
        ("Set14_ppt3", "/home/jason/Project/SuperResolution/data/benchmarks/Set14/Set14_HR/ppt3.png", (120, 80, 180)),
    ]
    for tag, hp, cb in picks:
        hr_np = load_bgr_uint8(hp)
        H, W = (hr_np.shape[0] // 2) * 2, (hr_np.shape[1] // 2) * 2
        hr_np = hr_np[:H, :W]
        lr_pt = hr_np[::2, ::2].copy()
        lr_t = torch.from_numpy(lr_pt).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        hr_t = torch.from_numpy(hr_np).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        bic = F.interpolate(lr_t, size=(H, W), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        panels = [(f"Bicubic ({calc_psnr(bic, hr_t, 2, True):.1f}dB)", to_pil_rgb(bic[:, [2, 1, 0]]))]
        for name, m in models.items():
            pred = infer_tiled(m, lr_t, tile=128, overlap=0, scale=2).clamp(0.0, 1.0)
            panels.append((f"{name} ({calc_psnr(pred, hr_t, 2, True):.1f}dB)", to_pil_rgb(pred[:, [2, 1, 0]])))
        panels.append(("Clean HR", to_pil_rgb(hr_t[:, [2, 1, 0]])))
        save_strip(panels, cb, os.path.join(out_dir, f"{tag}_point1spp_L0_L6_L7.png"), panel_size=300)

    # 3. Sniper Elite 5 test1 & test2
    for idx, p in enumerate(sorted(glob.glob("/home/jason/Project/SuperResolution/data/test/*.png")), 1):
        lr_t = torch.from_numpy(load_bgr_uint8(p)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        _, _, h, w = lr_t.shape
        bic = F.interpolate(lr_t, size=(h * 2, w * 2), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        panels = [("Bicubic 2x", to_pil_rgb(bic[:, [2, 1, 0]]))]
        for name, m in models.items():
            pred = infer_tiled(m, lr_t, tile=128, overlap=0, scale=2).clamp(0.0, 1.0)
            panels.append((name, to_pil_rgb(pred[:, [2, 1, 0]])))
        cy, cx = (int(h * 0.90), int(w * 0.72)) if idx == 1 else (int(h * 0.85), int(w * 0.35))
        save_strip(panels, (cy, cx, 320), os.path.join(out_dir, f"user_test{idx}_L0_L6_L7.png"), panel_size=300)

    print(f"[VISUAL] Saved all L7 AA visual comparison strips -> {out_dir}", flush=True)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scorer = NRIQAScorer(device)

    ckpts = [
        ("L0 baseline", "/home/jason/Project/SuperResolution/runs/exp0_baseline/best_deployed.pt"),
        ("L6 GAN+CLIP", "/home/jason/Project/SuperResolution/runs/L6_gan_clipiqa_guided/best_deployed.pt"),
        ("L7 AA-Spec", "/home/jason/Project/SuperResolution/runs/L7_aa_specialist/best_deployed.pt"),
    ]
    models = {}
    for name, path in ckpts:
        m = build_model("exp0_baseline").to(device)
        m.load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=True)
        m.eval()
        models[name] = m

    # 1. AA_Synth Val comparison
    val_root = "/home/jason/Project/SuperResolution/data/AA_Synth/val"
    print("\n=== AA_Synth Val (20 1-spp aliased scenes) ===", flush=True)
    aa_res = {}
    for name, m in models.items():
        p, s, e = eval_aa_val(m, val_root, device)
        aa_res[name] = {"psnr": round(p, 3), "ssim": round(s, 4), "edge_psnr": round(e, 3)}
        print(f"  {name:16s} | Y-PSNR={p:6.3f} dB | Y-SSIM={s:.4f} | Edge-PSNR={e:6.3f} dB", flush=True)

    # 2. Benchmarks (Clean & 1-spp Point-Sampled)
    bench_root = "/home/jason/Project/SuperResolution/data/benchmarks"
    out = {"AA_Synth_Val": aa_res}
    out["Set5"] = eval_point_and_clean("Set5", os.path.join(bench_root, "Set5/Set5_LR_x2"), os.path.join(bench_root, "Set5/Set5_HR"), models, scorer, device)
    out["Set14"] = eval_point_and_clean("Set14", os.path.join(bench_root, "Set14/Set14_LR_x2"), os.path.join(bench_root, "Set14/Set14_HR"), models, scorer, device)
    out["Urban100"] = eval_point_and_clean("Urban100", os.path.join(bench_root, "Urban100/Urban100_LR_x2"), os.path.join(bench_root, "Urban100/Urban100_HR"), models, scorer, device)
    out["SniperElite5"] = eval_sniper_elite_nriqa(models, scorer, device)

    out_dir = "/home/jason/Project/SuperResolution/comparisons/exp0_loss_ablation/L7_aa_visuals"
    save_l7_visuals(models, device, out_dir)
    with open(os.path.join(out_dir, "eval_L0_L6_L7.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] L7 evaluation finished in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
