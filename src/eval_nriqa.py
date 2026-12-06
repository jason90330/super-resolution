import os
import sys
import glob
import json
import time
import random
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import pyiqa

sys.path.insert(0, "/home/jason/Project/SuperResolution/data/third_party/uvq")
from uvq1p5_pytorch.utils import uvq1p5

from models import build_model
from dataset import load_bgr_uint8
from metrics import calc_psnr, calc_ssim_y, infer_tiled
from train_realesrgan_distill import apply_real_degradation_numpy


class NRIQAScorer:
    """Computes CLIPIQA, CLIPIQA+, and Google YouTube UVQ 1.5 on RGB [0,1] tensors (1,3,H,W)."""

    def __init__(self, device: torch.device):
        self.device = device
        self.clipiqa = pyiqa.create_metric("clipiqa", device=device)
        self.clipiqa_plus = pyiqa.create_metric("clipiqa+", device=device)
        self.uvq = uvq1p5.UVQ1p5(eval_mode=True, pretrained=True).to(device).eval()

    @torch.inference_mode()
    def score(self, img_rgb_01: torch.Tensor) -> tuple[float, float, float]:
        x = img_rgb_01.clamp(0.0, 1.0)
        c1 = float(self.clipiqa(x).item())
        c2 = float(self.clipiqa_plus(x).item())
        # UVQ 1.5 expects (N, 1, 3, 1080, 1920) in [-1, 1] RGB
        x_uvq = F.interpolate(x, size=(1080, 1920), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        x_uvq = (x_uvq * 2.0 - 1.0).unsqueeze(1)
        u = float(self.uvq.uvq1p5_core(x_uvq).item())
        return c1, c2, u


@torch.inference_mode()
def eval_benchmark_nriqa(ds_name: str, lr_dir: str, hr_dir: str, models: dict, scorer: NRIQAScorer, device: torch.device, max_imgs: int = 0):
    lr_paths = sorted(glob.glob(os.path.join(lr_dir, "*.png")))
    if max_imgs > 0:
        lr_paths = lr_paths[:max_imgs]

    all_names = ["Bicubic 2x"] + list(models.keys()) + ["Clean HR"]
    res = {
        mode: {n: {"clipiqa": [], "clipiqa+": [], "uvq1p5": [], "psnr": []} for n in all_names}
        for mode in ["clean", "degraded"]
    }

    rng = random.Random(2026)
    np_state = np.random.get_state()
    np.random.seed(2026)

    for lp in lr_paths:
        fname = os.path.basename(lp)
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

            # Bicubic 2x
            bic = F.interpolate(lr_t, size=(lh * 2, lw * 2), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
            c1, c2, u = scorer.score(bic[:, [2, 1, 0]])
            res[mode]["Bicubic 2x"]["clipiqa"].append(c1)
            res[mode]["Bicubic 2x"]["clipiqa+"].append(c2)
            res[mode]["Bicubic 2x"]["uvq1p5"].append(u)
            res[mode]["Bicubic 2x"]["psnr"].append(calc_psnr(bic, hr_crop, shave=2, y_only=True))

            # Models
            for mname, model in models.items():
                pred = infer_tiled(model, lr_t, tile=128, overlap=0, scale=2).clamp(0.0, 1.0)
                c1, c2, u = scorer.score(pred[:, [2, 1, 0]])
                res[mode][mname]["clipiqa"].append(c1)
                res[mode][mname]["clipiqa+"].append(c2)
                res[mode][mname]["uvq1p5"].append(u)
                res[mode][mname]["psnr"].append(calc_psnr(pred, hr_crop, shave=2, y_only=True))

            # Clean HR ceiling (score once per image)
            if mode == "clean":
                c1, c2, u = scorer.score(hr_crop[:, [2, 1, 0]])
                for m in ["clean", "degraded"]:
                    res[m]["Clean HR"]["clipiqa"].append(c1)
                    res[m]["Clean HR"]["clipiqa+"].append(c2)
                    res[m]["Clean HR"]["uvq1p5"].append(u)
                    res[m]["Clean HR"]["psnr"].append(99.99)

    np.random.set_state(np_state)

    summary = {}
    for mode in ["clean", "degraded"]:
        summary[mode] = {}
        print(f"\n=== {ds_name} ({mode.upper()}, {len(lr_paths)} imgs) ===", flush=True)
        for n in all_names:
            d = res[mode][n]
            mc1, mc2, mu, mp = float(np.mean(d["clipiqa"])), float(np.mean(d["clipiqa+"])), float(np.mean(d["uvq1p5"])), float(np.mean(d["psnr"]))
            summary[mode][n] = {"clipiqa": round(mc1, 4), "clipiqa+": round(mc2, 4), "uvq1p5": round(mu, 4), "psnr": round(mp, 3)}
            print(f"  {n:16s} | CLIPIQA={mc1:.4f} | CLIPIQA+={mc2:.4f} | UVQ1.5={mu:.4f} | PSNR={mp:6.3f}", flush=True)
    return summary


@torch.inference_mode()
def eval_sniper_elite_nriqa(models: dict, scorer: NRIQAScorer, device: torch.device):
    paths = sorted(glob.glob("/home/jason/Project/SuperResolution/data/test/*.png"))
    all_names = ["Bicubic 2x"] + list(models.keys())
    res = {n: {"clipiqa": [], "clipiqa+": [], "uvq1p5": []} for n in all_names}
    for p in paths:
        lr_bgr = load_bgr_uint8(p)
        lr_t = torch.from_numpy(lr_bgr).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        _, _, h, w = lr_t.shape
        bic = F.interpolate(lr_t, size=(h * 2, w * 2), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        c1, c2, u = scorer.score(bic[:, [2, 1, 0]])
        res["Bicubic 2x"]["clipiqa"].append(c1)
        res["Bicubic 2x"]["clipiqa+"].append(c2)
        res["Bicubic 2x"]["uvq1p5"].append(u)
        for mname, model in models.items():
            pred = infer_tiled(model, lr_t, tile=128, overlap=0, scale=2).clamp(0.0, 1.0)
            c1, c2, u = scorer.score(pred[:, [2, 1, 0]])
            res[mname]["clipiqa"].append(c1)
            res[mname]["clipiqa+"].append(c2)
            res[mname]["uvq1p5"].append(u)

    summary = {}
    print(f"\n=== Sniper Elite 5 Real 1080p->4K ({len(paths)} imgs) ===", flush=True)
    for n in all_names:
        d = res[n]
        mc1, mc2, mu = float(np.mean(d["clipiqa"])), float(np.mean(d["clipiqa+"])), float(np.mean(d["uvq1p5"]))
        summary[n] = {"clipiqa": round(mc1, 4), "clipiqa+": round(mc2, 4), "uvq1p5": round(mu, 4)}
        print(f"  {n:16s} | CLIPIQA={mc1:.4f} | CLIPIQA+={mc2:.4f} | UVQ1.5={mu:.4f}", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra", nargs="*", default=[], help="Extra name:ckpt pairs to evaluate")
    parser.add_argument("--out_json", default="/home/jason/Project/SuperResolution/comparisons/exp0_loss_ablation/nriqa_L0_L4.json")
    args = parser.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scorer = NRIQAScorer(device)

    ckpts = [
        ("L0 baseline", "/home/jason/Project/SuperResolution/runs/exp0_baseline/best_deployed.pt"),
        ("L1 CleanHR", "/home/jason/Project/SuperResolution/runs/L1_deg_cleanHR/best_deployed.pt"),
        ("L2 HR-Refined", "/home/jason/Project/SuperResolution/runs/L2_deg_hr_refined/best_deployed.pt"),
        ("L3 Hybrid", "/home/jason/Project/SuperResolution/runs/L3_deg_hybrid/best_deployed.pt"),
        ("L4 +VGG", "/home/jason/Project/SuperResolution/runs/L4_deg_hybrid_percep/best_deployed.pt"),
    ]
    for item in args.extra:
        name, path = item.split(":", 1)
        ckpts.append((name, path))

    models = {}
    for name, path in ckpts:
        m = build_model("exp0_baseline").to(device)
        m.load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=True)
        m.eval()
        models[name] = m

    bench_root = "/home/jason/Project/SuperResolution/data/benchmarks"
    out = {}
    out["Set5"] = eval_benchmark_nriqa("Set5", os.path.join(bench_root, "Set5/Set5_LR_x2"), os.path.join(bench_root, "Set5/Set5_HR"), models, scorer, device)
    out["Set14"] = eval_benchmark_nriqa("Set14", os.path.join(bench_root, "Set14/Set14_LR_x2"), os.path.join(bench_root, "Set14/Set14_HR"), models, scorer, device)
    out["Urban100"] = eval_benchmark_nriqa("Urban100", os.path.join(bench_root, "Urban100/Urban100_LR_x2"), os.path.join(bench_root, "Urban100/Urban100_HR"), models, scorer, device)
    out["SniperElite5"] = eval_sniper_elite_nriqa(models, scorer, device)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] NR-IQA evaluation finished in {time.time() - t0:.1f}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
