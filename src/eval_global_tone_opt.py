import os
import json
import time
import glob
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from post_net import GlobalToneChain
from metrics import calc_psnr


def load_bgr_tensor(path: str, device: torch.device) -> torch.Tensor:
    img = np.array(Image.open(path).convert("RGB"), dtype=np.uint8)[:, :, ::-1].copy()
    return torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)


@torch.no_grad()
def global_tone_opt_a_algebraic(x_u8_norm: torch.Tensor, luma_w: torch.Tensor, gamma: float, sat: float, contrast: float):
    """
    Opt A (100% runtime-tunable, 0 approximation error):
      - Assumes x/255 absorbed into backbone output quant scale
      - Exact Zero-DCE gamma x2
      - Exact algebraic collapse of sat + contrast:
          y0 = (c*s)*y + (c*(1-s)*L + 0.5*(1-c))
        Cuts 6 full-res 256^2x3 ops down to 2 full-res 256^2x3 ops + 1 single-ch 256^2x1 op.
    """
    y = x_u8_norm.clamp(0.0, 1.0)
    a = (1.0 - gamma) * 1.5
    y = y + a * y * (1.0 - y)
    y = y + a * y * (1.0 - y)
    y = y.clamp(0.0, 1.0)

    luma = F.conv2d(y, luma_w)  # 256^2 x 1
    k1 = contrast * sat
    k2 = contrast * (1.0 - sat)
    k3 = 0.5 * (1.0 - contrast)
    y0 = (k1 * y + (k2 * luma + k3)).clamp(0.0, 1.0)
    return y0


@torch.no_grad()
def global_tone_opt_b_1iter_algebraic(x_u8_norm: torch.Tensor, luma_w: torch.Tensor, gamma: float, sat: float, contrast: float):
    """
    Opt B (100% runtime-tunable, no LUT needed):
      - Replaces 2-iter Zero-DCE with calibrated 1-iter quadratic curve
      - Exact algebraic collapse of sat + contrast
    """
    y = x_u8_norm.clamp(0.0, 1.0)
    # Best-fit 1-iter coefficient for matching 2-iter Zero-DCE:
    # 2-iter: y + 2a*y(1-y) + a^2*y(1-y)(1-2y) ≈ y + a1*y(1-y) with a1 = 2*a (clamped)
    a = (1.0 - gamma) * 1.5
    a1 = 2.0 * a
    y = (y + a1 * y * (1.0 - y)).clamp(0.0, 1.0)

    luma = F.conv2d(y, luma_w)
    k1 = contrast * sat
    k2 = contrast * (1.0 - sat)
    k3 = 0.5 * (1.0 - contrast)
    y0 = (k1 * y + (k2 * luma + k3)).clamp(0.0, 1.0)
    return y0


@torch.no_grad()
def global_tone_opt_c_lut_algebraic(x_u8_norm: torch.Tensor, luma_w: torch.Tensor, gamma: float, sat: float, contrast: float):
    """
    Opt C1 (1D 256-entry LUT + runtime-tunable algebraic sat+contrast):
      - CPU precomputes 256-entry LUT for x/255 -> gamma x2 -> clamp[0,1]
      - NPU runs 1 LUT lookup + luma 1x1 + algebraic sat/contrast (4 nodes total!)
    """
    # Build 256-entry LUT
    grid = torch.arange(256, device=x_u8_norm.device, dtype=torch.float32) / 255.0
    a = (1.0 - gamma) * 1.5
    lut = grid + a * grid * (1.0 - grid)
    lut = (lut + a * lut * (1.0 - lut)).clamp(0.0, 1.0)

    idx = torch.round(x_u8_norm.clamp(0.0, 1.0) * 255.0).long()
    y = lut[idx]

    luma = F.conv2d(y, luma_w)
    k1 = contrast * sat
    k2 = contrast * (1.0 - sat)
    k3 = 0.5 * (1.0 - contrast)
    y0 = (k1 * y + (k2 * luma + k3)).clamp(0.0, 1.0)
    return y0


@torch.no_grad()
def global_tone_opt_d_lut_color1x1(x_u8_norm: torch.Tensor, luma_w: torch.Tensor, gamma: float, sat: float, contrast: float):
    """
    Opt C2 (1D 256-entry LUT + Single 1x1 Color Matrix Conv 3->3):
      - CPU precomputes 256-entry LUT + 12-float 3x3 color matrix (W, b)
      - NPU runs ONLY 2 nodes @ 256^2x3: [1D LUT] -> [Conv 1x1 (3->3) + Clip[0,1]]!
    """
    grid = torch.arange(256, device=x_u8_norm.device, dtype=torch.float32) / 255.0
    a = (1.0 - gamma) * 1.5
    lut = grid + a * grid * (1.0 - grid)
    lut = (lut + a * lut * (1.0 - lut)).clamp(0.0, 1.0)

    idx = torch.round(x_u8_norm.clamp(0.0, 1.0) * 255.0).long()
    y = lut[idx]

    # Exact 3x3 color matrix: W = c * (s * I + (1 - s) * 1 * w^T), b = 0.5 * (1 - c) * 1
    w_vec = luma_w.view(1, 3)  # (1, 3)
    eye3 = torch.eye(3, device=y.device)
    ones3 = torch.ones((3, 1), device=y.device)
    W = (contrast * (sat * eye3 + (1.0 - sat) * (ones3 @ w_vec))).view(3, 3, 1, 1)
    b = torch.full((3,), 0.5 * (1.0 - contrast), device=y.device)
    y0 = F.conv2d(y, W, b).clamp(0.0, 1.0)
    return y0


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref_chain = GlobalToneChain().to(device).eval()
    luma_w = ref_chain.luma_conv.weight

    # Load 20 DIV2K valid images (quantized to realistic u8 SR output)
    paths = sorted(glob.glob("/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_valid_HR/*.png"))[:20]
    imgs = [load_bgr_tensor(p, device) for p in paths]

    # Parameter presets covering default [0.85, 1.3, 1.0] + dark/bright/vivid extremes
    presets = [
        ("default (0.85, 1.3, 1.0)", 0.85, 1.3, 1.0),
        ("bright  (0.65, 1.2, 1.1)", 0.65, 1.2, 1.1),
        ("darken  (1.20, 1.1, 1.05)", 1.20, 1.1, 1.05),
        ("vivid   (0.80, 1.5, 1.15)", 0.80, 1.5, 1.15),
    ]

    methods = [
        ("OptA_Algebraic (exact, runtime-tunable)", global_tone_opt_a_algebraic, 10, 1920),
        ("OptB_1Iter_Alg (approx, runtime-tunable)", global_tone_opt_b_1iter_algebraic, 7, 1344),
        ("OptC1_LUT_Alg  (exact, 1D-LUT + runtime)", global_tone_opt_c_lut_algebraic, 4, 832),
        ("OptC2_LUT_1x1  (exact, 1D-LUT + 1x1 3->3)", global_tone_opt_d_lut_color1x1, 2, 576),
    ]

    print("=== Global Tone Chain Optimization Verification (20 DIV2K images x 4 presets) ===")
    print(f"Baseline: 15 full-res 256^2x3 ops | ~2,944 KB tensor I/O per tile\n")

    results = {}
    for mname, fn, n_ops, io_kb in methods:
        psnrs, max_diffs, u8_diffs = [], [], []
        for pname, g, s, c in presets:
            for img in imgs:
                y_ref = ref_chain(img, gamma=g, sat=s, contrast=c)
                y_opt = fn(img, luma_w, g, s, c)
                diff = (y_ref - y_opt).abs()
                max_diffs.append(diff.max().item())
                u8_diffs.append((torch.round(y_ref * 255.0) - torch.round(y_opt * 255.0)).abs().mean().item())
                psnrs.append(calc_psnr(y_opt, y_ref, shave=0, y_only=False))

        res = {
            "ops_256": n_ops,
            "io_kb_per_tile": io_kb,
            "io_saving_pct": round((1.0 - io_kb / 2944.0) * 100.0, 1),
            "psnr_vs_baseline": float(np.mean(psnrs)),
            "max_abs_diff": float(np.max(max_diffs)),
            "mean_u8_diff": float(np.mean(u8_diffs)),
        }
        results[mname] = res
        print(
            f"  {mname:42s} | ops={n_ops:2d}/15 | IO={io_kb:4d}KB (-{res['io_saving_pct']:4.1f}%) | "
            f"PSNR={res['psnr_vs_baseline']:6.2f} dB | max_diff={res['max_abs_diff']:.2e} | mean_u8_err={res['mean_u8_diff']:.4f}"
        )

    # Also measure PyTorch GPU throughput speedup on 256x256 batch=32
    x_bench = torch.rand(32, 3, 256, 256, device=device)
    print("\n=== GPU Latency Micro-benchmark (bs=32, 256x256x3, 200 iters) ===")
    for label, fn_call in [
        ("Baseline (15 ops)", lambda: ref_chain(x_bench, 0.85, 1.3, 1.0)),
        ("OptA_Algebraic (10 ops)", lambda: global_tone_opt_a_algebraic(x_bench, luma_w, 0.85, 1.3, 1.0)),
        ("OptB_1Iter_Alg (7 ops)", lambda: global_tone_opt_b_1iter_algebraic(x_bench, luma_w, 0.85, 1.3, 1.0)),
        ("OptC1_LUT_Alg (4 ops)", lambda: global_tone_opt_c_lut_algebraic(x_bench, luma_w, 0.85, 1.3, 1.0)),
        ("OptC2_LUT_1x1 (2 ops)", lambda: global_tone_opt_d_lut_color1x1(x_bench, luma_w, 0.85, 1.3, 1.0)),
    ]:
        for _ in range(20):
            _ = fn_call()
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(200):
            _ = fn_call()
        torch.cuda.synchronize()
        ms = (time.time() - t0) / 200.0 * 1000.0
        print(f"  {label:28s} : {ms:.3f} ms/batch")

    with open("/home/jason/Project/SuperResolution/runs/global_tone_opt_metrics.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
