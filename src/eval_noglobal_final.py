import os
import glob
import json
import time
import numpy as np
import torch
import torch.nn.functional as F

from metrics import calc_psnr, calc_ssim_y
from post_net import PostNet
from train_postnet_defog import _load_bgr, _to_pil_rgb, save_row_strip
from train_postnet_defog_ms import MultiScaleAffineDefogHead
from train_unicolor_ms_v2 import UniColorMSV2
from train_unicolor_noglobal_lite import UniColorNoGlobal
from eval_gctx_ablation import compute_global_gctx, forward_v2_with_override_gctx, run_tiled_hr, measure_cross_seam


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = "/home/jason/Project/SuperResolution/data/Defog_Synth"
    out_dir = "/home/jason/Project/SuperResolution/comparisons/old_vs_noglobal"
    os.makedirs(out_dir, exist_ok=True)

    m_old_defog = MultiScaleAffineDefogHead().to(device).eval()
    m_old_defog.load_state_dict(
        torch.load("/home/jason/Project/SuperResolution/runs/postnet_v5_ms_defog/best_defog_ms_head.pt", map_location=device, weights_only=True)
    )
    m_old_post = PostNet(
        gain_min=0.75, gain_max=2.20, use_v3_smooth=True, fast_128_input=True, use_relu=True
    ).to(device).eval()
    m_old_post.local_head.load_state_dict(
        torch.load("/home/jason/Project/SuperResolution/runs/postnet_v4_dark_hump_fast128_relu/best_postnet_head.pt", map_location=device, weights_only=True)
    )

    m_lite = UniColorNoGlobal(ch_loc=8, ch_ctx=12, defog_smooth_k=5).to(device).eval()
    m_lite.load_state_dict(
        torch.load("/home/jason/Project/SuperResolution/runs/unicolor_noglobal_lite/best_unicolor_noglobal_lite.pt", map_location=device, weights_only=True)
    )

    m_24 = UniColorNoGlobal(ch_loc=8, ch_ctx=24, defog_smooth_k=3).to(device).eval()
    m_24.load_state_dict(
        torch.load("/home/jason/Project/SuperResolution/runs/unicolor_noglobal_lite/best_unicolor_noglobal_24ch.pt", map_location=device, weights_only=True)
    )

    m_v2 = UniColorMSV2(ch_loc=8, ch_ctx=24).to(device).eval()
    m_v2.load_state_dict(
        torch.load("/home/jason/Project/SuperResolution/runs/unicolor_ms_v2/best_unicolor_ms_v2.pt", map_location=device, weights_only=True)
    )

    # 1. 100-Val 4-Tile quantitative comparison
    cats = ["day_fog", "night_mist", "battle_smoke", "clear"]
    val_paths = sorted(glob.glob(os.path.join(root, "val", "hazy", "*.png")))
    modes = ["old_v5_ms", "noglobal_lite_12ch", "noglobal_24ch", "v2_shared_gctx"]
    stats = {m: {c: {"psnr": [], "ssim": [], "seam": []} for c in cats} for m in modes}

    with torch.no_grad():
        for hp in val_paths:
            fn = os.path.basename(hp)
            cat = next(c for c in cats if c in fn)
            cp = os.path.join(root, "val", "clean", fn)
            hz = torch.from_numpy(_load_bgr(hp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            cl = torch.from_numpy(_load_bgr(cp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)

            g_sh = compute_global_gctx(m_v2, hz)
            outs = {
                "old_v5_ms": run_tiled_hr(lambda p: m_old_defog(p, strength=1.0)[0], hz),
                "noglobal_lite_12ch": run_tiled_hr(lambda p: m_lite(p, defog=1.0), hz),
                "noglobal_24ch": run_tiled_hr(lambda p: m_24(p, defog=1.0), hz),
                "v2_shared_gctx": run_tiled_hr(lambda p: forward_v2_with_override_gctx(m_v2, p, g_sh, defog=1.0), hz),
            }
            for m, o in outs.items():
                stats[m][cat]["psnr"].append(calc_psnr(o, cl, 2, True))
                stats[m][cat]["ssim"].append(calc_ssim_y(o, cl, 2))
                stats[m][cat]["seam"].append(measure_cross_seam(o, cl, 256))

            if fn in ["0000_day_fog.png", "0012_day_fog.png", "0040_night_mist.png", "0062_night_mist.png"]:
                stem = os.path.splitext(fn)[0]
                save_row_strip(
                    [
                        (f"1. Old v5-MS ({calc_psnr(outs['old_v5_ms'], cl, 2, True):.1f}dB, ~920KB)", _to_pil_rgb(outs["old_v5_ms"])),
                        (f"2. NoGlobal-Lite 2.8K ({calc_psnr(outs['noglobal_lite_12ch'], cl, 2, True):.1f}dB, 448KB)", _to_pil_rgb(outs["noglobal_lite_12ch"])),
                        (f"3. NoGlobal-24ch 7.7K ({calc_psnr(outs['noglobal_24ch'], cl, 2, True):.1f}dB, 448KB)", _to_pil_rgb(outs["noglobal_24ch"])),
                        (f"4. Option-A Shared g_ctx ({calc_psnr(outs['v2_shared_gctx'], cl, 2, True):.1f}dB, 448KB)", _to_pil_rgb(outs["v2_shared_gctx"])),
                        ("5. Clean GT", _to_pil_rgb(cl)),
                    ],
                    os.path.join(out_dir, f"final_4tile_{stem}.png"),
                )

    summary = {}
    for m in modes:
        summary[m] = {
            c: {
                "psnr": round(float(np.mean(stats[m][c]["psnr"])), 2),
                "ssim": round(float(np.mean(stats[m][c]["ssim"])), 4),
                "seam_mae_255": round(float(np.mean(stats[m][c]["seam"])), 3),
            }
            for c in cats
        }
        summary[m]["overall_seam_mae_255"] = round(float(np.mean([v for c in cats for v in stats[m][c]["seam"]])), 3)

    # 2. Real Game 4-Tile ROI (5-knob night preset) — verify ZERO floor blowup!
    game_cases = [
        ("sniper_fixed_5knob", "/home/jason/Project/SuperResolution/data/demo_clips/02_sniper_elite5_night_preview.png", 0.7, 0.88, 1.18, 1.05, 0.5),
        ("tarkov_fixed_5knob", "/home/jason/Project/SuperResolution/data/demo_clips/01_tarkov_night_raid_preview.png", 0.7, 0.88, 1.18, 1.05, 0.5),
    ]
    with torch.no_grad():
        for name, path, df, gm, st, ct, lc in game_cases:
            bgr = _load_bgr(path)
            H, W = bgr.shape[:2]
            cy, cx = H // 2, W // 2
            roi = bgr[max(0, cy - 256):max(0, cy - 256) + 512, max(0, cx - 256):max(0, cx - 256) + 512]
            t_roi = torch.from_numpy(roi).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)

            def run_old_full(p):
                y, _, _ = m_old_defog(p, strength=df)
                y, _, _ = m_old_post(y, gamma=gm, sat=st, contrast=ct, local_strength=lc)
                return y.clamp(0.0, 1.0)

            o_old = run_tiled_hr(run_old_full, t_roi)
            o_lite = run_tiled_hr(lambda p: m_lite(p, df, gm, st, ct, lc), t_roi)
            o_24 = run_tiled_hr(lambda p: m_24(p, df, gm, st, ct, lc), t_roi)
            g_sh = compute_global_gctx(m_v2, t_roi)
            o_v2 = run_tiled_hr(lambda p: forward_v2_with_override_gctx(m_v2, p, g_sh, df, gm, st, ct, lc), t_roi)

            save_row_strip(
                [
                    ("1. Input 4-Tile ROI", _to_pil_rgb(t_roi)),
                    ("2. Old v5-MS+PostNet (~920KB)", _to_pil_rgb(o_old)),
                    ("3. NoGlobal-Lite 2.8K (448KB)", _to_pil_rgb(o_lite)),
                    ("4. NoGlobal-24ch 7.7K (448KB)", _to_pil_rgb(o_24)),
                    ("5. Option-A Shared g_ctx (448KB)", _to_pil_rgb(o_v2)),
                ],
                os.path.join(out_dir, f"final_4tile_{name}.png"),
            )
            print(f"Saved final_4tile_{name}.png", flush=True)

    # 3. CPU-1T Latency Benchmark (128x128 tile, all 5 knobs active)
    torch.set_num_threads(1)
    m_old_defog_c = m_old_defog.cpu().eval()
    m_old_post_c = m_old_post.cpu().eval()
    m_lite_c = m_lite.cpu().eval()
    m_24_c = m_24.cpu().eval()
    m_v2_c = m_v2.cpu().eval()
    x256 = torch.rand(1, 3, 256, 256)
    ysub = F.pixel_unshuffle(x256, 2)

    def bench(fn, warmup=20, iters=80):
        with torch.no_grad():
            for _ in range(warmup):
                fn()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            return (time.perf_counter() - t0) / iters * 1000.0

    lat = {
        "old_3branch_ms": round(bench(lambda: m_old_post_c(m_old_defog_c(x256, 0.7)[0], gamma=0.88, sat=1.18, contrast=1.05, local_strength=0.5)), 2),
        "noglobal_lite_12ch_ms": round(bench(lambda: m_lite_c.forward_subpixel(ysub, 0.7, 0.88, 1.18, 1.05, 0.5)), 2),
        "noglobal_24ch_ms": round(bench(lambda: m_24_c.forward_subpixel(ysub, 0.7, 0.88, 1.18, 1.05, 0.5)), 2),
        "option_a_shared_gctx_ms": round(bench(lambda: m_v2_c.forward_subpixel(ysub, 0.7, 0.88, 1.18, 1.05, 0.5)), 2),
    }
    summary["cpu_1t_latency_ms"] = lat
    summary["params"] = {
        "old_3branch": 3532,
        "noglobal_lite_12ch": sum(p.numel() for p in m_lite_c.parameters()),
        "noglobal_24ch": sum(p.numel() for p in m_24_c.parameters()),
        "option_a_shared_gctx": sum(p.numel() for p in m_v2_c.parameters()),
    }
    print("\n=== FINAL 4-TILE COMPARISON (Option B NoGlobal vs Old v5-MS vs Option A Shared g_ctx) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    with open(os.path.join(out_dir, "metrics_final_noglobal_vs_old.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
