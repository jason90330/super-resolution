import os
import time
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from metrics import calc_psnr, calc_ssim_y
from post_net import PostNet
from train_postnet_defog import _load_bgr, _to_pil_rgb, save_row_strip
from train_postnet_defog_ms import MultiScaleAffineDefogHead
from train_unicolor_ms_v2 import UniColorMSV2
from train_unicolor_ms_v2_noglobal import UniColorMSV2NoGlobal
from eval_gctx_ablation import compute_global_gctx, forward_v2_with_override_gctx, run_tiled_hr, measure_cross_seam


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = "/home/jason/Project/SuperResolution/data/Defog_Synth"
    out_dir = "/home/jason/Project/SuperResolution/comparisons/old_vs_noglobal"
    os.makedirs(out_dir, exist_ok=True)

    # Load Old-v5-MS + PostNet v4 (Old 3-branch pipeline, ~920 KB BFS Peak)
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

    # Load UniColor-MS v2-NoGlobal (448 KB BFS Peak, NO g_ctx, 7,709 params)
    m_ng = UniColorMSV2NoGlobal(ch_loc=8, ch_ctx=24).to(device).eval()
    m_ng.load_state_dict(
        torch.load("/home/jason/Project/SuperResolution/runs/unicolor_ms_v2_noglobal/best_unicolor_ms_v2_noglobal.pt", map_location=device, weights_only=True)
    )

    # Load UniColor-MS v2 (448 KB BFS Peak, Shared g_ctx, 8,309 params) as reference
    m_v2 = UniColorMSV2(ch_loc=8, ch_ctx=24).to(device).eval()
    m_v2.load_state_dict(
        torch.load("/home/jason/Project/SuperResolution/runs/unicolor_ms_v2/best_unicolor_ms_v2.pt", map_location=device, weights_only=True)
    )

    # 1. Defog_Synth/val 4-Tile (2x2 ROI) comparison strips
    val_fns = [
        "0000_day_fog.png",
        "0005_day_fog.png",
        "0012_day_fog.png",
        "0040_night_mist.png",
        "0062_night_mist.png",
        "0080_battle_smoke.png",
        "0085_clear.png",
    ]
    print("=== 4-Tile (2x2 ROI, overlap=8 LR) Old-v5-MS vs UniColor-MS v2-NoGlobal ===", flush=True)
    with torch.no_grad():
        for fn in val_fns:
            hp = os.path.join(root, "val", "hazy", fn)
            cp = os.path.join(root, "val", "clean", fn)
            hz = torch.from_numpy(_load_bgr(hp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            cl = torch.from_numpy(_load_bgr(cp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)

            o_old = run_tiled_hr(lambda p: m_old_defog(p, strength=1.0)[0], hz)
            o_ng = run_tiled_hr(lambda p: m_ng(p, defog=1.0), hz)
            g_sh = compute_global_gctx(m_v2, hz)
            o_v2 = run_tiled_hr(lambda p: forward_v2_with_override_gctx(m_v2, p, g_sh, defog=1.0), hz)

            p_in = calc_psnr(hz, cl, 2, True)
            p_old = calc_psnr(o_old, cl, 2, True)
            p_ng = calc_psnr(o_ng, cl, 2, True)
            p_v2 = calc_psnr(o_v2, cl, 2, True)
            print(f"  {fn:22s} | Input={p_in:5.2f} | Old-v5-MS={p_old:5.2f} | v2-NoGlobal={p_ng:5.2f} | v2-Shared={p_v2:5.2f}", flush=True)

            stem = os.path.splitext(fn)[0]
            save_row_strip(
                [
                    (f"1. Input ({p_in:.1f}dB)", _to_pil_rgb(hz)),
                    (f"2. Old v5-MS ({p_old:.1f}dB, ~920KB)", _to_pil_rgb(o_old)),
                    (f"3. v2-NoGlobal ({p_ng:.1f}dB, 448KB)", _to_pil_rgb(o_ng)),
                    (f"4. v2-Shared g_ctx ({p_v2:.1f}dB, 448KB)", _to_pil_rgb(o_v2)),
                    ("5. Clean GT", _to_pil_rgb(cl)),
                ],
                os.path.join(out_dir, f"cmp_4tile_{stem}.png"),
            )

    # 2. Real Game 4-Tile (512x512) ROI: Old 3-branch (Old-v5-MS + GlobalTone + PostNet v4) vs v2-NoGlobal vs v2-Shared
    game_cases = [
        ("sniper_night_full", "/home/jason/Project/SuperResolution/data/demo_clips/02_sniper_elite5_night_preview.png", 0.7, 0.88, 1.18, 1.05, 0.5),
        ("sniper_defog_only", "/home/jason/Project/SuperResolution/data/demo_clips/02_sniper_elite5_night_preview.png", 0.8, 1.00, 1.00, 1.00, 0.0),
        ("tarkov_night_full", "/home/jason/Project/SuperResolution/data/demo_clips/01_tarkov_night_raid_preview.png", 0.7, 0.88, 1.18, 1.05, 0.5),
        ("tarkov_defog_only", "/home/jason/Project/SuperResolution/data/demo_clips/01_tarkov_night_raid_preview.png", 0.8, 1.00, 1.00, 1.00, 0.0),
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
                if gm != 1.0 or st != 1.0 or ct != 1.0 or lc != 0.0:
                    y, _, _ = m_old_post(y, gamma=gm, sat=st, contrast=ct, local_strength=lc)
                return y.clamp(0.0, 1.0)

            o_old = run_tiled_hr(run_old_full, t_roi)
            o_ng = run_tiled_hr(lambda p: m_ng(p, df, gm, st, ct, lc), t_roi)
            g_sh = compute_global_gctx(m_v2, t_roi)
            o_v2 = run_tiled_hr(lambda p: forward_v2_with_override_gctx(m_v2, p, g_sh, df, gm, st, ct, lc), t_roi)

            save_row_strip(
                [
                    ("1. Input 4-Tile ROI", _to_pil_rgb(t_roi)),
                    ("2. Old v5-MS+PostNet (~920KB)", _to_pil_rgb(o_old)),
                    ("3. v2-NoGlobal (448KB, No g_ctx)", _to_pil_rgb(o_ng)),
                    ("4. v2-Shared g_ctx (448KB)", _to_pil_rgb(o_v2)),
                ],
                os.path.join(out_dir, f"cmp_4tile_{name}.png"),
            )
            print(f"Saved cmp_4tile_{name}.png", flush=True)

    # 3. Quick CPU-1T latency check for 128x128 tile (Old 3-branch vs v2-NoGlobal vs v2)
    torch.set_num_threads(1)
    m_old_defog_c = m_old_defog.cpu().eval()
    m_old_post_c = m_old_post.cpu().eval()
    m_ng_c = m_ng.cpu().eval()
    m_v2_c = m_v2.cpu().eval()
    x256 = torch.rand(1, 3, 256, 256)
    ysub = F.pixel_unshuffle(x256, 2)

    def bench(fn, warmup=15, iters=60):
        with torch.no_grad():
            for _ in range(warmup):
                fn()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            return (time.perf_counter() - t0) / iters * 1000.0

    t_old = bench(lambda: m_old_post_c(m_old_defog_c(x256, 0.7)[0], gamma=0.88, sat=1.18, contrast=1.05, local_strength=0.5))
    t_ng = bench(lambda: m_ng_c.forward_subpixel(ysub, 0.7, 0.88, 1.18, 1.05, 0.5))
    t_v2 = bench(lambda: m_v2_c.forward_subpixel(ysub, 0.7, 0.88, 1.18, 1.05, 0.5))
    print(f"\n[CPU-1T Post-Processing Latency (128x128 Tile)] Old 3-branch={t_old:.2f} ms | v2-NoGlobal={t_ng:.2f} ms ({(t_ng/t_old-1)*100:+.1f}%) | v2-Shared={t_v2:.2f} ms ({(t_v2/t_old-1)*100:+.1f}%)", flush=True)


if __name__ == "__main__":
    main()
