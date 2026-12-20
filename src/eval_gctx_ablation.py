import os
import glob
import json
import cv2
import numpy as np
import torch
import torch.nn.functional as F

from metrics import calc_psnr, calc_ssim_y
from train_postnet_defog import _load_bgr, _to_pil_rgb, save_row_strip
from train_unicolor_ms_v2 import UniColorMSV2
from train_unicolor_ms_v2_noglobal import UniColorMSV2NoGlobal


@torch.no_grad()
def compute_global_gctx(model: UniColorMSV2, img_hr: torch.Tensor) -> torch.Tensor:
    """Compute single 1x24x1x1 g_ctx from a 128x128 thumbnail of the ROI/frame."""
    thumb = F.interpolate(img_hr, size=(128, 128), mode="area")
    min_c = thumb.min(dim=1, keepdim=True)[0]
    dark = -F.max_pool2d(-F.pad(min_c, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
    f_loc = model.act(model.local_in(torch.cat([thumb, dark], dim=1)))
    f_ds = F.avg_pool2d(f_loc, kernel_size=4, stride=4)
    c1 = model.act(model.ctx1(f_ds))
    g_ctx = model.act(model.ctx_glob(F.adaptive_avg_pool2d(c1, 1)))
    return g_ctx


@torch.no_grad()
def forward_v2_with_override_gctx(
    model: UniColorMSV2,
    img_256: torch.Tensor,
    g_ctx_override=None,
    defog: float = 1.0,
    gamma: float = 1.0,
    sat: float = 1.0,
    contrast: float = 1.0,
    local: float = 0.0,
) -> torch.Tensor:
    y_sub = F.pixel_unshuffle(img_256, 2)
    b, _, h, w = y_sub.shape
    m_128 = y_sub.view(b, 3, 4, h, w).mean(dim=2)
    min_c = m_128.min(dim=1, keepdim=True)[0]
    dark = -F.max_pool2d(-F.pad(min_c, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)

    f_loc = model.act(model.local_in(torch.cat([m_128, dark], dim=1)))
    f_ds = F.avg_pool2d(f_loc, kernel_size=4, stride=4)
    c1 = model.act(model.ctx1(f_ds))
    if g_ctx_override is not None:
        g_ctx = g_ctx_override
    else:
        g_ctx = model.act(model.ctx_glob(F.adaptive_avg_pool2d(c1, 1)))
    c2 = model.act(model.ctx2(c1 + g_ctx))
    c_out = model.act(model.ctx_proj(c2))
    f_ctx_up = F.interpolate(c_out, size=(h, w), mode="bilinear", align_corners=False)
    f = model.act(model.fuse(torch.cat([f_loc, f_ctx_up], dim=1)))

    if defog != 0.0:
        ab_d = model.head_defog(f)
        ab_d = F.avg_pool2d(F.pad(ab_d, (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)
        a1 = (1.0 + defog * ab_d[:, 0:1]).clamp(0.70, 3.00)
        b1 = (defog * ab_d[:, 1:4]).clamp(-0.85, 0.40)
    else:
        a1 = torch.ones((b, 1, h, w), device=y_sub.device, dtype=y_sub.dtype)
        b1 = torch.zeros((b, 3, h, w), device=y_sub.device, dtype=y_sub.dtype)

    if gamma != 1.0:
        m1 = (a1 * m_128 + b1).clamp(0.0, 1.0)
        alpha = (1.0 - gamma) * 1.5
        m_g = m1
        for _ in range(2):
            m_g = (m_g + alpha * m_g * (1.0 - m_g)).clamp(0.0, 1.0)
        g_gamma = (m_g / m1.clamp(min=1e-3)).clamp(0.50, 2.40)
        g_gamma = torch.where(m1 < 2e-3, torch.ones_like(g_gamma), g_gamma)
    else:
        g_gamma = 1.0

    if local != 0.0:
        d_loc = model.head_local(model.act(model.local_mid(f)))
        d_loc = F.avg_pool2d(F.pad(d_loc, (2, 2, 2, 2), mode="replicate"), kernel_size=5, stride=1)
        g_loc = (1.0 + local * d_loc).clamp(0.75, 2.20)
    else:
        g_loc = 1.0

    g_total = g_loc * g_gamma
    a_128 = (g_total * a1).expand(b, 3, h, w).clamp(0.50, 3.50)
    b_128 = (g_total * b1).clamp(-1.00, 0.60)
    y1 = (a_128.repeat_interleave(4, dim=1) * y_sub + b_128.repeat_interleave(4, dim=1)).clamp(0.0, 1.0)

    if sat != 1.0 or contrast != 1.0:
        y_bgr = y1.view(b, 3, 4, h, w)
        luma = 0.114 * y_bgr[:, 0:1] + 0.587 * y_bgr[:, 1:2] + 0.299 * y_bgr[:, 2:3]
        k1 = contrast * sat
        k2 = contrast * (1.0 - sat)
        k3 = 0.5 * (1.0 - contrast)
        y1 = (k1 * y_bgr + k2 * luma + k3).clamp(0.0, 1.0).view(b, 12, h, w)
    return F.pixel_shuffle(y1, 2)


@torch.no_grad()
def run_tiled_hr(
    fn_tile,
    img_hr: torch.Tensor,
    tile_hr: int = 256,
    overlap_hr: int = 16,
) -> torch.Tensor:
    """
    Simulate exact 128x128 LR (= 256x256 HR) tile inference with overlap=8 LR (=16px HR).
    Each tile input is padded/cropped to multiples of 8 (or exact tile_hr+2*overlap_hr) and stitched cleanly.
    """
    b, c, H, W = img_hr.shape
    out = torch.zeros_like(img_hr)
    for y0 in range(0, H, tile_hr):
        for x0 in range(0, W, tile_hr):
            y1 = min(y0 + tile_hr, H)
            x1 = min(x0 + tile_hr, W)

            py0 = max(y0 - overlap_hr, 0)
            px0 = max(x0 - overlap_hr, 0)
            py1 = min(y1 + overlap_hr, H)
            px1 = min(x1 + overlap_hr, W)

            patch = img_hr[:, :, py0:py1, px0:px1]
            # Pad to multiple of 8 (required by pixel_unshuffle(2) + avg_pool2d(4))
            ph, pw = patch.shape[2], patch.shape[3]
            pad_b = (8 - ph % 8) % 8
            pad_r = (8 - pw % 8) % 8
            if pad_b or pad_r:
                patch_in = F.pad(patch, (0, pad_r, 0, pad_b), mode="replicate")
            else:
                patch_in = patch

            res = fn_tile(patch_in)[:, :, :ph, :pw]
            oy0 = y0 - py0
            ox0 = x0 - px0
            out[:, :, y0:y1, x0:x1] = res[:, :, oy0:oy0 + (y1 - y0), ox0:ox0 + (x1 - x0)]
    return out


def measure_cross_seam(img_hr: torch.Tensor, ref_hr: torch.Tensor, tile_hr: int = 256) -> float:
    """Measure excess jump across tile boundaries compared to GT (lower = more seamless, in /255)."""
    _, _, H, W = img_hr.shape
    diffs = []
    for y in range(tile_hr, H, tile_hr):
        j_pred = (img_hr[:, :, y, :] - img_hr[:, :, y - 1, :]).abs()
        j_ref = (ref_hr[:, :, y, :] - ref_hr[:, :, y - 1, :]).abs()
        diffs.append((j_pred - j_ref).abs().mean().item() * 255.0)
    for x in range(tile_hr, W, tile_hr):
        j_pred = (img_hr[:, :, :, x] - img_hr[:, :, :, x - 1]).abs()
        j_ref = (ref_hr[:, :, :, x] - ref_hr[:, :, :, x - 1]).abs()
        diffs.append((j_pred - j_ref).abs().mean().item() * 255.0)
    return float(np.mean(diffs)) if diffs else 0.0


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = "/home/jason/Project/SuperResolution/data/Defog_Synth"
    out_dir = "/home/jason/Project/SuperResolution/comparisons/gctx_ablation"
    os.makedirs(out_dir, exist_ok=True)

    m_v2 = UniColorMSV2(ch_loc=8, ch_ctx=24).to(device).eval()
    m_v2.load_state_dict(
        torch.load("/home/jason/Project/SuperResolution/runs/unicolor_ms_v2/best_unicolor_ms_v2.pt", map_location=device, weights_only=True)
    )
    m_ng = UniColorMSV2NoGlobal(ch_loc=8, ch_ctx=24).to(device).eval()
    m_ng.load_state_dict(
        torch.load("/home/jason/Project/SuperResolution/runs/unicolor_ms_v2_noglobal/best_unicolor_ms_v2_noglobal.pt", map_location=device, weights_only=True)
    )

    cats = ["day_fog", "night_mist", "battle_smoke", "clear"]
    val_paths = sorted(glob.glob(os.path.join(root, "val", "hazy", "*.png")))

    modes = ["v2_shared_4tile", "v2_pertile_4tile", "v2_zero_gctx_4tile", "noglobal_4tile"]
    stats = {m: {c: {"psnr": [], "ssim": [], "seam": []} for c in cats} for m in modes}

    for hp in val_paths:
        fn = os.path.basename(hp)
        cat = next(c for c in cats if c in fn)
        cp = os.path.join(root, "val", "clean", fn)
        hz = torch.from_numpy(_load_bgr(hp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        cl = torch.from_numpy(_load_bgr(cp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)

        g_shared = compute_global_gctx(m_v2, hz)
        g_zero = torch.zeros_like(g_shared)

        outs = {
            "v2_shared_4tile": run_tiled_hr(lambda p: forward_v2_with_override_gctx(m_v2, p, g_shared, defog=1.0), hz),
            "v2_pertile_4tile": run_tiled_hr(lambda p: forward_v2_with_override_gctx(m_v2, p, None, defog=1.0), hz),
            "v2_zero_gctx_4tile": run_tiled_hr(lambda p: forward_v2_with_override_gctx(m_v2, p, g_zero, defog=1.0), hz),
            "noglobal_4tile": run_tiled_hr(lambda p: m_ng(p, defog=1.0), hz),
        }

        for m, o in outs.items():
            stats[m][cat]["psnr"].append(calc_psnr(o, cl, 2, True))
            stats[m][cat]["ssim"].append(calc_ssim_y(o, cl, 2))
            stats[m][cat]["seam"].append(measure_cross_seam(o, cl, tile_hr=256))

        # Save representative 2x2 (4-tile) visual strips
        if fn in ["0005_day_fog.png", "0012_day_fog.png", "0040_night_mist.png", "0062_night_mist.png", "0080_battle_smoke.png", "0085_clear.png"]:
            stem = os.path.splitext(fn)[0]
            save_row_strip(
                [
                    (f"1. Input 4-Tile ({calc_psnr(hz, cl, 2, True):.1f}dB)", _to_pil_rgb(hz)),
                    (f"2. v2 Shared g_ctx ({calc_psnr(outs['v2_shared_4tile'], cl, 2, True):.1f}dB)", _to_pil_rgb(outs["v2_shared_4tile"])),
                    (f"3. v2 Per-Tile NO-Share ({calc_psnr(outs['v2_pertile_4tile'], cl, 2, True):.1f}dB)", _to_pil_rgb(outs["v2_pertile_4tile"])),
                    (f"4. No-Global Retrained ({calc_psnr(outs['noglobal_4tile'], cl, 2, True):.1f}dB)", _to_pil_rgb(outs["noglobal_4tile"])),
                    ("5. Clean GT", _to_pil_rgb(cl)),
                ],
                os.path.join(out_dir, f"4tile_ablation_{stem}.png"),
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
        all_seam = [v for c in cats for v in stats[m][c]["seam"]]
        summary[m]["overall_seam_mae_255"] = round(float(np.mean(all_seam)), 3)

    print("\n=== 4-Tile (2x2 ROI, overlap=8 LR) g_ctx Ablation on 100 Defog_Synth/val ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    with open(os.path.join(out_dir, "metrics_4tile_gctx_ablation.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Real Game 4-tile (512x512) ROI: Sniper Elite 5 & Tarkov Night Raid
    game_cases = [
        ("sniper_4tile_roi", "/home/jason/Project/SuperResolution/data/demo_clips/02_sniper_elite5_night_preview.png", 0.7, 0.88, 1.18, 1.05, 0.5),
        ("tarkov_4tile_roi", "/home/jason/Project/SuperResolution/data/demo_clips/01_tarkov_night_raid_preview.png", 0.7, 0.88, 1.18, 1.05, 0.5),
    ]
    for name, path, df, gm, st, ct, lc in game_cases:
        if not os.path.exists(path):
            continue
        bgr = _load_bgr(path)
        H, W = bgr.shape[:2]
        # Center 512x512 ROI (= exact 2x2 = 4 tiles of 256x256 HR!)
        cy, cx = H // 2, W // 2
        roi = bgr[max(0, cy - 256):max(0, cy - 256) + 512, max(0, cx - 256):max(0, cx - 256) + 512]
        if roi.shape[0] < 512 or roi.shape[1] < 512:
            roi = cv2.resize(bgr, (512, 512), interpolation=cv2.INTER_AREA)
        t_roi = torch.from_numpy(roi).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        g_shared = compute_global_gctx(m_v2, t_roi)
        o_shared = run_tiled_hr(lambda p: forward_v2_with_override_gctx(m_v2, p, g_shared, df, gm, st, ct, lc), t_roi)
        o_pertile = run_tiled_hr(lambda p: forward_v2_with_override_gctx(m_v2, p, None, df, gm, st, ct, lc), t_roi)
        o_ng = run_tiled_hr(lambda p: m_ng(p, df, gm, st, ct, lc), t_roi)
        save_row_strip(
            [
                ("1. Input 4-Tile ROI (512x512)", _to_pil_rgb(t_roi)),
                ("2. v2 Shared g_ctx (4-Tile)", _to_pil_rgb(o_shared)),
                ("3. v2 Per-Tile NO-Share (4-Tile)", _to_pil_rgb(o_pertile)),
                ("4. No-Global Retrained (4-Tile)", _to_pil_rgb(o_ng)),
            ],
            os.path.join(out_dir, f"{name}.png"),
        )
        print(f"Saved {name}.png", flush=True)

    # Large Multi-Tile DIV2K (e.g. 0801, 0808) with defog=0.8 so any tile-seam is unmistakable
    for img_id in ["0801", "0808"]:
        p_hr = f"/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_valid_HR/{img_id}.png"
        if not os.path.exists(p_hr):
            continue
        bgr = _load_bgr(p_hr)
        # Resize to 1024x768 (4x3 = 12 tiles of 256x256 HR) for crisp readable comparison
        bgr = cv2.resize(bgr, (1024, 768), interpolation=cv2.INTER_AREA)
        t_img = torch.from_numpy(bgr).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        g_shared = compute_global_gctx(m_v2, t_img)
        o_shared = run_tiled_hr(lambda p: forward_v2_with_override_gctx(m_v2, p, g_shared, defog=1.0), t_img)
        o_pertile = run_tiled_hr(lambda p: forward_v2_with_override_gctx(m_v2, p, None, defog=1.0), t_img)
        o_ng = run_tiled_hr(lambda p: m_ng(p, defog=1.0), t_img)
        s_sh = measure_cross_seam(o_shared, t_img, 256)
        s_pt = measure_cross_seam(o_pertile, t_img, 256)
        s_ng = measure_cross_seam(o_ng, t_img, 256)
        save_row_strip(
            [
                (f"1. DIV2K {img_id} Clear Input (12 Tiles)", _to_pil_rgb(t_img)),
                (f"2. v2 Shared g_ctx (PSNR={calc_psnr(o_shared, t_img, 2, True):.1f}dB, seam={s_sh:.2f})", _to_pil_rgb(o_shared)),
                (f"3. v2 Per-Tile NO-Share (PSNR={calc_psnr(o_pertile, t_img, 2, True):.1f}dB, seam={s_pt:.2f})", _to_pil_rgb(o_pertile)),
                (f"4. No-Global Retrained (PSNR={calc_psnr(o_ng, t_img, 2, True):.1f}dB, seam={s_ng:.2f})", _to_pil_rgb(o_ng)),
            ],
            os.path.join(out_dir, f"multitile_div2k_{img_id}_defog1.png"),
        )
        print(f"Saved multitile_div2k_{img_id}_defog1.png | shared={calc_psnr(o_shared, t_img, 2, True):.2f}dB | pertile={calc_psnr(o_pertile, t_img, 2, True):.2f}dB | noglobal={calc_psnr(o_ng, t_img, 2, True):.2f}dB", flush=True)


if __name__ == "__main__":
    main()
