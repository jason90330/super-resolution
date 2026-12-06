import os
import time
import glob
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from hat_arch import HAT
from rrdbnet import RRDBNet
from models import build_model
from compare_teachers import load_realesr_general_v3, to_pil_rgb, save_strip
from gen_realesrgan_targets import infer_tiled_rgb
from metrics import calc_psnr, calc_ssim_y


def load_real_hat_gan(ckpt_path: str, device: torch.device) -> HAT:
    model = HAT(
        upscale=4,
        in_chans=3,
        img_size=64,
        window_size=16,
        compress_ratio=3,
        squeeze_factor=30,
        conv_scale=0.01,
        overlap_ratio=0.5,
        img_range=1.0,
        depths=[6, 6, 6, 6, 6, 6],
        embed_dim=180,
        num_heads=[6, 6, 6, 6, 6, 6],
        mlp_ratio=2,
        upsampler="pixelshuffle",
        resi_connection="1conv",
    )
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = ck.get("params_ema", ck.get("params", ck))
    model.load_state_dict(sd, strict=True)
    return model.to(device).eval()


@torch.no_grad()
def infer_hat_tiled(model: HAT, img_rgb: torch.Tensor, tile: int = 256, pad: int = 16, scale: int = 4) -> torch.Tensor:
    b, c, h, w = img_rgb.shape
    out = torch.zeros((b, c, h * scale, w * scale), dtype=torch.float32, device=img_rgb.device)
    for y0 in range(0, h, tile):
        for x0 in range(0, w, tile):
            y1 = min(y0 + tile, h)
            x1 = min(x0 + tile, w)
            iy0, ix0 = max(0, y0 - pad), max(0, x0 - pad)
            iy1, ix1 = min(h, y1 + pad), min(w, x1 + pad)

            patch = img_rgb[:, :, iy0:iy1, ix0:ix1]
            # Pad to multiple of window_size=16
            ph = (16 - patch.shape[2] % 16) % 16
            pw = (16 - patch.shape[3] % 16) % 16
            if ph or pw:
                patch = F.pad(patch, (0, pw, 0, ph), mode="reflect")

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sr = model(patch).float().clamp(0.0, 1.0)
            if ph or pw:
                sr = sr[:, :, : (iy1 - iy0) * scale, : (ix1 - ix0) * scale]

            cy0, cx0 = (y0 - iy0) * scale, (x0 - ix0) * scale
            cy1, cx1 = cy0 + (y1 - y0) * scale, cx0 + (x1 - x0) * scale
            out[:, :, y0 * scale : y1 * scale, x0 * scale : x1 * scale] = sr[:, :, cy0:cy1, cx0:cx1]
    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wdir = "/home/jason/Project/SuperResolution/data/weights"
    out_dir = "/home/jason/Project/SuperResolution/comparisons/teacher_real_hat_gan"
    os.makedirs(out_dir, exist_ok=True)

    m_hat = load_real_hat_gan(os.path.join(wdir, "Real_HAT_GAN_SRx4_sharper.pth"), device)
    m_v3 = load_realesr_general_v3(
        os.path.join(wdir, "realesr-general-x4v3.pth"),
        os.path.join(wdir, "realesr-general-wdn-x4v3.pth"),
        0.5,
        device,
    )
    m_x4p = RRDBNet(3, 3, scale=4, num_feat=64, num_block=23, num_grow_ch=32)
    ck = torch.load(os.path.join(wdir, "RealESRGAN_x4plus.pth"), map_location="cpu", weights_only=True)
    m_x4p.load_state_dict(ck.get("params_ema", ck.get("params", ck)), strict=True)
    m_x4p = m_x4p.to(device).eval()

    m_t32 = build_model("p2_teacher_c32_b8").get_deployed_model().to(device)
    m_t32.load_state_dict(torch.load("/home/jason/Project/SuperResolution/runs/p2_teacher_c32_b8/best_deployed.pt", map_location=device, weights_only=True))
    m_t32.eval()

    # 1. Urban100 img_014 (ornate architecture) & img_092 (ultra-fine metallic grille)
    for stem, cb in [("img_014", (380, 340, 260)), ("img_092", (180, 560, 220))]:
        lp = f"/home/jason/Project/SuperResolution/data/benchmarks/Urban100/Urban100_LR_x2/{stem}.png"
        hp = f"/home/jason/Project/SuperResolution/data/benchmarks/Urban100/Urban100_HR/{stem}.png"
        lr = torch.from_numpy(np.array(Image.open(lp).convert("RGB"))).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        hr = torch.from_numpy(np.array(Image.open(hp).convert("RGB"))).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        _, _, lh, lw = lr.shape
        hr = hr[:, :, : lh * 2, : lw * 2]

        t0 = time.time()
        hat_4x = infer_hat_tiled(m_hat, lr, tile=256, pad=16, scale=4)
        dt_hat = time.time() - t0
        y_hat = F.interpolate(hat_4x, size=(lh * 2, lw * 2), mode="area").clamp(0.0, 1.0)

        y_x4p = F.interpolate(infer_tiled_rgb(m_x4p, lr, tile=384, pad=16, scale=4), size=(lh * 2, lw * 2), mode="area").clamp(0.0, 1.0)
        y_v3 = F.interpolate(infer_tiled_rgb(m_v3, lr, tile=384, pad=16, scale=4), size=(lh * 2, lw * 2), mode="area").clamp(0.0, 1.0)
        with torch.no_grad():
            y_t32 = m_t32(lr[:, [2, 1, 0]]).clamp(0.0, 1.0)[:, [2, 1, 0]]

        if stem == "img_014":
            to_pil_rgb(hat_4x).save(os.path.join(out_dir, "Urban100_014_Real_HAT_GAN_RAW_4x_2048.png"))
            to_pil_rgb(y_hat).save(os.path.join(out_dir, "Urban100_014_Real_HAT_GAN_Area2x_1024.png"))

        print(f"\n=== Urban100_{stem} (Real-HAT-GAN time: {dt_hat:.2f}s) ===", flush=True)
        hr_b = hr[:, [2, 1, 0]]
        panels = [("Clean HR", to_pil_rgb(hr))]
        for name, y in [
            ("p2_teacher_c32", y_t32),
            ("x4plus Area-SSAA", y_x4p),
            ("general-v3 d0.5", y_v3),
            ("Real-HAT-GAN Area", y_hat),
        ]:
            y_b = y[:, [2, 1, 0]]
            p = calc_psnr(y_b, hr_b, shave=2, y_only=True)
            s = calc_ssim_y(y_b, hr_b, shave=2)
            print(f"  {name:20s} | Y-PSNR={p:.2f} dB | Y-SSIM={s:.4f}", flush=True)
            panels.append((f"{name} ({p:.1f}dB)", to_pil_rgb(y)))

        save_strip(panels, cb, os.path.join(out_dir, f"Urban100_{stem}_hat_compare.png"), panel_size=300)

    # 2. User Sniper Elite test screenshots (test1 & test2)
    for idx, p in enumerate(sorted(glob.glob("/home/jason/Project/SuperResolution/data/test/*.png")), 1):
        lr = torch.from_numpy(np.array(Image.open(p).convert("RGB"))).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        _, _, h, w = lr.shape
        bic = F.interpolate(lr, size=(h * 2, w * 2), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        y_v3 = F.interpolate(infer_tiled_rgb(m_v3, lr, tile=384, pad=16, scale=4), size=(h * 2, w * 2), mode="area").clamp(0.0, 1.0)
        t0 = time.time()
        y_hat = F.interpolate(infer_hat_tiled(m_hat, lr, tile=256, pad=16, scale=4), size=(h * 2, w * 2), mode="area").clamp(0.0, 1.0)
        dt = time.time() - t0
        cy, cx = (int(h * 0.90), int(w * 0.72)) if idx == 1 else (int(h * 0.85), int(w * 0.35))
        panels = [
            ("Bicubic 2x", to_pil_rgb(bic)),
            ("general-v3 d=0.5 Area", to_pil_rgb(y_v3)),
            (f"Real-HAT-GAN Area ({dt:.1f}s)", to_pil_rgb(y_hat)),
        ]
        save_strip(panels, (cy, cx, 320), os.path.join(out_dir, f"user_test{idx}_hat_compare.png"), panel_size=340)
        print(f"[USER TEST {idx}] Saved {out_dir}/user_test{idx}_hat_compare.png ({dt:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
