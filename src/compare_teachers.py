import os
import time
import glob
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn as nn
import torch.nn.functional as F

from rrdbnet import load_realesrgan_x2plus
from gen_realesrgan_targets import infer_tiled_rgb


class SRVGGNetCompact(nn.Module):
    """
    Exact official architecture for realesr-general-x4v3.pth / realesr-general-wdn-x4v3.pth.
    32-conv compact VGG-style SR network (6x faster than RRDBNet, supports DNI denoise blending!).
    """

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4, act_type="prelu"):
        super().__init__()
        self.upscale = upscale
        self.body = nn.ModuleList()
        self.body.append(nn.Conv2d(num_in_ch, num_feat, 3, 1, 1))
        self.body.append(nn.PReLU(num_parameters=num_feat))
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(nn.PReLU(num_parameters=num_feat))
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for m in self.body:
            out = m(out)
        out = self.upsampler(out)
        base = F.interpolate(x, scale_factor=self.upscale, mode="nearest")
        return out + base


def load_realesr_general_v3(ckpt_base: str, ckpt_wdn: str | None, denoise_strength: float, device: torch.device):
    net = SRVGGNetCompact(num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=32, upscale=4)
    sd_base = torch.load(ckpt_base, map_location="cpu", weights_only=True)
    sd_base = sd_base.get("params", sd_base)
    if ckpt_wdn is not None and denoise_strength < 1.0:
        sd_wdn = torch.load(ckpt_wdn, map_location="cpu", weights_only=True)
        sd_wdn = sd_wdn.get("params", sd_wdn)
        # Official Real-ESRGAN DNI weight interpolation:
        # denoise_strength=1.0 -> full base (stronger), 0.0 -> full wdn (weaker denoise, more detail)
        sd = {k: denoise_strength * sd_base[k] + (1.0 - denoise_strength) * sd_wdn[k] for k in sd_base}
    else:
        sd = sd_base
    net.load_state_dict(sd, strict=True)
    return net.to(device).eval()


@torch.no_grad()
def infer_x4_to_x2_ssaa(model, img_rgb: torch.Tensor, tile: int = 384, pad: int = 16) -> torch.Tensor:
    """
    Runs 4x Teacher and antialiased-downsamples 2x -> exact 2x SSAA (Super-Sampling Anti-Aliasing)!
    """
    sr4 = infer_tiled_rgb(model, img_rgb, tile=tile, pad=pad, scale=4)
    _, _, h4, w4 = sr4.shape
    sr2 = F.interpolate(sr4, size=(h4 // 2, w4 // 2), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
    return sr2


def to_pil_rgb(t: torch.Tensor) -> Image.Image:
    arr = (t.squeeze(0).clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(arr)


def save_strip(panels: list, crop_box, save_path: str, panel_size: int = 320):
    header_h = 36
    pad = 8
    n = len(panels)
    gt_w, gt_h = panels[0][1].size
    cy, cx, cs = crop_box
    thumb_h = min(max(int(panel_size * gt_h / gt_w), 140), 220)
    canvas = Image.new("RGB", (n * panel_size + (n + 1) * pad, header_h + panel_size + pad + thumb_h + pad * 2), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
    except Exception:
        font = ImageFont.load_default()
    for i, (label, img) in enumerate(panels):
        x0 = pad + i * (panel_size + pad)
        draw.text((x0 + 4, 9), label, fill=(245, 245, 245), font=font)
        crop = img.crop((cx, cy, cx + cs, cy + cs)).resize((panel_size, panel_size), Image.NEAREST)
        canvas.paste(crop, (x0, header_h))
        thumb = img.resize((panel_size, thumb_h), Image.BICUBIC)
        tdraw = ImageDraw.Draw(thumb)
        tdraw.rectangle(
            [int(cx * panel_size / gt_w), int(cy * thumb_h / gt_h), int((cx + cs) * panel_size / gt_w), int((cy + cs) * thumb_h / gt_h)],
            outline=(255, 60, 60),
            width=2,
        )
        canvas.paste(thumb, (x0, header_h + panel_size + pad))
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    canvas.save(save_path)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wdir = "/home/jason/Project/SuperResolution/data/weights"
    out_dir = "/home/jason/Project/SuperResolution/comparisons/teacher_showdown"
    os.makedirs(out_dir, exist_ok=True)

    m_x2plus = load_realesrgan_x2plus(os.path.join(wdir, "RealESRGAN_x2plus.pth"), device)
    m_v3_strong = load_realesr_general_v3(
        os.path.join(wdir, "realesr-general-x4v3.pth"),
        os.path.join(wdir, "realesr-general-wdn-x4v3.pth"),
        denoise_strength=1.0,
        device=device,
    )
    m_v3_bal = load_realesr_general_v3(
        os.path.join(wdir, "realesr-general-x4v3.pth"),
        os.path.join(wdir, "realesr-general-wdn-x4v3.pth"),
        denoise_strength=0.5,
        device=device,
    )

    # 1. Speed & quality showdown on 2 DIV2K valid images (including Clean HR comparison!)
    for stem in ["0806", "0828"]:
        lp = f"/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_valid_LR_bicubic/X2/{stem}x2.png"
        hp = f"/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_valid_HR/{stem}.png"
        lr = torch.from_numpy(np.array(Image.open(lp).convert("RGB"))).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        hr = torch.from_numpy(np.array(Image.open(hp).convert("RGB"))).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        _, _, lh, lw = lr.shape
        hr = hr[:, :, : lh * 2, : lw * 2]

        t0 = time.time()
        y_x2p = infer_tiled_rgb(m_x2plus, lr, tile=384, pad=16, scale=2)
        dt_x2p = time.time() - t0

        t0 = time.time()
        y_v3_10 = infer_x4_to_x2_ssaa(m_v3_strong, lr, tile=384, pad=16)
        dt_v3 = time.time() - t0

        y_v3_05 = infer_x4_to_x2_ssaa(m_v3_bal, lr, tile=384, pad=16)
        y_hyb = (0.5 * hr + 0.5 * y_v3_05).clamp(0.0, 1.0)

        print(f"[DIV2K {stem}] RealESRGAN_x2plus: {dt_x2p:.2f}s | realesr-general-x4v3 (SSAA->2x): {dt_v3:.2f}s ({dt_x2p/dt_v3:.1f}x faster!)", flush=True)

        panels = [
            ("Clean HR (Original)", to_pil_rgb(hr)),
            (f"RealESRGAN_x2plus ({dt_x2p:.1f}s)", to_pil_rgb(y_x2p)),
            (f"general-v3 SSAA d=1.0 ({dt_v3:.1f}s)", to_pil_rgb(y_v3_10)),
            ("general-v3 SSAA d=0.5", to_pil_rgb(y_v3_05)),
            ("Hybrid 0.5*HR + 0.5*v3", to_pil_rgb(y_hyb)),
        ]
        cy, cx = lh - 120, lw - 120
        save_strip(panels, (max(0, cy), max(0, cx), 240), os.path.join(out_dir, f"div2k_{stem}_teachers.png"))

    # 2. Showdown on user's 2 Sniper Elite screenshots (data/test/)
    for idx, p in enumerate(sorted(glob.glob("/home/jason/Project/SuperResolution/data/test/*.png")), 1):
        lr = torch.from_numpy(np.array(Image.open(p).convert("RGB"))).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        _, _, h, w = lr.shape
        bic = F.interpolate(lr, size=(h * 2, w * 2), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        y_x2p = infer_tiled_rgb(m_x2plus, lr, tile=384, pad=16, scale=2)
        y_v3_10 = infer_x4_to_x2_ssaa(m_v3_strong, lr, tile=384, pad=16)
        y_v3_05 = infer_x4_to_x2_ssaa(m_v3_bal, lr, tile=384, pad=16)

        panels = [
            ("Bicubic 2x (Input)", to_pil_rgb(bic)),
            ("RealESRGAN_x2plus (RRDB)", to_pil_rgb(y_x2p)),
            ("general-v3 SSAA (d=1.0)", to_pil_rgb(y_v3_10)),
            ("general-v3 SSAA (d=0.5)", to_pil_rgb(y_v3_05)),
        ]
        # Crop diagonal wires/sandbags (test1) or shutters/iron bars (test2)
        cy, cx = (int(h * 0.90), int(w * 0.72)) if idx == 1 else (int(h * 0.85), int(w * 0.35))
        save_strip(panels, (cy, cx, 320), os.path.join(out_dir, f"user_test{idx}_teachers.png"))
        print(f"[USER TEST {idx}] Saved {out_dir}/user_test{idx}_teachers.png", flush=True)


if __name__ == "__main__":
    main()
