import os
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F

from models import build_model
from post_net import PostNet


def load_bgr_tensor(path: str, device: torch.device) -> torch.Tensor:
    img = np.array(Image.open(path).convert("RGB"), dtype=np.uint8)[:, :, ::-1].copy()
    return torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)


def tensor_bgr_to_pil(t: torch.Tensor) -> Image.Image:
    arr = (t.squeeze(0).clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(arr[:, :, ::-1])


def gain_to_heatmap_pil(gain: torch.Tensor, g_min: float = 0.75, g_max: float = 1.70) -> Image.Image:
    g = gain.squeeze().cpu().numpy()
    h, w = g.shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    up = np.clip((g - 1.0) / max(g_max - 1.0, 1e-4), 0.0, 1.0)
    dn = np.clip((1.0 - g) / max(1.0 - g_min, 1e-4), 0.0, 1.0)
    rgb[:, :, 0] = np.clip(0.15 + 0.85 * up, 0.0, 1.0)
    rgb[:, :, 1] = np.clip(0.15 + 0.70 * up + 0.45 * dn, 0.0, 1.0)
    rgb[:, :, 2] = np.clip(0.15 + 0.10 * up + 0.85 * dn, 0.0, 1.0)
    return Image.fromarray((rgb * 255.0 + 0.5).astype(np.uint8))


def make_high_contrast_dark_scene(hr_bgr: torch.Tensor, mode: str = "backlit_dark"):
    """
    Creates challenging dark & strong shadow/highlight contrast scenes:
      - 'very_dark': dark cave/night scene (meanY ~ 0.08)
      - 'backlit_dark': strong S-curve + vignette (deep shadows ~0.04 + bright highlights ~0.95)
    """
    _, _, h, w = hr_bgr.shape
    h2, w2 = (h // 2) * 2, (w // 2) * 2
    img = hr_bgr[:, :, :h2, :w2].clamp(0.0, 1.0)

    if mode == "very_dark":
        dark = (img.pow(2.4) * 0.40).clamp(0.0, 1.0)
    elif mode == "backlit_dark":
        # Strong shadow crush + bright center highlight (simulating dark tunnel looking out to bright sky)
        yy = torch.linspace(-1, 1, h2, device=img.device).view(1, 1, h2, 1)
        xx = torch.linspace(-1, 1, w2, device=img.device).view(1, 1, 1, w2)
        r2 = (xx * xx + yy * yy).clamp(0.0, 2.0)
        illum_mask = (0.14 + 1.05 * torch.exp(-2.8 * r2)).clamp(0.0, 1.25)
        dark = (img.pow(1.9) * illum_mask).clamp(0.0, 1.0)
    else:
        dark = img

    lr = F.interpolate(dark, size=(h2 // 2, w2 // 2), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
    lr_u8 = torch.round(lr * 255.0) / 255.0
    return lr_u8, dark


def save_sweep_strip(panels: list, save_path: str):
    w, h = 320, 220
    header_h = 34
    pad = 8
    canvas = Image.new("RGB", (len(panels) * w + (len(panels) + 1) * pad, h + header_h + pad * 2), (20, 20, 24))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
    for i, (label, img) in enumerate(panels):
        x0 = pad + i * (w + pad)
        draw.text((x0 + 4, 8), label, fill=(245, 245, 245), font=font)
        canvas.paste(img.resize((w, h), Image.BICUBIC), (x0, header_h))
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    canvas.save(save_path)


@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs_dir = "/home/jason/Project/SuperResolution/runs"
    out_dir = "/home/jason/Project/SuperResolution/comparisons/postnet_sweep"
    os.makedirs(out_dir, exist_ok=True)

    backbone = build_model("exp7_wide_c12_b5").get_deployed_model().to(device)
    backbone.load_state_dict(torch.load(os.path.join(runs_dir, "exp7_wide_c12_b5", "best_deployed.pt"), map_location=device, weights_only=True))
    backbone.eval()

    postnet = PostNet(gain_min=0.75, gain_max=1.70, use_v3_smooth=True, fast_128_input=True).to(device)
    postnet.local_head.load_state_dict(
        torch.load(os.path.join(runs_dir, "postnet_bidirectional_fast128", "best_postnet_head.pt"), map_location=device, weights_only=True)
    )
    postnet.eval()

    cases = [
        ("/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_valid_HR/0810.png", "0810_very_dark", "very_dark"),
        ("/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_valid_HR/0806.png", "0806_backlit_dark", "backlit_dark"),
        ("/home/jason/Project/SuperResolution/data/benchmarks/Urban100/Urban100_HR/img_004.png", "Urban004_backlit_dark", "backlit_dark"),
    ]

    local_vals = [0.0, 0.5, 1.0, 1.5]
    for path, tag, mode in cases:
        hr = load_bgr_tensor(path, device)
        lr, _ = make_high_contrast_dark_scene(hr, mode=mode)
        sr = backbone(lr).clamp(0.0, 1.0)

        panels = []
        last_g128 = None
        for lv in local_vals:
            # Pure local enhance: gamma=1.0, sat=1.0, contrast=1.0!
            out, g128, _ = postnet(sr, gamma=1.0, sat=1.0, contrast=1.0, local_strength=lv, lr_128=lr)
            mean_y = (0.114 * out[:, 0] + 0.587 * out[:, 1] + 0.299 * out[:, 2]).mean().item()
            panels.append((f"local={lv:.1f} (meanY={mean_y:.3f})", tensor_bgr_to_pil(out)))
            last_g128 = g128
            print(f"[{tag}] local={lv:.1f} | meanY={mean_y:.3f} | gain=[{g128.min().item():.2f}, {g128.max().item():.2f}]")

        panels.append(("Gain Map (loc=1.5)", gain_to_heatmap_pil(last_g128, 0.75, 1.70)))
        save_path = os.path.join(out_dir, f"{tag}_local_sweep.png")
        save_sweep_strip(panels, save_path)
        print(f"  -> Saved {save_path}")


if __name__ == "__main__":
    main()
