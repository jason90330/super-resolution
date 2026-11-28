import os
import glob
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from models import build_model
from post_net import PostNet
from metrics import infer_tiled


def load_bgr_tensor(path: str, device: torch.device) -> torch.Tensor:
    img = np.array(Image.open(path).convert("RGB"), dtype=np.uint8)[:, :, ::-1].copy()
    return torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)


def tensor_bgr_to_pil(t: torch.Tensor) -> Image.Image:
    arr = (t.squeeze(0).clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(arr[:, :, ::-1])


def gain_to_heatmap_pil(gain: torch.Tensor, g_min: float = 0.75, g_max: float = 2.20) -> Image.Image:
    g = gain.squeeze().cpu().numpy()
    h, w = g.shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    up = np.clip((g - 1.0) / max(g_max - 1.0, 1e-4), 0.0, 1.0)
    dn = np.clip((1.0 - g) / max(1.0 - g_min, 1e-4), 0.0, 1.0)
    rgb[:, :, 0] = np.clip(0.12 + 0.88 * up, 0.0, 1.0)
    rgb[:, :, 1] = np.clip(0.12 + 0.72 * up + 0.45 * dn, 0.0, 1.0)
    rgb[:, :, 2] = np.clip(0.12 + 0.08 * up + 0.88 * dn, 0.0, 1.0)
    return Image.fromarray((rgb * 255.0 + 0.5).astype(np.uint8))


def save_grid_2x3(panels: list, save_path: str, tile_w: int = 640, tile_h: int = 360):
    header_h = 34
    pad = 10
    cols, rows = 3, 2
    canvas = Image.new("RGB", (cols * tile_w + (cols + 1) * pad, rows * (tile_h + header_h) + (rows + 1) * pad), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 15)
    except Exception:
        font = ImageFont.load_default()
    for idx, (label, img) in enumerate(panels[:6]):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = pad + r * (tile_h + header_h + pad)
        draw.text((x0 + 4, y0 + 7), label, fill=(245, 245, 245), font=font)
        canvas.paste(img.resize((tile_w, tile_h), Image.BICUBIC), (x0, y0 + header_h))
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    canvas.save(save_path)


@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs_dir = "/home/jason/Project/SuperResolution/runs"
    out_dir = "/home/jason/Project/SuperResolution/comparisons/user_test"
    os.makedirs(out_dir, exist_ok=True)

    backbone = build_model("exp7_wide_c12_b5").get_deployed_model().to(device)
    backbone.load_state_dict(torch.load(os.path.join(runs_dir, "exp7_wide_c12_b5", "best_deployed.pt"), map_location=device, weights_only=True))
    backbone.eval()

    pn_v3 = PostNet(gain_min=0.75, gain_max=1.70, use_v3_smooth=True, fast_128_input=True, use_relu=False).to(device)
    pn_v3.local_head.load_state_dict(
        torch.load(os.path.join(runs_dir, "postnet_bidirectional_fast128", "best_postnet_head.pt"), map_location=device, weights_only=True)
    )
    pn_v3.eval()

    pn_v4 = PostNet(gain_min=0.75, gain_max=2.20, use_v3_smooth=True, fast_128_input=True, use_relu=True).to(device)
    pn_v4.local_head.load_state_dict(
        torch.load(os.path.join(runs_dir, "postnet_v4_dark_hump_fast128_relu", "best_postnet_head.pt"), map_location=device, weights_only=True)
    )
    pn_v4.eval()

    test_imgs = sorted(glob.glob("/home/jason/Project/SuperResolution/data/test/*.png"))
    for idx, p in enumerate(test_imgs, 1):
        tag = f"test{idx}_{os.path.splitext(os.path.basename(p))[0].replace(' ', '_')}"
        lr = load_bgr_tensor(p, device)
        _, _, h, w = lr.shape
        sr = infer_tiled(backbone, lr, tile=128, overlap=8, scale=2).clamp(0.0, 1.0)

        out_v3, g_v3, _ = pn_v3(sr, gamma=1.0, sat=1.0, contrast=1.0, local_strength=0.7, lr_128=lr)
        out_v4, g_v4, _ = pn_v4(sr, gamma=1.0, sat=1.0, contrast=1.0, local_strength=0.7, lr_128=lr)
        out_v4_tone, _, _ = pn_v4(sr, gamma=0.90, sat=1.2, contrast=1.0, local_strength=0.6, lr_128=lr)

        # Measure pure-black border protection (pixels where input luma < 0.02)
        in_luma = 0.114 * lr[:, 0:1] + 0.587 * lr[:, 1:2] + 0.299 * lr[:, 2:3]
        black_mask = in_luma < 0.02
        b_v3 = g_v3[black_mask].mean().item() if black_mask.any() else 1.0
        b_v4 = g_v4[black_mask].mean().item() if black_mask.any() else 1.0

        # Measure dark-detail region boost (0.04 <= luma <= 0.20)
        dark_mask = (in_luma >= 0.04) & (in_luma <= 0.20)
        d_v3 = g_v3[dark_mask].mean().item() if dark_mask.any() else 1.0
        d_v4 = g_v4[dark_mask].mean().item() if dark_mask.any() else 1.0

        y_in = in_luma.mean().item()
        y_v3 = (0.114 * out_v3[:, 0] + 0.587 * out_v3[:, 1] + 0.299 * out_v3[:, 2]).mean().item()
        y_v4 = (0.114 * out_v4[:, 0] + 0.587 * out_v4[:, 1] + 0.299 * out_v4[:, 2]).mean().item()
        c_v3 = (out_v3.amax(dim=1) >= 254.0 / 255.0).float().mean().item() * 100.0
        c_v4 = (out_v4.amax(dim=1) >= 254.0 / 255.0).float().mean().item() * 100.0

        print(f"\n=== [{tag}] (local=0.7, g1/s1/c1) ===")
        print(f"  v3 (linear, max1.7): meanY={y_v3:.3f} | pure-black gain={b_v3:.2f}x | dark-detail gain={d_v3:.2f}x | clip={c_v3:.2f}%")
        print(f"  v4 (ReLU,   max2.2): meanY={y_v4:.3f} | pure-black gain={b_v4:.2f}x | dark-detail gain={d_v4:.2f}x | clip={c_v4:.2f}%")

        panels = [
            (f"y0 Input (meanY={y_in:.3f})", tensor_bgr_to_pil(sr)),
            (f"v3 Linear max1.7 (Y={y_v3:.3f}, blk={b_v3:.2f}x)", tensor_bgr_to_pil(out_v3)),
            (f"v4 ReLU max2.2 (Y={y_v4:.3f}, blk={b_v4:.2f}x)", tensor_bgr_to_pil(out_v4)),
            (f"v4 + Mild Tone (g0.9/s1.2/l0.6)", tensor_bgr_to_pil(out_v4_tone)),
            ("v3 Gain Map (blk lifted to 1.7x!)", gain_to_heatmap_pil(g_v3, 0.75, 2.20)),
            ("v4 Gain Map (blk protected, dark 2.2x!)", gain_to_heatmap_pil(g_v4, 0.75, 2.20)),
        ]
        save_path = os.path.join(out_dir, f"{tag}_v3_vs_v4.png")
        save_grid_2x3(panels, save_path)
        tensor_bgr_to_pil(out_v4).resize((w, h), Image.BICUBIC).save(os.path.join(out_dir, f"{tag}_v4_local07_preview.png"))
        print(f"  -> Saved {save_path}")


if __name__ == "__main__":
    main()
