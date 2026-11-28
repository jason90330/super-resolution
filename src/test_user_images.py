import os
import glob
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F

from models import build_model
from post_net import PostNet
from metrics import infer_tiled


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


def find_interesting_crop(img_bgr: torch.Tensor, crop_size: int = 320):
    """
    Finds a detailed region in the 4K SR output (excluding extreme HUD edges).
    """
    luma = (0.114 * img_bgr[0, 0] + 0.587 * img_bgr[0, 1] + 0.299 * img_bgr[0, 2]).cpu().numpy()
    h, w = luma.shape
    cs = min(crop_size, h // 2, w // 2)
    gx = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1]))
    gy = np.abs(np.diff(luma, axis=0, prepend=luma[:1, :]))
    grad = gx + gy

    # Search central 70% to avoid UI corners
    y_start, y_end = int(h * 0.15), int(h * 0.85) - cs
    x_start, x_end = int(w * 0.15), int(w * 0.85) - cs
    best_sc, best_yx = -1.0, (h // 2 - cs // 2, w // 2 - cs // 2)
    step = max(32, cs // 4)
    for y in range(y_start, max(y_start + 1, y_end), step):
        for x in range(x_start, max(x_start + 1, x_end), step):
            sc = float(grad[y : y + cs, x : x + cs].mean())
            if sc > best_sc:
                best_sc = sc
                best_yx = (y, x)
    return best_yx[0], best_yx[1], cs


def save_sr_crop_strip(panels: list, crop_box, save_path: str, panel_size: int = 320):
    header_h = 34
    pad = 8
    n = len(panels)
    gt_w, gt_h = panels[0][1].size
    cy, cx, cs = crop_box
    thumb_h = int(panel_size * gt_h / gt_w)

    canvas = Image.new("RGB", (n * panel_size + (n + 1) * pad, header_h + panel_size + pad + thumb_h + pad * 2), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except Exception:
        font = ImageFont.load_default()

    for idx, (label, img) in enumerate(panels):
        x0 = pad + idx * (panel_size + pad)
        draw.text((x0 + 4, 8), label, fill=(245, 245, 245), font=font)
        crop = img.crop((cx, cy, cx + cs, cy + cs)).resize((panel_size, panel_size), Image.NEAREST)
        canvas.paste(crop, (x0, header_h))

        thumb = img.resize((panel_size, thumb_h), Image.BICUBIC)
        tdraw = ImageDraw.Draw(thumb)
        rx0, ry0 = int(cx * panel_size / gt_w), int(cy * thumb_h / gt_h)
        rx1, ry1 = int((cx + cs) * panel_size / gt_w), int((cy + cs) * thumb_h / gt_h)
        tdraw.rectangle([rx0, ry0, rx1, ry1], outline=(255, 60, 60), width=2)
        canvas.paste(thumb, (x0, header_h + panel_size + pad))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    canvas.save(save_path)


def save_grid_2x3(panels: list, save_path: str, tile_w: int = 640, tile_h: int = 360):
    header_h = 32
    pad = 10
    cols, rows = 3, 2
    canvas = Image.new("RGB", (cols * tile_w + (cols + 1) * pad, rows * (tile_h + header_h) + (rows + 1) * pad), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 16)
    except Exception:
        font = ImageFont.load_default()

    for idx, (label, img) in enumerate(panels[:6]):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tile_w + pad)
        y0 = pad + r * (tile_h + header_h + pad)
        draw.text((x0 + 4, y0 + 6), label, fill=(245, 245, 245), font=font)
        canvas.paste(img.resize((tile_w, tile_h), Image.BICUBIC), (x0, y0 + header_h))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    canvas.save(save_path)


@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs_dir = "/home/jason/Project/SuperResolution/runs"
    out_dir = "/home/jason/Project/SuperResolution/comparisons/user_test"
    os.makedirs(out_dir, exist_ok=True)

    # Load SR backbones
    exps = ["exp0_baseline", "exp4_wide_c10_b6", "exp7_wide_c12_b5", "exp10_c12_b5_331"]
    backbones = {}
    for e in exps:
        m = build_model(e).get_deployed_model().to(device)
        m.load_state_dict(torch.load(os.path.join(runs_dir, e, "best_deployed.pt"), map_location=device, weights_only=True))
        m.eval()
        backbones[e] = m

    # Load trained 117-param PostNet (fast128)
    postnet = PostNet(gain_min=0.75, gain_max=1.70, use_v3_smooth=True, fast_128_input=True).to(device)
    postnet.local_head.load_state_dict(
        torch.load(os.path.join(runs_dir, "postnet_bidirectional_fast128", "best_postnet_head.pt"), map_location=device, weights_only=True)
    )
    postnet.eval()

    test_imgs = sorted(glob.glob("/home/jason/Project/SuperResolution/data/test/*.png"))
    for idx, p in enumerate(test_imgs, 1):
        tag = f"test{idx}_{os.path.splitext(os.path.basename(p))[0].replace(' ', '_')}"
        lr = load_bgr_tensor(p, device)
        _, _, h, w = lr.shape
        mean_y_in = (0.114 * lr[:, 0] + 0.587 * lr[:, 1] + 0.299 * lr[:, 2]).mean().item()
        print(f"\n=== [{tag}] input={w}x{h}, meanY={mean_y_in:.3f} ===")

        # 1. Tile-based 2x SR comparison (128x128 tiles, overlap=8)
        bic = F.interpolate(lr, size=(h * 2, w * 2), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        sr_outs = {}
        for e in exps:
            sr_outs[e] = infer_tiled(backbones[e], lr, tile=128, overlap=8, scale=2).clamp(0.0, 1.0)

        crop_box = find_interesting_crop(sr_outs["exp7_wide_c12_b5"], crop_size=320)
        sr_panels = [
            ("Bicubic 2x", tensor_bgr_to_pil(bic)),
            ("E0_baseline (C8x8b)", tensor_bgr_to_pil(sr_outs["exp0_baseline"])),
            ("E4_c10 (C10x6b)", tensor_bgr_to_pil(sr_outs["exp4_wide_c10_b6"])),
            ("E7_c12 (C12x5b)", tensor_bgr_to_pil(sr_outs["exp7_wide_c12_b5"])),
            ("E10_c12_331 (17c)", tensor_bgr_to_pil(sr_outs["exp10_c12_b5_331"])),
        ]
        sr_path = os.path.join(out_dir, f"{tag}_sr_compare.png")
        save_sr_crop_strip(sr_panels, crop_box, sr_path)
        print(f"  Saved SR compare: {sr_path}")

        # 2. PostNet (E7_c12 + fast128) comparison grid:
        #    [y0 (local=0)] | [local=0.3 (g1,s1,c1)] | [local=0.5 (g1,s1,c1)]
        #    [local=0.7 (g1,s1,c1)] | [Default Tone (g0.85,s1.3,c1.0,l0.3)] | [Gain Map (loc=0.7)]
        sr_best = sr_outs["exp7_wide_c12_b5"]
        configs = [
            ("y0 (local=0.0, raw SR)", 1.0, 1.0, 1.0, 0.0),
            ("Pure Local=0.3 (g1/s1/c1)", 1.0, 1.0, 1.0, 0.3),
            ("Pure Local=0.5 (g1/s1/c1)", 1.0, 1.0, 1.0, 0.5),
            ("Pure Local=0.7 (g1/s1/c1)", 1.0, 1.0, 1.0, 0.7),
            ("Default Tone (g0.85/s1.3/c1/l0.3)", 0.85, 1.3, 1.0, 0.3),
        ]
        pn_panels = []
        last_g128 = None
        for label, g, s, c, lv in configs:
            out, g128, _ = postnet(sr_best, gamma=g, sat=s, contrast=c, local_strength=lv, lr_128=lr)
            my = (0.114 * out[:, 0] + 0.587 * out[:, 1] + 0.299 * out[:, 2]).mean().item()
            clip_pct = (out.amax(dim=1) >= 254.0 / 255.0).float().mean().item() * 100.0
            print(f"  {label:35s} | meanY={my:.3f} | gain=[{g128.min().item():.2f}, {g128.max().item():.2f}] | clip={clip_pct:.2f}%")
            pn_panels.append((f"{label} | Y={my:.3f}", tensor_bgr_to_pil(out)))
            if lv == 0.7:
                last_g128 = g128
                # Save 1080p-preview full PNG of local=0.7 for user close inspection
                tensor_bgr_to_pil(out).resize((w, h), Image.BICUBIC).save(os.path.join(out_dir, f"{tag}_local07_preview.png"))

        pn_panels.append(("Gain Map (loc=0.7 | Y=up, B=down)", gain_to_heatmap_pil(last_g128, 0.75, 1.70)))
        pn_path = os.path.join(out_dir, f"{tag}_postnet_grid.png")
        save_grid_2x3(pn_panels, pn_path)
        print(f"  Saved PostNet grid: {pn_path}")


if __name__ == "__main__":
    main()
