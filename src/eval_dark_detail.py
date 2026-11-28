import os
import glob
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F

from models import build_model
from post_net import LocalGainHead, compute_teacher_local_gain
from metrics import calc_psnr, calc_ssim_y, infer_tiled


def load_bgr_tensor(path: str, device: torch.device) -> torch.Tensor:
    img = np.array(Image.open(path).convert("RGB"), dtype=np.uint8)[:, :, ::-1].copy()
    return torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)


def tensor_bgr_to_pil(t: torch.Tensor) -> Image.Image:
    arr = (t.squeeze(0).clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(arr[:, :, ::-1])


def calc_edge_energy(img_bgr: torch.Tensor) -> float:
    luma = 0.114 * img_bgr[:, 0:1] + 0.587 * img_bgr[:, 1:2] + 0.299 * img_bgr[:, 2:3]
    gx = (luma[:, :, :, 1:] - luma[:, :, :, :-1]).abs().mean().item()
    gy = (luma[:, :, 1:, :] - luma[:, :, :-1, :]).abs().mean().item()
    return gx + gy


def calc_detail_retention(pred: torch.Tensor, ref: torch.Tensor) -> float:
    """
    Edge/detail retention ratio (similar to RCret on ref/1000014945.jpg):
    ratio of high-frequency Sobel gradient energy preserved relative to reference.
    """
    e_pred = calc_edge_energy(pred)
    e_ref = max(calc_edge_energy(ref), 1e-6)
    return e_pred / e_ref


def make_extreme_dark_u8(hr_bgr: torch.Tensor, gamma: float = 2.6, gain: float = 0.45):
    """
    Simulates realistic extreme-dark, rich-detail 8-bit LR/HR pair (mean luma ~ 0.06-0.12)
    with real 8-bit quantization (so dark-region quantization steps & detail loss are realistic).
    """
    hr_dark = (hr_bgr.clamp(0.0, 1.0).pow(gamma) * gain).clamp(0.0, 1.0)
    # Realistic 8-bit u8 quantization on LR input
    _, _, h, w = hr_dark.shape
    h2, w2 = (h // 2) * 2, (w // 2) * 2
    hr_dark = hr_dark[:, :, :h2, :w2]
    lr_dark = F.interpolate(hr_dark, size=(h2 // 2, w2 // 2), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
    lr_dark_u8 = torch.round(lr_dark * 255.0) / 255.0
    return lr_dark_u8, hr_dark


def find_dark_detail_crop(hr_bgr: torch.Tensor, crop_size: int = 192):
    luma = (0.114 * hr_bgr[0, 0] + 0.587 * hr_bgr[0, 1] + 0.299 * hr_bgr[0, 2]).cpu().numpy()
    h, w = luma.shape
    cs = min(crop_size, h, w)
    gx = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1]))
    gy = np.abs(np.diff(luma, axis=0, prepend=luma[:1, :]))
    grad = gx + gy
    best_sc, best_yx = -1.0, (max(0, (h - cs) // 2), max(0, (w - cs) // 2))
    step = max(16, cs // 6)
    for y in range(0, h - cs + 1, step):
        for x in range(0, w - cs + 1, step):
            m_luma = float(luma[y : y + cs, x : x + cs].mean())
            m_grad = float(grad[y : y + cs, x : x + cs].mean())
            # Prefer dark (low luma) AND high gradient detail
            sc = m_grad / (m_luma + 0.08)
            if sc > best_sc:
                best_sc = sc
                best_yx = (y, x)
    return best_yx[0], best_yx[1], cs


def save_dark_comparison(panels: list, crop_box, save_path: str, panel_size: int = 256):
    """
    panels: list of (label, pil_img, sublabel)
    Row 1: zoomed dark detail crop (256x256 nearest)
    Row 2: full image thumbnail with red crop box
    """
    header_h = 46
    pad = 8
    n = len(panels)
    gt_w, gt_h = panels[0][1].size
    cy, cx, cs = crop_box
    thumb_h = min(max(int(panel_size * gt_h / gt_w), 128), 220)

    canvas = Image.new("RGB", (n * panel_size + (n + 1) * pad, header_h + panel_size + pad + thumb_h + pad * 2), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 13)
        font_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    except Exception:
        font = ImageFont.load_default()
        font_sm = font

    for idx, (title, img, sub) in enumerate(panels):
        x0 = pad + idx * (panel_size + pad)
        draw.text((x0 + 4, 6), title, fill=(245, 245, 245), font=font)
        draw.text((x0 + 4, 24), sub, fill=(180, 220, 255), font=font_sm)

        crop = img.crop((cx, cy, cx + cs, cy + cs)).resize((panel_size, panel_size), Image.NEAREST)
        canvas.paste(crop, (x0, header_h))

        thumb = img.resize((panel_size, thumb_h), Image.BICUBIC)
        tdraw = ImageDraw.Draw(thumb)
        rx0, ry0 = int(cx * panel_size / gt_w), int(cy * thumb_h / gt_h)
        rx1, ry1 = int((cx + cs) * panel_size / gt_w), int((cy + cs) * thumb_h / gt_h)
        tdraw.rectangle([rx0, ry0, rx1, ry1], outline=(255, 70, 70), width=2)
        canvas.paste(thumb, (x0, header_h + panel_size + pad))

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    canvas.save(save_path)


@torch.no_grad()
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs_dir = "/home/jason/Project/SuperResolution/runs"
    out_dir = "/home/jason/Project/SuperResolution/comparisons/dark_detail"
    os.makedirs(out_dir, exist_ok=True)

    # Load SR backbones
    exp_names = ["exp0_baseline", "exp4_wide_c10_b6", "exp7_wide_c12_b5", "exp10_c12_b5_331"]
    backbones = {}
    for name in exp_names:
        m = build_model(name).get_deployed_model().to(device)
        m.load_state_dict(torch.load(os.path.join(runs_dir, name, "best_deployed.pt"), map_location=device, weights_only=True))
        m.eval()
        backbones[name] = m

    # Load trained 117-param PostNet heads (std256 and fast128)
    head_std = LocalGainHead(gain_min=0.75, gain_max=1.70, use_v3_smooth=True, fast_128_input=False).to(device)
    head_std.load_state_dict(torch.load(os.path.join(runs_dir, "postnet_bidirectional_std256", "best_postnet_head.pt"), map_location=device, weights_only=True))
    head_std.eval()

    head_fast = LocalGainHead(gain_min=0.75, gain_max=1.70, use_v3_smooth=True, fast_128_input=True).to(device)
    head_fast.load_state_dict(torch.load(os.path.join(runs_dir, "postnet_bidirectional_fast128", "best_postnet_head.pt"), map_location=device, weights_only=True))
    head_fast.eval()

    # 1. Find top-8 naturally dark & high-detail images from DIV2K Valid + Urban100
    div2k_hr = sorted(glob.glob("/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_valid_HR/*.png"))
    urban_hr = sorted(glob.glob("/home/jason/Project/SuperResolution/data/benchmarks/Urban100/Urban100_HR/*.png"))

    scored_nat = []
    for p in div2k_hr:
        stem = os.path.splitext(os.path.basename(p))[0]
        lp = f"/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_valid_LR_bicubic/X2/{stem}x2.png"
        hr = load_bgr_tensor(p, device)
        luma = (0.114 * hr[:, 0:1] + 0.587 * hr[:, 1:2] + 0.299 * hr[:, 2:3]).mean().item()
        edge = calc_edge_energy(hr)
        if luma < 0.35:
            scored_nat.append((edge / (luma + 0.05), luma, edge, lp, p, f"DIV2K_{stem}"))
    scored_nat.sort(reverse=True)
    nat_dark_set = scored_nat[:8]

    # 2. Extreme dark high-detail stress test (10 rich-detail Urban100 + DIV2K images pushed to mean luma ~0.07)
    stress_paths = [
        ("/home/jason/Project/SuperResolution/data/benchmarks/Urban100/Urban100_HR/img_004.png", "Urban_004"),
        ("/home/jason/Project/SuperResolution/data/benchmarks/Urban100/Urban100_HR/img_011.png", "Urban_011"),
        ("/home/jason/Project/SuperResolution/data/benchmarks/Urban100/Urban100_HR/img_024.png", "Urban_024"),
        ("/home/jason/Project/SuperResolution/data/benchmarks/Urban100/Urban100_HR/img_062.png", "Urban_062"),
        ("/home/jason/Project/SuperResolution/data/benchmarks/Urban100/Urban100_HR/img_073.png", "Urban_073"),
        ("/home/jason/Project/SuperResolution/data/benchmarks/Urban100/Urban100_HR/img_092.png", "Urban_092"),
        ("/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_valid_HR/0806.png", "DIV2K_0806"),
        ("/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_valid_HR/0810.png", "DIV2K_0810"),
        ("/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_valid_HR/0838.png", "DIV2K_0838"),
        ("/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_valid_HR/0869.png", "DIV2K_0869"),
    ]
    stress_paths = [(p, n) for p, n in stress_paths if os.path.exists(p)]

    pipelines = [
        ("Bicubic + fast128", None, head_fast),
        ("E0_base + std256", "exp0_baseline", head_std),
        ("E4_c10 + fast128", "exp4_wide_c10_b6", head_fast),
        ("E7_c12 + std256", "exp7_wide_c12_b5", head_std),
        ("E7_c12 + fast128", "exp7_wide_c12_b5", head_fast),
        ("E10_c12_331 + fast128", "exp10_c12_b5_331", head_fast),
    ]

    def run_suite(suite_name: str, items: list, local_val: float = 0.7, save_top_k: int = 3):
        stats = {p[0]: {"y0_psnr": [], "lifted_psnr": [], "lifted_ssim": [], "rcret": []} for p in pipelines}
        for idx, (lr, hr, tag) in enumerate(items):
            _, _, lh, lw = lr.shape
            hr = hr[:, :, : lh * 2, : lw * 2]
            # Ground-truth lifted reference (same local gain applied to HR GT, so SR accuracy is cleanly isolated!)
            gt_lifted, _ = compute_teacher_local_gain(hr, local_val, mode="bidirectional")
            # Also get student-gain applied to HR for fair SR comparison after identical light-up
            gt_student_lifted, _, _ = head_fast(hr, local_strength=local_val, lr_128=lr)

            crop_box = find_dark_detail_crop(hr, crop_size=min(192, hr.shape[-2] // 2, hr.shape[-1] // 2))
            panels = None
            if idx < save_top_k:
                panels = [
                    ("Input Dark y0 (GT)", tensor_bgr_to_pil(hr), f"meanY={hr.mean().item():.3f}"),
                    (f"GT Lifted (loc={local_val})", tensor_bgr_to_pil(gt_student_lifted), "Reference"),
                ]

            for pname, bname, head in pipelines:
                if bname is None:
                    y0 = F.interpolate(lr, size=(lh * 2, lw * 2), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
                else:
                    y0 = backbones[bname](lr).clamp(0.0, 1.0)
                lifted, _, _ = head(y0, local_strength=local_val, lr_128=lr)

                p_y0 = calc_psnr(y0, hr, shave=2, y_only=True)
                p_lift = calc_psnr(lifted, gt_student_lifted, shave=2, y_only=True)
                s_lift = calc_ssim_y(lifted, gt_student_lifted, shave=2)
                rcret = calc_detail_retention(lifted, gt_student_lifted)

                stats[pname]["y0_psnr"].append(p_y0)
                stats[pname]["lifted_psnr"].append(p_lift)
                stats[pname]["lifted_ssim"].append(s_lift)
                stats[pname]["rcret"].append(rcret)

                if panels is not None and pname in ["Bicubic + fast128", "E0_base + std256", "E7_c12 + fast128", "E10_c12_331 + fast128"]:
                    panels.append((pname, tensor_bgr_to_pil(lifted), f"PSNR {p_lift:.2f} | RCret {rcret:.3f}"))

            if panels is not None:
                save_dark_comparison(panels, crop_box, os.path.join(out_dir, f"{suite_name}_{tag}_dark_compare.png"))

        print(f"\n=== {suite_name} (N={len(items)}, local={local_val}) ===")
        summary = {}
        for pname in stats:
            s = {k: float(np.mean(v)) for k, v in stats[pname].items()}
            summary[pname] = s
            print(
                f"  {pname:23s} | y0_PSNR={s['y0_psnr']:.3f} | Lifted_PSNR={s['lifted_psnr']:.3f} | "
                f"Lifted_SSIM={s['lifted_ssim']:.4f} | RCret={s['rcret']:.4f}"
            )
        return summary

    # Prepare Suite A (Naturally dark high-detail DIV2K images)
    nat_items = []
    for _, luma, edge, lp, hp, tag in nat_dark_set:
        nat_items.append((load_bgr_tensor(lp, device), load_bgr_tensor(hp, device), tag))
    res_nat = run_suite("NaturalDark", nat_items, local_val=0.7, save_top_k=3)

    # Prepare Suite B (Extreme dark 8-bit stress test, mean luma ~0.07, rich high-freq details)
    stress_items = []
    for hp, tag in stress_paths:
        hr = load_bgr_tensor(hp, device)
        lr_d, hr_d = make_extreme_dark_u8(hr, gamma=2.6, gain=0.45)
        stress_items.append((lr_d, hr_d, tag))
    res_stress = run_suite("ExtremeDark_u8", stress_items, local_val=0.7, save_top_k=4)

    with open(os.path.join(out_dir, "dark_detail_metrics.json"), "w") as f:
        json.dump({"NaturalDark": res_nat, "ExtremeDark_u8": res_stress}, f, indent=2)


if __name__ == "__main__":
    main()
