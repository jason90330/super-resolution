import os
import json
import time
import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models import build_model
from losses import CharbonnierLoss
from dataset import DIV2KTrainDataset, DIV2KValidDataset
from metrics import calc_psnr
from post_net import LocalGainHead, GlobalToneChain, compute_teacher_local_gain


def tensor_bgr_to_pil(t: torch.Tensor) -> Image.Image:
    arr = (t.squeeze(0).clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(arr[:, :, ::-1])


def gain_to_heatmap_pil(gain: torch.Tensor, g_min: float, g_max: float) -> Image.Image:
    """
    Visualizes gain map: blue (<1.0 light-down), dark-gray (=1.0 identity), yellow/orange (>1.0 light-up).
    """
    g = gain.squeeze().cpu().numpy()
    h, w = g.shape
    rgb = np.zeros((h, w, 3), dtype=np.float32)
    # Neutral gray at 1.0
    up = np.clip((g - 1.0) / max(g_max - 1.0, 1e-4), 0.0, 1.0)
    dn = np.clip((1.0 - g) / max(1.0 - g_min, 1e-4), 0.0, 1.0)
    # Light-up: warm orange/yellow; Light-down: cool cyan/blue
    rgb[:, :, 0] = np.clip(0.15 + 0.85 * up, 0.0, 1.0)
    rgb[:, :, 1] = np.clip(0.15 + 0.70 * up + 0.45 * dn, 0.0, 1.0)
    rgb[:, :, 2] = np.clip(0.15 + 0.10 * up + 0.85 * dn, 0.0, 1.0)
    return Image.fromarray((rgb * 255.0 + 0.5).astype(np.uint8))


def save_postnet_visual(y0, teacher_out, student_out, teacher_g, student_g, g_min, g_max, save_path, local_val):
    panels = [
        ("y0 (local=0)", tensor_bgr_to_pil(y0)),
        (f"Teacher (loc={local_val:.1f})", tensor_bgr_to_pil(teacher_out)),
        (f"Student 117p (loc={local_val:.1f})", tensor_bgr_to_pil(student_out)),
        ("Teacher Gain", gain_to_heatmap_pil(teacher_g, g_min, g_max).resize(tensor_bgr_to_pil(y0).size, Image.NEAREST)),
        ("Student Gain", gain_to_heatmap_pil(student_g, g_min, g_max).resize(tensor_bgr_to_pil(y0).size, Image.NEAREST)),
    ]
    w, h = 320, 220
    header_h = 30
    pad = 8
    canvas = Image.new("RGB", (len(panels) * w + (len(panels) + 1) * pad, h + header_h + pad * 2), (24, 24, 28))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    except Exception:
        font = ImageFont.load_default()
    for i, (title, img) in enumerate(panels):
        x0 = pad + i * (w + pad)
        draw.text((x0 + 4, 6), title, fill=(245, 245, 245), font=font)
        canvas.paste(img.resize((w, h), Image.BICUBIC), (x0, header_h))
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    canvas.save(save_path)


def apply_dark_backlit_aug(lr_img: torch.Tensor) -> torch.Tensor:
    """
    On-the-fly dark / backlit / pure-black-border augmentation so the 117-param v4 head
    experiences realistic dark gaming scenes (meanY ~ 0.05..0.20) + pure black borders.
    """
    b, c, h, w = lr_img.shape
    out = lr_img.clone()
    for i in range(b):
        r = torch.rand(1).item()
        if r < 0.35:
            # Extreme dark gaming scene
            gam = 1.5 + torch.rand(1).item() * 1.4
            sc = 0.35 + torch.rand(1).item() * 0.45
            out[i] = (out[i].pow(gam) * sc).clamp(0.0, 1.0)
        elif r < 0.60:
            # Backlit vignette / scope dark edges + bright center
            yy = torch.linspace(-1, 1, h, device=lr_img.device).view(1, h, 1)
            xx = torch.linspace(-1, 1, w, device=lr_img.device).view(1, 1, w)
            r2 = xx * xx + yy * yy
            mask = (0.12 + 1.05 * torch.exp(-2.5 * r2)).clamp(0.0, 1.2)
            out[i] = (out[i].pow(1.6) * mask).clamp(0.0, 1.0)
        # 25% chance to add a pure-black border strip (simulating scope rim / letterbox)
        if torch.rand(1).item() < 0.25:
            bw = int(torch.randint(12, 36, (1,)).item())
            if torch.rand(1).item() < 0.5:
                out[i, :, :, :bw] = 0.0
            else:
                out[i, :, :bw, :] = 0.0
    return out


def train_postnet(
    backbone_exp: str = "exp7_wide_c12_b5",
    mode: str = "bidirectional",
    fast_128_input: bool = False,
    use_relu: bool = False,
    dark_aug: bool = False,
    iters: int = 3000,
    batch_size: int = 32,
    lr: float = 3e-3,
    data_dir: str = "/home/jason/Project/SuperResolution/data/DIV2K",
    runs_dir: str = "/home/jason/Project/SuperResolution/runs",
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if mode == "v4_dark_hump":
        g_min, g_max = 0.75, 2.20
    elif mode == "bidirectional":
        g_min, g_max = 0.75, 1.70
    else:
        g_min, g_max = 1.00, 2.00

    tag = f"postnet_{mode}_{'fast128' if fast_128_input else 'std256'}{'_relu' if use_relu else ''}"
    out_dir = os.path.join(runs_dir, tag)
    os.makedirs(out_dir, exist_ok=True)

    # 1. Load frozen deployed SR backbone
    ckpt = os.path.join(runs_dir, backbone_exp, "best_deployed.pt")
    backbone = build_model(backbone_exp).get_deployed_model().to(device)
    backbone.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad = False

    # 2. Build 117-param student LocalGainHead
    head = LocalGainHead(
        gain_min=g_min,
        gain_max=g_max,
        use_v3_smooth=True,
        fast_128_input=fast_128_input,
        use_relu=use_relu,
    ).to(device)
    n_params = sum(p.numel() for p in head.parameters())
    print(
        f"[POSTNET] {tag} | backbone={backbone_exp} (frozen) | head_params={n_params} | relu={use_relu} | dark_aug={dark_aug} | range=[{g_min}, {g_max}]",
        flush=True,
    )

    train_ds = DIV2KTrainDataset(data_dir, lr_patch=128, scale=2, repeat=10, cache_ram=True)
    valid_ds = DIV2KValidDataset(data_dir, scale=2)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    valid_loader = DataLoader(valid_ds, batch_size=1, shuffle=False, num_workers=2)

    charb = CharbonnierLoss(eps=1e-3).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=1e-5)

    step = 0
    t0 = time.time()
    head.train()
    while step < iters:
        for lr_img, _ in train_loader:
            if step >= iters:
                break
            lr_img = lr_img.to(device, non_blocking=True)
            if dark_aug:
                lr_img = apply_dark_backlit_aug(lr_img)
            with torch.no_grad():
                y0 = backbone(lr_img).clamp(0.0, 1.0)
                # Random local strength in [0.0, 0.8] per sample
                loc_max = 0.8 if mode == "v4_dark_hump" else 0.7
                loc = torch.rand(lr_img.size(0), device=device) * loc_max
                target_256, teacher_g128 = compute_teacher_local_gain(y0, loc, mode=mode)

            opt.zero_grad(set_to_none=True)
            pred_256, pred_g128, _ = head(y0, local_strength=loc, lr_128=lr_img)
            loss_pix = charb(pred_256, target_256)
            loss_gain = F.l1_loss(pred_g128, teacher_g128)
            loss = loss_pix + 0.1 * loss_gain
            loss.backward()
            opt.step()
            sched.step()
            step += 1

            if step % 500 == 0 or step == iters:
                print(
                    f"  [{tag}] step {step:4d}/{iters} | loss={loss.item():.5f} (pix={loss_pix.item():.5f}, gain={loss_gain.item():.5f}) | {time.time()-t0:.1f}s",
                    flush=True,
                )

    # Validation vs Teacher on DIV2K Valid (at local=0.5)
    head.eval()
    psnrs, gain_maes = [], []
    with torch.no_grad():
        for idx, (lr_img, _, stem) in enumerate(valid_loader):
            lr_img = lr_img.to(device)
            y0 = backbone(lr_img).clamp(0.0, 1.0)
            target_256, teacher_g128 = compute_teacher_local_gain(y0, 0.5, mode=mode)
            pred_256, pred_g128, _ = head(y0, local_strength=0.5, lr_128=lr_img)
            psnrs.append(calc_psnr(pred_256, target_256, shave=0, y_only=False))
            gain_maes.append(F.l1_loss(pred_g128, teacher_g128).item())

            if idx < 3:
                save_postnet_visual(
                    y0, target_256, pred_256, teacher_g128, pred_g128, g_min, g_max,
                    os.path.join("/home/jason/Project/SuperResolution/comparisons/postnet", f"{tag}_{stem[0]}.png"),
                    local_val=0.5,
                )

    metrics = {
        "tag": tag,
        "backbone": backbone_exp,
        "mode": mode,
        "fast_128_input": fast_128_input,
        "head_params": n_params,
        "val_psnr_vs_teacher": float(np.mean(psnrs)),
        "val_gain_mae": float(np.mean(gain_maes)),
        "train_time_s": round(time.time() - t0, 1),
    }
    torch.save(head.state_dict(), os.path.join(out_dir, "best_postnet_head.pt"))
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[DONE] {tag} | PSNR vs Teacher = {metrics['val_psnr_vs_teacher']:.2f} dB | Gain MAE = {metrics['val_gain_mae']:.4f}", flush=True)
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", type=str, default="exp7_wide_c12_b5")
    parser.add_argument("--mode", type=str, default="bidirectional", choices=["bidirectional", "lightup_only", "v4_dark_hump"])
    parser.add_argument("--fast-128", action="store_true")
    parser.add_argument("--use-relu", action="store_true")
    parser.add_argument("--dark-aug", action="store_true")
    parser.add_argument("--iters", type=int, default=3000)
    args = parser.parse_args()
    train_postnet(
        backbone_exp=args.backbone,
        mode=args.mode,
        fast_128_input=args.fast_128,
        use_relu=args.use_relu,
        dark_aug=args.dark_aug,
        iters=args.iters,
    )
