import os
import glob
import json
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from losses import CharbonnierLoss
from metrics import calc_psnr, calc_ssim_y
from train import set_seed
from post_net import PostNet
from train_postnet_defog import DefogDataset, _load_bgr, _to_pil_rgb, save_row_strip


class UniColorHead(nn.Module):
    """
    Zero-Branch Serial Subpixel-Space Unified Color Enhancer (~4.1K params, BFS Peak TCM = 288 KB):
      Replaces PostNet v5-MS (Defog) + GlobalToneChain (256^2) + PostNet v4 (LocalEnhance)
      with ONE single plain-Conv serial chain operating in 128x128x12 subpixel space BEFORE PixelShuffle(2)!

      - Input: y_sub (B, 12, 128, 128) [192 KB]
      - c1: Conv 3x3 (12->12, s=2) + ReLU -> 64x64x12 [48 KB]
      - c2: Conv 3x3 (12->12, s=2) + ReLU -> 32x32x12 [12 KB]
      - c3: Conv 3x3 (12->12, s=1) + ReLU -> 32x32x12 [12 KB] (~48px RF @ 128^2)
      - head_defog: Conv 1x1 (12->6, Zero-Init) -> 32x32x6 [6 KB] (dA_BGR, dB_BGR)
      - head_tone:  Conv 1x1 (12->6, Zero-Init) -> 32x32x6 [6 KB] (dA_BGR, dB_BGR)
      - Combine at 32x32 -> Bilinear 4x -> 128x128x6 [96 KB] (naturally smooth, no AvgPool needed!)
      - Subpixel affine: y_enh_sub = clamp(A_sub * y_sub + B_sub, 0, 1) -> PixelShuffle(2) -> 256x256x3
    """

    def __init__(self, ch: int = 12):
        super().__init__()
        self.c1 = nn.Conv2d(12, ch, kernel_size=3, stride=2, padding=1)
        self.c2 = nn.Conv2d(ch, ch, kernel_size=3, stride=2, padding=1)
        self.c3 = nn.Conv2d(ch, ch, kernel_size=3, stride=1, padding=1)
        self.act = nn.ReLU(inplace=True)

        self.head_defog = nn.Conv2d(ch, 6, kernel_size=1, stride=1, padding=0)
        self.head_tone = nn.Conv2d(ch, 6, kernel_size=1, stride=1, padding=0)
        nn.init.zeros_(self.head_defog.weight)
        nn.init.zeros_(self.head_defog.bias)
        nn.init.zeros_(self.head_tone.weight)
        nn.init.zeros_(self.head_tone.bias)

    def forward_subpixel(self, y_sub: torch.Tensor, s_defog: float = 1.0, s_tone: float = 1.0) -> torch.Tensor:
        """
        y_sub: (B, 12, H, W) where PixelShuffle(2) maps [c*4 .. c*4+3] -> channel c at (2H, 2W).
        """
        f = self.act(self.c1(y_sub))
        f = self.act(self.c2(f))
        f = self.act(self.c3(f))

        ab_d = self.head_defog(f)
        ab_t = self.head_tone(f)
        ab_32 = s_defog * ab_d + s_tone * ab_t  # (B, 6, H/4, W/4)

        a_32 = (1.0 + ab_32[:, 0:3]).clamp(0.65, 3.00)
        b_32 = ab_32[:, 3:6].clamp(-0.85, 0.45)

        ab_up = F.interpolate(torch.cat([a_32, b_32], dim=1), size=y_sub.shape[2:], mode="bilinear", align_corners=False)
        a_128 = ab_up[:, 0:3]  # (B, 3, H, W)
        b_128 = ab_up[:, 3:6]  # (B, 3, H, W)

        # Broadcast each BGR channel across its 4 subpixels (exact PixelShuffle(2) channel layout!)
        a_sub = a_128.repeat_interleave(4, dim=1)  # (B, 12, H, W)
        b_sub = b_128.repeat_interleave(4, dim=1)  # (B, 12, H, W)
        return (a_sub * y_sub + b_sub).clamp(0.0, 1.0)

    def forward(self, img_256: torch.Tensor, s_defog: float = 1.0, s_tone: float = 1.0) -> torch.Tensor:
        """Convenience wrapper for 256x256 images: PixelUnshuffle(2) -> Subpixel UniColor -> PixelShuffle(2)."""
        y_sub = F.pixel_unshuffle(img_256, 2)
        y_enh_sub = self.forward_subpixel(y_sub, s_defog=s_defog, s_tone=s_tone)
        return F.pixel_shuffle(y_enh_sub, 2)


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = "/home/jason/Project/SuperResolution/data/Defog_Synth"
    out_run = "/home/jason/Project/SuperResolution/runs/unicolor_head_v1"
    out_vis = "/home/jason/Project/SuperResolution/comparisons/unicolor_head"
    os.makedirs(out_run, exist_ok=True)
    os.makedirs(out_vis, exist_ok=True)

    # 1. Load PostNet v4 teacher (GlobalToneChain + LocalGainHead fast128_relu)
    teacher_v4 = PostNet(
        gain_min=0.75, gain_max=2.20, use_v3_smooth=True, fast_128_input=True, use_relu=True
    ).to(device)
    teacher_v4.local_head.load_state_dict(
        torch.load(
            "/home/jason/Project/SuperResolution/runs/postnet_v4_dark_hump_fast128_relu/best_postnet_head.pt",
            map_location=device,
            weights_only=True,
        )
    )
    teacher_v4.eval()

    @torch.no_grad()
    def apply_v4_teacher(img_256: torch.Tensor) -> torch.Tensor:
        out, _, _ = teacher_v4(img_256, gamma=0.86, sat=1.22, contrast=1.06, local_strength=0.60)
        return out.clamp(0.0, 1.0)

    # 2. Build UniColorHead
    model = UniColorHead(ch=12).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[UNICOLOR HEAD] Zero-Branch Serial Subpixel UniColorHead params = {n_params}", flush=True)

    ds = DefogDataset(os.path.join(root, "train", "hazy"), os.path.join(root, "train", "clean"), patch=256, repeat=12)
    loader = DataLoader(ds, batch_size=16, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    charb = CharbonnierLoss(eps=1e-3).to(device)
    sx = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]], device=device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    sy = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]], device=device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)

    def edge_l1(p, t):
        return 0.5 * (
            F.l1_loss(F.conv2d(p, sx, padding=1, groups=3), F.conv2d(t, sx, padding=1, groups=3))
            + F.l1_loss(F.conv2d(p, sy, padding=1, groups=3), F.conv2d(t, sy, padding=1, groups=3))
        )

    iters = 7000
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=1e-5)

    t0 = time.time()
    it = 0
    model.train()
    while it < iters:
        for hz, cl in loader:
            it += 1
            hz, cl = hz.to(device, non_blocking=True), cl.to(device, non_blocking=True)
            cl_v4 = apply_v4_teacher(cl)

            opt.zero_grad(set_to_none=True)
            # Task 1: Pure Defog (s_defog=1, s_tone=0): hazy -> clean
            out_defog = model(hz, s_defog=1.0, s_tone=0.0)
            l_defog = charb(out_defog, cl) + 0.12 * edge_l1(out_defog, cl)

            # Task 2: Pure Tone + Local Enhance (s_defog=0, s_tone=1): clean -> PostNet_v4(clean)
            out_tone = model(cl, s_defog=0.0, s_tone=1.0)
            l_tone = charb(out_tone, cl_v4) + 0.10 * edge_l1(out_tone, cl_v4)

            # Task 3: Joint Defog + Tone + Local (s_defog=1, s_tone=1): hazy -> PostNet_v4(clean)
            out_both = model(hz, s_defog=1.0, s_tone=1.0)
            l_both = charb(out_both, cl_v4) + 0.10 * edge_l1(out_both, cl_v4)

            loss = l_defog + 1.2 * l_tone + 0.8 * l_both
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()

            if it % 2000 == 0 or it == iters:
                print(
                    f"  [UniColorHead] iter {it:4d}/{iters} | defog={l_defog.item():.4f} | tone={l_tone.item():.4f} | both={l_both.item():.4f} | {time.time()-t0:.1f}s",
                    flush=True,
                )
            if it >= iters:
                break

    model.eval()
    torch.save(model.state_dict(), os.path.join(out_run, "best_unicolor_head.pt"))

    # ==================== BENCHMARK 1: Defog (100 Defog_Synth/val) ====================
    cats = ["day_fog", "night_mist", "battle_smoke", "clear"]
    val_hazy_paths = sorted(glob.glob(os.path.join(root, "val", "hazy", "*.png")))
    defog_stats = {c: {"psnr": [], "ssim": []} for c in cats}
    tone_psnr, tone_ssim, both_psnr, both_ssim = [], [], [], []
    saved_cat = set()

    with torch.no_grad():
        for hp in val_hazy_paths:
            fn = os.path.basename(hp)
            cat = next(c for c in cats if c in fn)
            cp = os.path.join(root, "val", "clean", fn)
            hz_t = torch.from_numpy(_load_bgr(hp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            cl_t = torch.from_numpy(_load_bgr(cp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            cl_v4 = apply_v4_teacher(cl_t)

            o_defog = model(hz_t, s_defog=1.0, s_tone=0.0)
            o_tone = model(cl_t, s_defog=0.0, s_tone=1.0)
            o_both = model(hz_t, s_defog=1.0, s_tone=1.0)

            defog_stats[cat]["psnr"].append(calc_psnr(o_defog, cl_t, 2, True))
            defog_stats[cat]["ssim"].append(calc_ssim_y(o_defog, cl_t, 2))
            tone_psnr.append(calc_psnr(o_tone, cl_v4, 2, True))
            tone_ssim.append(calc_ssim_y(o_tone, cl_v4, 2))
            both_psnr.append(calc_psnr(o_both, cl_v4, 2, True))
            both_ssim.append(calc_ssim_y(o_both, cl_v4, 2))

            if cat in ("day_fog", "night_mist") and cat not in saved_cat:
                saved_cat.add(cat)
                save_row_strip(
                    [
                        ("1. Hazy Input", _to_pil_rgb(hz_t)),
                        (f"2. UniColor Defog Only ({calc_psnr(o_defog, cl_t, 2, True):.1f}dB)", _to_pil_rgb(o_defog)),
                        (f"3. UniColor Defog+Tone ({calc_psnr(o_both, cl_v4, 2, True):.1f}dB)", _to_pil_rgb(o_both)),
                        ("4. Target PostNet_v4(GT)", _to_pil_rgb(cl_v4)),
                    ],
                    os.path.join(out_vis, f"val_unicolor_{cat}_compare.png"),
                )

    summary = {
        "params": n_params,
        "train_sec": round(time.time() - t0, 1),
        "defog_only": {
            c: {"psnr": round(float(np.mean(defog_stats[c]["psnr"])), 2), "ssim": round(float(np.mean(defog_stats[c]["ssim"])), 4)}
            for c in cats
        },
        "tone_only_vs_postnet_v4_teacher": {
            "psnr": round(float(np.mean(tone_psnr)), 2),
            "ssim": round(float(np.mean(tone_ssim)), 4),
        },
        "joint_defog_plus_tone_vs_v4_gt": {
            "psnr": round(float(np.mean(both_psnr)), 2),
            "ssim": round(float(np.mean(both_ssim)), 4),
        },
    }
    print("\n=== UniColorHead (4,080 params, Zero-Branch Serial Subpixel) Summary ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    with open(os.path.join(out_vis, "metrics_unicolor_head.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # ==================== BENCHMARK 2: Real Game Frames ====================
    clips = [
        ("/home/jason/Project/SuperResolution/data/demo_clips/01_tarkov_night_raid.mp4", 4.0, (240, 620, 512, 512), "real_game_tarkov_unicolor.png"),
        ("/home/jason/Project/SuperResolution/data/demo_clips/02_sniper_elite5_night.mp4", 3.0, (220, 660, 512, 512), "real_game_sniper_unicolor.png"),
    ]
    with torch.no_grad():
        for vpath, sec, (y0, x0, h, w), out_name in clips:
            if not os.path.exists(vpath):
                continue
            cap = cv2.VideoCapture(vpath)
            fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(sec * fps))
            ok, frame = cap.read()
            cap.release()
            if not ok:
                continue
            crop = frame[y0 : y0 + h, x0 : x0 + w]
            t = torch.from_numpy(crop).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            o_v4 = apply_v4_teacher(t)
            o_df = model(t, s_defog=0.7, s_tone=0.0)
            o_both = model(t, s_defog=0.7, s_tone=1.0)
            save_row_strip(
                [
                    ("1. Original Game Frame", _to_pil_rgb(t)),
                    ("2. Old PostNet v4 (Tone+Local)", _to_pil_rgb(o_v4)),
                    ("3. UniColor (Defog 0.7 only)", _to_pil_rgb(o_df)),
                    ("4. UniColor (Defog 0.7 + Tone 1.0)", _to_pil_rgb(o_both)),
                ],
                os.path.join(out_vis, out_name),
            )
            print(f"Saved {out_name}", flush=True)


if __name__ == "__main__":
    main()
