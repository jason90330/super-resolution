import os
import glob
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from losses import CharbonnierLoss
from metrics import calc_psnr, calc_ssim_y
from train import set_seed
from train_postnet_defog import DefogDataset, _load_bgr
from train_unicolor_ms_v2 import chroma_l1_loss
from sota_defog.aodnet import AODNet
from sota_defog.gunet import gunet_t
from sota_defog.dehazeformer import dehazeformer_t
from sota_defog.MixDehazeNet import MixDehazeNet_t


def eval_whole_val(model, val_pairs, device, use_neg1_pos1: bool):
    model.eval()
    psnrs = []
    with torch.no_grad():
        for hz, cl in val_pairs:
            hz_g = hz.to(device)
            cl_g = cl.to(device)
            _, _, H, W = hz_g.shape
            pad_b = (32 - H % 32) % 32
            pad_r = (32 - W % 32) % 32
            hz_pad = F.pad(hz_g, (0, pad_r, 0, pad_b), mode="replicate") if (pad_b or pad_r) else hz_g
            inp = hz_pad * 2.0 - 1.0 if use_neg1_pos1 else hz_pad
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_neg1_pos1):
                out = model(inp)[:, :, :H, :W]
            out = (out.float() * 0.5 + 0.5).clamp(0.0, 1.0) if use_neg1_pos1 else out.float().clamp(0.0, 1.0)
            psnrs.append(calc_psnr(out, cl_g, 2, True))
    model.train()
    return float(np.mean(psnrs))


def train_one(name, build_fn, lr, iters, batch_size, use_neg1_pos1, ds, val_pairs, device, out_root):
    save_dir = os.path.join(out_root, name)
    os.makedirs(save_dir, exist_ok=True)
    ckpt_path = os.path.join(save_dir, f"best_{name}.pt")
    if os.path.exists(ckpt_path):
        print(f"[SKIP] {name} already trained at {ckpt_path}", flush=True)
        return

    set_seed(42)
    model = build_fn().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n================ TRAIN {name} (params={n_params:,}, iters={iters}, bs={batch_size}, lr={lr}) ================", flush=True)

    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)
    charb = CharbonnierLoss(eps=1e-3).to(device)
    sx = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]], device=device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    sy = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]], device=device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)

    def edge_l1(p, t):
        return 0.5 * (
            F.l1_loss(F.conv2d(p, sx, padding=1, groups=3), F.conv2d(t, sx, padding=1, groups=3))
            + F.l1_loss(F.conv2d(p, sy, padding=1, groups=3), F.conv2d(t, sy, padding=1, groups=3))
        )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=1e-5)

    best_psnr = -1.0
    t0 = time.time()
    it = 0
    model.train()
    while it < iters:
        for hz, cl in loader:
            it += 1
            hz = hz.to(device, non_blocking=True)
            cl = cl.to(device, non_blocking=True)
            inp = hz * 2.0 - 1.0 if use_neg1_pos1 else hz

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_neg1_pos1):
                pred = model(inp)
                pred_01 = (pred * 0.5 + 0.5).clamp(0.0, 1.0) if use_neg1_pos1 else pred.clamp(0.0, 1.0)
                loss = charb(pred_01, cl) + 0.15 * edge_l1(pred_01, cl) + 0.15 * chroma_l1_loss(pred_01, cl)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()

            if it % 1000 == 0 or it == iters:
                val_p = eval_whole_val(model, val_pairs, device, use_neg1_pos1)
                tag = ""
                if val_p > best_psnr:
                    best_psnr = val_p
                    torch.save(model.state_dict(), ckpt_path)
                    tag = " *BEST*"
                print(
                    f"  [{name}] iter {it:4d}/{iters} | loss={loss.item():.4f} | val_whole_psnr={val_p:.2f} dB | {time.time()-t0:.1f}s{tag}",
                    flush=True,
                )
            if it >= iters:
                break

    del model, opt, sch
    torch.cuda.empty_cache()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = "/home/jason/Project/SuperResolution/data/Defog_Synth"
    out_root = "/home/jason/Project/SuperResolution/runs/sota_defog"
    os.makedirs(out_root, exist_ok=True)

    ds = DefogDataset(os.path.join(root, "train", "hazy"), os.path.join(root, "train", "clean"), patch=256, repeat=12)

    # Preload 20-image stratified val subset for fast intermediate best-ckpt tracking
    val_paths = sorted(glob.glob(os.path.join(root, "val", "hazy", "*.png")))[::5]
    val_pairs = []
    for hp in val_paths:
        cp = os.path.join(root, "val", "clean", os.path.basename(hp))
        hz = torch.from_numpy(_load_bgr(hp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        cl = torch.from_numpy(_load_bgr(cp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0)
        val_pairs.append((hz, cl))

    torch.backends.cudnn.benchmark = True
    # Train all 4 SOTA edge-based baselines fairly on Defog_Synth
    configs = [
        ("aodnet", AODNet, 2.5e-3, 6000, 16, False),
        ("gunet_t", gunet_t, 1.2e-3, 3000, 12, True),
        ("dehazeformer_t", dehazeformer_t, 8.0e-4, 3000, 12, True),
        ("mixdehazenet_t", MixDehazeNet_t, 1.2e-3, 3000, 12, True),
    ]
    for name, fn, lr, iters, bs, neg1 in configs:
        train_one(name, fn, lr, iters, bs, neg1, ds, val_pairs, device, out_root)

    print("\nALL 4 SOTA EDGE DEFOG BASELINES FINISHED TRAINING!", flush=True)


if __name__ == "__main__":
    main()
