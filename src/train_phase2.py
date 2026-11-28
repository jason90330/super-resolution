import os
import copy
import json
import time
import random
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models import build_model
from losses import DarkFreqEdgeLoss
from dataset import DF2KTrainDataset, DIV2KValidDataset, build_df2k_ram_pool
from metrics import calc_psnr, calc_ssim_y, calc_dark_psnr, infer_tiled, profile_model_edge
from quant import QuantWrapper, calibrate_ptq
from train import set_seed, evaluate_model, verify_folding
from eval_benchmarks import evaluate_benchmarks


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.decay = decay
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])


def apply_cutblur(lr: torch.Tensor, hr: torch.Tensor, prob: float = 0.5, alpha: float = 0.7):
    """
    CutBlur (CVPR 2020): randomly pastes a bicubic-upsampled LR region onto HR
    (or HR-downsampled region onto LR) so the SR network learns WHERE to sharpen and WHERE to preserve.
    """
    if random.random() > prob:
        return lr, hr
    b, c, lh, lw = lr.shape
    scale = hr.shape[-1] // lw
    ratio = random.uniform(0.25, alpha)
    ch, cw = int(lh * ratio), int(lw * ratio)
    y0 = random.randint(0, lh - ch)
    x0 = random.randint(0, lw - cw)

    lr_out = lr.clone()
    hr_out = hr.clone()
    if random.random() < 0.5:
        # Paste bicubic-upsampled LR onto HR (teaches identity preservation)
        lr_up = F.interpolate(lr[:, :, y0 : y0 + ch, x0 : x0 + cw], scale_factor=scale, mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        hr_out[:, :, y0 * scale : (y0 + ch) * scale, x0 * scale : (x0 + cw) * scale] = lr_up
    else:
        # Paste downsampled HR onto LR (or keep HR sharper)
        hr_dn = F.interpolate(
            hr[:, :, y0 * scale : (y0 + ch) * scale, x0 * scale : (x0 + cw) * scale],
            size=(ch, cw),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).clamp(0.0, 1.0)
        lr_out[:, :, y0 : y0 + ch, x0 : x0 + cw] = hr_dn
    return lr_out, hr_out


def fakd_loss(feat_s: torch.Tensor, feat_t: torch.Tensor, pool_size: int = 16) -> torch.Tensor:
    """
    Feature Affinity Knowledge Distillation (FAKD):
    Matches normalized spatial affinity matrices (N x N) between Student and Teacher
    regardless of channel count mismatch (e.g., C=12/16 student vs C=32 teacher).
    """
    fs = F.adaptive_avg_pool2d(feat_s.float(), (pool_size, pool_size)).flatten(2)  # (B, Cs, N)
    ft = F.adaptive_avg_pool2d(feat_t.float(), (pool_size, pool_size)).flatten(2)  # (B, Ct, N)
    fs = F.normalize(fs, dim=1)
    ft = F.normalize(ft, dim=1)
    aff_s = torch.bmm(fs.transpose(1, 2), fs)  # (B, N, N)
    aff_t = torch.bmm(ft.transpose(1, 2), ft)  # (B, N, N)
    return F.l1_loss(aff_s, aff_t)


def train_phase2_experiment(
    exp_name: str,
    df2k_pool: list,
    valid_ds: DIV2KValidDataset,
    out_dir: str,
    iters: int = 24000,
    warmup_64_iters: int = 4000,
    batch_size: int = 32,
    lr: float = 2e-3,
    seed: int = 42,
    use_cutblur: bool = True,
    use_ema: bool = True,
    teacher_ckpt: str | None = None,
    qat_iters: int = 2500,
    run_name: str | None = None,
):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    save_tag = run_name or exp_name
    exp_dir = os.path.join(out_dir, save_tag)
    metrics_path = os.path.join(exp_dir, "metrics.json")
    if os.path.exists(metrics_path):
        print(f"[SKIP] {save_tag} already exists: {metrics_path}", flush=True)
        with open(metrics_path) as f:
            return json.load(f)

    os.makedirs(exp_dir, exist_ok=True)
    valid_loader = DataLoader(valid_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    # Zero-I/O RAM-backed progressive patch datasets: stage 1 (64x64) -> stage 2 (128x128)
    ds_64 = DF2KTrainDataset(df2k_pool, lr_patch=64, scale=2, repeat=2)
    ds_128 = DF2KTrainDataset(df2k_pool, lr_patch=128, scale=2, repeat=2)

    loader_64 = DataLoader(ds_64, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True, persistent_workers=True)
    loader_128 = DataLoader(ds_128, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True, persistent_workers=True)

    model = build_model(exp_name).to(device)
    ema = ModelEMA(model, decay=0.999) if use_ema else None
    criterion = DarkFreqEdgeLoss().to(device)

    teacher = None
    if teacher_ckpt is not None and os.path.exists(teacher_ckpt):
        teacher = build_model("p2_teacher_c32_b8").get_deployed_model().to(device)
        teacher.load_state_dict(torch.load(teacher_ckpt, map_location=device, weights_only=True))
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"[DISTILL] Loaded teacher from {teacher_ckpt}", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iters, eta_min=1e-5)

    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
    best_psnr = -1.0
    best_state = None
    t0 = time.time()
    step = 0

    print(f"\n{'='*76}")
    print(f"[PHASE 2 START] {save_tag} ({exp_name}) | DF2K | iters={iters} (64->{warmup_64_iters}, 128->{iters-warmup_64_iters}) | CutBlur={use_cutblur} | EMA={use_ema} | Distill={teacher is not None}")
    print(f"{'='*76}", flush=True)

    model.train()
    eval_every = max(4000, iters // 6)

    while step < iters:
        cur_loader = loader_64 if step < warmup_64_iters else loader_128
        for lr_img, hr_img in cur_loader:
            if step >= iters or (cur_loader is loader_64 and step >= warmup_64_iters):
                break
            lr_img = lr_img.to(device, non_blocking=True)
            hr_img = hr_img.to(device, non_blocking=True)

            if use_cutblur:
                lr_img, hr_img = apply_cutblur(lr_img, hr_img, prob=0.5)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                if teacher is not None:
                    sr, feat_s = model.forward_with_feat(lr_img)
                    with torch.no_grad():
                        sr_t, feat_t = teacher.forward_with_feat(lr_img)
                    loss_gt = criterion(sr, hr_img)
                    loss_kd_out = F.l1_loss(sr, sr_t.detach())
                    loss_kd_feat = fakd_loss(feat_s, feat_t.detach(), pool_size=16)
                    loss = 0.85 * loss_gt + 0.15 * loss_kd_out + 0.05 * loss_kd_feat
                else:
                    sr = model(lr_img)
                    loss = criterion(sr, hr_img)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            if ema is not None:
                ema.update(model)
            step += 1

            if step % 2000 == 0 or step == iters:
                print(
                    f"  [{save_tag}] step {step:5d}/{iters} (patch={'64' if step<=warmup_64_iters else '128'}) | loss={loss.item():.5f} | lr={scheduler.get_last_lr()[0]:.2e} | {time.time()-t0:.1f}s",
                    flush=True,
                )

            if step % eval_every == 0 or step == iters:
                eval_m = ema.ema if ema is not None else model
                val = evaluate_model(eval_m, valid_loader, device, eval_tiled=False)
                print(
                    f"  --> VAL @ {step:5d}: Y-PSNR={val['y_psnr']:.3f} dB | Y-SSIM={val['y_ssim']:.4f} | Dark-PSNR={val['dark_psnr']:.3f} dB",
                    flush=True,
                )
                if val["y_psnr"] > best_psnr:
                    best_psnr = val["y_psnr"]
                    best_state = {k: v.detach().cpu().clone() for k, v in eval_m.state_dict().items()}
                model.train()

    train_time = time.time() - t0
    model.load_state_dict(best_state)
    deployed = model.get_deployed_model().to(device)
    fold_err = verify_folding(model, deployed, device)
    print(f"  [FOLD CHECK] max_abs_diff = {fold_err:.2e}", flush=True)
    assert fold_err < 1e-4, f"Fold error too large: {fold_err}"

    hw = profile_model_edge(deployed, tile=128)
    fp32_eval = evaluate_model(deployed, valid_loader, device, eval_tiled=True)

    # INT8 PTQ + gentle QAT (skip QAT for teacher)
    ptq_eval, qat_eval = None, None
    if exp_name != "p2_teacher_c32_b8":
        qmodel = QuantWrapper(deployed, bits=8).to(device)
        calibrate_ptq(qmodel, loader_128, device, max_batches=30)
        ptq_eval = evaluate_model(qmodel, valid_loader, device, eval_tiled=False)

        if qat_iters > 0:
            print(f"  [QAT] Fine-tuning {save_tag} for {qat_iters} iters (lr=3e-5)...", flush=True)
            qmodel.train()
            qmodel.set_mode(observing=True, quant_enabled=True)
            q_opt = torch.optim.AdamW(qmodel.parameters(), lr=3e-5, weight_decay=1e-5)
            q_sched = torch.optim.lr_scheduler.CosineAnnealingLR(q_opt, T_max=qat_iters, eta_min=5e-6)
            q_step = 0
            while q_step < qat_iters:
                for lr_img, hr_img in loader_128:
                    if q_step >= qat_iters:
                        break
                    lr_img = lr_img.to(device, non_blocking=True)
                    hr_img = hr_img.to(device, non_blocking=True)
                    if q_step == int(qat_iters * 0.8):
                        qmodel.set_mode(observing=False, quant_enabled=True)
                    q_opt.zero_grad(set_to_none=True)
                    sr = qmodel(lr_img)
                    loss = criterion(sr, hr_img)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(qmodel.parameters(), 1.0)
                    q_opt.step()
                    q_sched.step()
                    q_step += 1
            qmodel.eval()
            qmodel.set_mode(observing=False, quant_enabled=True)
            qat_eval = evaluate_model(qmodel, valid_loader, device, eval_tiled=False)
            torch.save(qmodel.state_dict(), os.path.join(exp_dir, "best_qat.pt"))

    torch.save(deployed.state_dict(), os.path.join(exp_dir, "best_deployed.pt"))

    result = {
        "exp_name": save_tag,
        "arch": exp_name,
        "iters": iters,
        "train_time_s": round(train_time, 1),
        "fold_max_err": fold_err,
        "hw": hw,
        "fp32": fp32_eval,
        "ptq_int8": ptq_eval,
        "ptq_drop": (fp32_eval["y_psnr"] - ptq_eval["y_psnr"]) if ptq_eval else 0.0,
        "qat_int8": qat_eval,
    }
    with open(metrics_path, "w") as f:
        json.dump(result, f, indent=2)

    ptq_s = f"PTQ={ptq_eval['y_psnr']:.3f}" if ptq_eval else "PTQ=N/A"
    qat_s = f"QAT={qat_eval['y_psnr']:.3f}" if qat_eval else "QAT=N/A"
    print(
        f"[DONE] {save_tag} | FP32={fp32_eval['y_psnr']:.3f} dB (SSIM {fp32_eval['y_ssim']:.4f}, Dark {fp32_eval['dark_psnr']:.3f}) | "
        f"Tile0_drop={fp32_eval['tile0_drop']:.3f} | {ptq_s} | {qat_s} | MACs={hw['macs_M']:.1f}M, Nodes={hw['conv_nodes']}, SRAM={hw['peak_sram_best_kb']}/{hw['peak_sram_worst_kb']}KB",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--div2k-dir", type=str, default="/home/jason/Project/SuperResolution/data/DIV2K")
    parser.add_argument("--flickr2k-dir", type=str, default="/home/jason/Project/SuperResolution/data/Flickr2K")
    parser.add_argument("--out-dir", type=str, default="/home/jason/Project/SuperResolution/runs")
    parser.add_argument("--iters", type=int, default=24000)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True
    t_pool = time.time()
    df2k_pool = build_df2k_ram_pool(args.div2k_dir, args.flickr2k_dir, crops_per_img=4, lr_crop_sz=160, scale=2)
    valid_ds = DIV2KValidDataset(args.div2k_dir, scale=2)
    print(f"[DF2K READY] Built RAM pool in {time.time() - t_pool:.1f}s", flush=True)

    # 1. Train Strong Teacher (C=32 x 8b) on DF2K for FAKD Distillation
    t_res = train_phase2_experiment(
        "p2_teacher_c32_b8", df2k_pool, valid_ds, args.out_dir,
        iters=20000, warmup_64_iters=4000, batch_size=args.batch_size,
        use_cutblur=True, use_ema=True, qat_iters=0,
    )
    teacher_ckpt = os.path.join(args.out_dir, "p2_teacher_c32_b8", "best_deployed.pt")

    # 2. QuickRepSR-C16 (Skip-free C=16 x 12L, ONLY 14 Conv nodes, Peak SRAM 563/707KB < 768KB!) + DF2K + CutBlur + EMA + Distill
    r1 = train_phase2_experiment(
        "p2_quickrepsr_c16_12L", df2k_pool, valid_ds, args.out_dir,
        iters=args.iters, warmup_64_iters=4000, batch_size=args.batch_size,
        use_cutblur=True, use_ema=True, teacher_ckpt=teacher_ckpt, qat_iters=2500,
    )

    # 3. Asymmetric C=12 x 5b ([3-3-3, 3-3-1, 3-3-1, 3-3-1, 3-3-3], 17 nodes, 269M MACs) + DF2K + CutBlur + EMA + Distill
    r2 = train_phase2_experiment(
        "p2_asym_c12_b5", df2k_pool, valid_ds, args.out_dir,
        iters=args.iters, warmup_64_iters=4000, batch_size=args.batch_size,
        use_cutblur=True, use_ema=True, teacher_ckpt=teacher_ckpt, qat_iters=2500,
    )

    # 4. C=12 x 5b (3-3-3) + DF2K + CutBlur + EMA + FAKD Distill (full Phase 2 ceiling!)
    r3 = train_phase2_experiment(
        "p2_c12_b5_df2k", df2k_pool, valid_ds, args.out_dir,
        iters=args.iters, warmup_64_iters=4000, batch_size=args.batch_size,
        use_cutblur=True, use_ema=True, teacher_ckpt=teacher_ckpt, qat_iters=2500,
    )

    with open(os.path.join(args.out_dir, "phase2_summary.json"), "w") as f:
        json.dump([t_res, r1, r2, r3], f, indent=2)
    print("\n[ALL PHASE 2 EXPERIMENTS COMPLETED]", flush=True)


if __name__ == "__main__":
    main()
