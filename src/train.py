import os
import json
import time
import random
import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader

from models import build_model, MODEL_REGISTRY
from losses import CharbonnierLoss, DarkFreqEdgeLoss
from dataset import DIV2KTrainDataset, DIV2KValidDataset
from metrics import calc_psnr, calc_ssim_y, calc_dark_psnr, infer_tiled, profile_model_edge
from quant import QuantWrapper, calibrate_ptq


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_model(model, valid_loader, device, eval_tiled: bool = False):
    model.eval()
    psnrs, ssims, dark_psnrs = [], [], []
    tile0_psnrs, tile8_psnrs = [], []

    for lr, hr, _ in valid_loader:
        lr = lr.to(device, non_blocking=True)
        hr = hr.to(device, non_blocking=True)

        sr = model(lr)
        psnrs.append(calc_psnr(sr, hr, shave=2, y_only=True))
        ssims.append(calc_ssim_y(sr, hr, shave=2))
        dp = calc_dark_psnr(sr, hr, shave=2, thresh=0.25)
        if dp is not None:
            dark_psnrs.append(dp)

        if eval_tiled:
            sr_t0 = infer_tiled(model, lr, tile=128, overlap=0, scale=2)
            sr_t8 = infer_tiled(model, lr, tile=128, overlap=8, scale=2)
            tile0_psnrs.append(calc_psnr(sr_t0, hr, shave=2, y_only=True))
            tile8_psnrs.append(calc_psnr(sr_t8, hr, shave=2, y_only=True))

    res = {
        "y_psnr": float(np.mean(psnrs)),
        "y_ssim": float(np.mean(ssims)),
        "dark_psnr": float(np.mean(dark_psnrs)) if dark_psnrs else 0.0,
    }
    if eval_tiled:
        res["tile0_psnr"] = float(np.mean(tile0_psnrs))
        res["tile8_psnr"] = float(np.mean(tile8_psnrs))
        res["tile0_drop"] = res["y_psnr"] - res["tile0_psnr"]
    return res


def verify_folding(train_model, deployed_model, device) -> float:
    train_model.eval()
    deployed_model.eval()
    # Run exact FP32 check on CPU (avoids Ampere TF32 10-bit mantissa rounding)
    m1 = train_model.to("cpu")
    m2 = deployed_model.to("cpu")
    x = torch.randn(2, 3, 128, 128)
    with torch.no_grad():
        y1 = m1(x)
        y2 = m2(x)
        max_diff = (y1 - y2).abs().max().item()
    train_model.to(device)
    deployed_model.to(device)
    return max_diff


def run_single_experiment(
    exp_name: str,
    train_ds: DIV2KTrainDataset,
    valid_ds: DIV2KValidDataset,
    out_dir: str,
    iters: int = 15000,
    batch_size: int = 32,
    lr: float = 2e-3,
    seed: int = 42,
    use_freq_dark_loss: bool = False,
    qat_iters: int = 0,
    eval_every: int = 3000,
):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_dir = os.path.join(out_dir, exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
    )
    valid_loader = DataLoader(valid_ds, batch_size=1, shuffle=False, num_workers=2, pin_memory=True)

    model = build_model(exp_name).to(device)
    criterion = DarkFreqEdgeLoss().to(device) if use_freq_dark_loss else CharbonnierLoss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=iters, eta_min=1e-5)

    best_psnr = -1.0
    best_state = None
    t0 = time.time()
    step = 0

    print(f"\n{'='*70}")
    print(f"[START] {exp_name} | iters={iters} | bs={batch_size} | loss={'DarkFreqEdge' if use_freq_dark_loss else 'Charb'}")
    print(f"{'='*70}", flush=True)

    model.train()
    use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
    while step < iters:
        for lr_img, hr_img in train_loader:
            if step >= iters:
                break
            lr_img = lr_img.to(device, non_blocking=True)
            hr_img = hr_img.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                sr = model(lr_img)
                loss = criterion(sr, hr_img)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            step += 1

            if step % 1000 == 0 or step == iters:
                elapsed = time.time() - t0
                cur_lr = scheduler.get_last_lr()[0]
                print(
                    f"  [{exp_name}] step {step:5d}/{iters} | loss={loss.item():.5f} | lr={cur_lr:.2e} | {elapsed:.1f}s",
                    flush=True,
                )

            if step % eval_every == 0 or step == iters:
                val = evaluate_model(model, valid_loader, device, eval_tiled=False)
                print(
                    f"  --> VAL @ {step:5d}: Y-PSNR={val['y_psnr']:.3f} dB | Y-SSIM={val['y_ssim']:.4f} | Dark-PSNR={val['dark_psnr']:.3f} dB",
                    flush=True,
                )
                if val["y_psnr"] > best_psnr:
                    best_psnr = val["y_psnr"]
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.train()

    train_time = time.time() - t0
    model.load_state_dict(best_state)
    deployed = model.get_deployed_model().to(device)

    # 1. Verify RepConv + LayerScale folding equivalence
    fold_err = verify_folding(model, deployed, device)
    print(f"  [FOLD CHECK] max_abs_diff = {fold_err:.2e}", flush=True)
    assert fold_err < 1e-4, f"Folding mismatch too large: {fold_err}"

    # 2. Profile deployed model (params, MACs @ 128^2, Conv nodes, INT8 max fmap KB)
    hw = profile_model_edge(deployed, tile=128)

    # 3. Full FP32 + Tiled evaluation
    fp32_eval = evaluate_model(deployed, valid_loader, device, eval_tiled=True)

    # 4. Simulated INT8 PTQ evaluation
    qmodel = QuantWrapper(deployed, bits=8).to(device)
    calibrate_ptq(qmodel, train_loader, device, max_batches=30)
    ptq_eval = evaluate_model(qmodel, valid_loader, device, eval_tiled=False)

    # 5. Optional INT8 QAT fine-tuning
    qat_eval = None
    if qat_iters > 0:
        print(f"  [QAT] Fine-tuning {exp_name} for {qat_iters} iters...", flush=True)
        qmodel.train()
        qmodel.set_mode(observing=True, quant_enabled=True)
        q_opt = torch.optim.AdamW(qmodel.parameters(), lr=5e-5, weight_decay=1e-5)
        q_sched = torch.optim.lr_scheduler.CosineAnnealingLR(q_opt, T_max=qat_iters, eta_min=5e-6)
        q_step = 0
        while q_step < qat_iters:
            for lr_img, hr_img in train_loader:
                if q_step >= qat_iters:
                    break
                lr_img = lr_img.to(device, non_blocking=True)
                hr_img = hr_img.to(device, non_blocking=True)
                # Freeze observers for the last 20% of QAT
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
        print(
            f"  --> QAT RESULT: INT8 Y-PSNR={qat_eval['y_psnr']:.3f} dB (vs PTQ {ptq_eval['y_psnr']:.3f} dB) | Dark={qat_eval['dark_psnr']:.3f} dB",
            flush=True,
        )

    # Save deployed weights & metrics
    torch.save(deployed.state_dict(), os.path.join(exp_dir, "best_deployed.pt"))

    result = {
        "exp_name": exp_name,
        "iters": iters,
        "train_time_s": round(train_time, 1),
        "fold_max_err": fold_err,
        "hw": hw,
        "fp32": fp32_eval,
        "ptq_int8": ptq_eval,
        "ptq_drop": fp32_eval["y_psnr"] - ptq_eval["y_psnr"],
        "qat_int8": qat_eval,
    }
    with open(os.path.join(exp_dir, "metrics.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(
        f"[DONE] {exp_name} | FP32={fp32_eval['y_psnr']:.3f} dB (SSIM {fp32_eval['y_ssim']:.4f}, Dark {fp32_eval['dark_psnr']:.3f}) | "
        f"Tile0_drop={fp32_eval['tile0_drop']:.3f} dB | PTQ_INT8={ptq_eval['y_psnr']:.3f} dB (drop {result['ptq_drop']:.3f}) | "
        f"MACs={hw['macs_M']:.1f}M, Nodes={hw['conv_nodes']}, MaxFmap={hw['max_fmap_kb_int8']:.0f}KB",
        flush=True,
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", type=str, required=True, choices=list(MODEL_REGISTRY.keys()))
    parser.add_argument("--data-dir", type=str, default="/home/jason/Project/SuperResolution/data/DIV2K")
    parser.add_argument("--out-dir", type=str, default="/home/jason/Project/SuperResolution/runs")
    parser.add_argument("--iters", type=int, default=15000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freq-dark-loss", action="store_true")
    parser.add_argument("--qat-iters", type=int, default=0)
    args = parser.parse_args()

    train_ds = DIV2KTrainDataset(args.data_dir, lr_patch=128, scale=2, repeat=20, cache_ram=True)
    valid_ds = DIV2KValidDataset(args.data_dir, scale=2)
    run_single_experiment(
        exp_name=args.exp,
        train_ds=train_ds,
        valid_ds=valid_ds,
        out_dir=args.out_dir,
        iters=args.iters,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        use_freq_dark_loss=args.freq_dark_loss,
        qat_iters=args.qat_iters,
    )


if __name__ == "__main__":
    main()
