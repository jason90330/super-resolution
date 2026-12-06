import os
import json
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import pyiqa

from models import build_model
from losses import CharbonnierLoss, VGGPerceptualLoss
from train import set_seed
from train_phase2 import ModelEMA
from train_loss_ablation import SharedDIV2KPool
from train_aa_specialist import AntiAliasingLoss, AASpecialistDataset, eval_aa_val
from eval_nriqa import NRIQAScorer, eval_sniper_elite_nriqa
from eval_l7_aa import eval_point_and_clean


def train_variant(
    name: str,
    loss_mode: str,
    ds: AASpecialistDataset,
    vgg_loss: VGGPerceptualLoss,
    clipiqa_loss,
    device: torch.device,
    iters: int = 6000,
    batch_size: int = 16,
):
    out_dir = f"/home/jason/Project/SuperResolution/runs/{name}"
    os.makedirs(out_dir, exist_ok=True)
    set_seed(42)

    model = build_model("exp0_baseline").to(device)
    model.load_state_dict(
        torch.load("/home/jason/Project/SuperResolution/runs/exp0_baseline/best_deployed.pt", map_location=device, weights_only=True)
    )
    ema = ModelEMA(model, decay=0.999)

    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    if loss_mode == "charb":
        crit = CharbonnierLoss(eps=1e-3).to(device)
    elif loss_mode == "edge_w":
        crit = AntiAliasingLoss(eps=1e-3, edge_boost=2.5, grad_w=0.0, lap_w=0.0).to(device)
    else:
        crit = AntiAliasingLoss(eps=1e-3, edge_boost=2.5, grad_w=0.12, lap_w=0.08).to(device)

    use_percep = loss_mode == "percep_clip"

    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=1e-5)

    val_root = "/home/jason/Project/SuperResolution/data/AA_Synth/val"
    print(f"\n{'='*68}\n[START {name}] mode={loss_mode} | iters={iters}\n{'='*68}", flush=True)
    t0 = time.time()
    it = 0
    model.train()
    while it < iters:
        for lr, tg in loader:
            it += 1
            lr, tg = lr.to(device, non_blocking=True), tg.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            pred = model(lr)
            loss = crit(pred, tg)
            if use_percep:
                pred_c = pred.clamp(0.0, 1.0)
                loss = loss + 0.05 * vgg_loss(pred_c, tg)
                if it % 2 == 0:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        cscore = clipiqa_loss(pred_c[:, [2, 1, 0]]).mean()
                    loss = loss + 0.04 * (1.0 - cscore.float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            ema.update(model)

            if it % 2000 == 0 or it == iters:
                vp, vs, ve = eval_aa_val(ema.ema, val_root, device)
                print(
                    f"  [{name}] iter {it:5d}/{iters} | loss={loss.item():.4f} | "
                    f"AA_Val={vp:.2f}dB (SSIM {vs:.4f}, Edge {ve:.2f}dB) | {time.time()-t0:.1f}s",
                    flush=True,
                )
                model.train()
            if it >= iters:
                break

    ckpt = os.path.join(out_dir, "best_deployed.pt")
    torch.save(ema.ema.state_dict(), ckpt)
    return ckpt, round(time.time() - t0, 1)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pool = SharedDIV2KPool("/home/jason/Project/SuperResolution/data/DIV2K", "/home/jason/Project/SuperResolution/data/DIV2K_HR_Refined", scale=2)
    ds = AASpecialistDataset(pool, "/home/jason/Project/SuperResolution/data/AA_Synth/train", lr_patch=128, scale=2, length=20000)

    vgg_loss = VGGPerceptualLoss().to(device)
    clipiqa_loss = pyiqa.create_metric("clipiqa+", device=device, as_loss=True)

    variants = [
        ("L7a_charb_only", "charb"),
        ("L7b_edge_weighted", "edge_w"),
        ("L7c_grad_lap", "grad_lap"),
        ("L7d_percep_clip", "percep_clip"),
    ]
    ckpts = {}
    times = {}
    for name, mode in variants:
        ckpt, dt = train_variant(name, mode, ds, vgg_loss, clipiqa_loss, device, iters=6000, batch_size=16)
        ckpts[name] = ckpt
        times[name] = dt

    # Free training loss modules before eval
    del vgg_loss, clipiqa_loss
    torch.cuda.empty_cache()

    print("\n" + "=" * 68 + "\n[EVALUATING L7a ~ L7d ON AA_Synth + Urban100 + Sniper Elite 5]\n" + "=" * 68, flush=True)
    scorer = NRIQAScorer(device)
    models = {}
    for name, path in ckpts.items():
        m = build_model("exp0_baseline").to(device)
        m.load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=True)
        m.eval()
        models[name] = m

    val_root = "/home/jason/Project/SuperResolution/data/AA_Synth/val"
    aa_res = {}
    print("\n=== AA_Synth Val (20 1-spp aliased scenes) ===", flush=True)
    for name, m in models.items():
        p, s, e = eval_aa_val(m, val_root, device)
        aa_res[name] = {"psnr": round(p, 3), "ssim": round(s, 4), "edge_psnr": round(e, 3), "train_sec": times[name]}
        print(f"  {name:18s} | Y-PSNR={p:6.3f} dB | Y-SSIM={s:.4f} | Edge-PSNR={e:6.3f} dB", flush=True)

    bench_root = "/home/jason/Project/SuperResolution/data/benchmarks"
    u100 = eval_point_and_clean(
        "Urban100",
        os.path.join(bench_root, "Urban100/Urban100_LR_x2"),
        os.path.join(bench_root, "Urban100/Urban100_HR"),
        models,
        scorer,
        device,
    )
    se5 = eval_sniper_elite_nriqa(models, scorer, device)

    out_path = "/home/jason/Project/SuperResolution/comparisons/exp0_loss_ablation/L7_aa_visuals/ablation_L7a_L7d.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"AA_Synth_Val": aa_res, "Urban100": u100, "SniperElite5": se5}, f, indent=2)
    print(f"\n[DONE] Saved L7a-L7d ablation results -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
