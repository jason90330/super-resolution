import os
import copy
import glob
import json
import math
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from models import build_model
from losses import CharbonnierLoss
from metrics import calc_psnr, calc_ssim_y, infer_tiled
from train import set_seed
from train_loss_ablation import build_fixed_degraded_val
from train_l8_deblur_denoise import apply_deblur_denoise_degradation
from dataset import load_bgr_uint8
from train_postnet_defog import DefogDataset, _load_bgr, _to_pil_rgb, save_row_strip
from train_postnet_defog_ms import MultiScaleAffineDefogHead


def grad_scale(x: torch.Tensor, scale: float) -> torch.Tensor:
    """LSQ (Esser et al., ICLR 2020) gradient scaling trick used in MQBench LearnableFakeQuantize."""
    y = x
    y_grad = x * scale
    return (y - y_grad).detach() + y_grad


def round_pass(x: torch.Tensor) -> torch.Tensor:
    return (torch.round(x) - x).detach() + x


class LSQWeightFakeQuant(nn.Module):
    """
    MQBench-style LearnableFakeQuantize for Conv2d weights:
      - Symmetric per-output-channel (ch_axis=0)
      - Supports 4-bit ([-7, 7]) or 8-bit ([-127, 127])
      - MSE grid-search initialization for optimal 4-bit clipping threshold (beats naive MinMax!)
    """

    def __init__(self, out_channels: int, bits: int = 4):
        super().__init__()
        self.bits = bits
        self.qmax = (1 << (bits - 1)) - 1  # 7 for int4, 127 for int8
        self.qmin = -self.qmax
        self.scale = nn.Parameter(torch.ones(out_channels, 1, 1, 1))
        self.register_buffer("inited", torch.tensor(0, dtype=torch.int32))

    @torch.no_grad()
    def init_from_weight_mse(self, w: torch.Tensor):
        # Per-channel MSE grid search over alpha in [0.55, 1.00] to clip extreme 4-bit outliers
        max_abs = w.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
        best_s = max_abs / self.qmax
        best_err = torch.full_like(best_s, float("inf"))
        for alpha in np.linspace(0.55, 1.00, 19):
            s = (max_abs * float(alpha)) / self.qmax
            wq = torch.clamp(torch.round(w / s), self.qmin, self.qmax) * s
            err = (w - wq).pow(2).mean(dim=(1, 2, 3), keepdim=True)
            better = err < best_err
            best_err = torch.where(better, err, best_err)
            best_s = torch.where(better, s, best_s)
        self.scale.data.copy_(best_s)
        self.inited.fill_(1)

    def forward(self, w: torch.Tensor) -> torch.Tensor:
        if self.inited.item() == 0:
            self.init_from_weight_mse(w)
        n_per_ch = w[0].numel()
        g = 1.0 / math.sqrt(max(1, n_per_ch * self.qmax))
        s = grad_scale(self.scale.abs().clamp(min=1e-6), g)
        w_q = torch.clamp(round_pass(w / s), self.qmin, self.qmax) * s
        return w_q


class LSQActFakeQuant(nn.Module):
    """
    MQBench-style LearnableFakeQuantize (LSQ+) + QDrop for activations:
      - Asymmetric per-tensor INT8 ([0, 255]) with learnable scale & beta (offset)
      - QDrop: randomly drops activation quantization with probability (1 - qdrop_prob) during early QAT
    """

    def __init__(self, bits: int = 8):
        super().__init__()
        self.bits = bits
        self.qmin = 0
        self.qmax = (1 << bits) - 1  # 255
        self.scale = nn.Parameter(torch.tensor(1.0 / 255.0))
        self.beta = nn.Parameter(torch.tensor(0.0))
        self.register_buffer("inited", torch.tensor(0, dtype=torch.int32))
        self.qdrop_prob = 1.0  # 1.0 = always quantize

    @torch.no_grad()
    def observe_init(self, x: torch.Tensor):
        xmin = x.detach().amin()
        xmax = x.detach().amax()
        s = ((xmax - xmin).clamp(min=1e-5)) / self.qmax
        if self.inited.item() == 0:
            self.scale.data.copy_(s)
            self.beta.data.copy_(xmin)
            self.inited.fill_(1)
        else:
            # Smooth EMA during calibration
            self.scale.data.mul_(0.9).add_(s * 0.1)
            self.beta.data.mul_(0.9).add_(xmin * 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.inited.item() == 0:
            self.observe_init(x)
        if self.training and self.qdrop_prob < 1.0:
            # Element-wise / tensor-wise QDrop (ICLR 2022, MQBench)
            if random.random() > self.qdrop_prob:
                return x
        g = 1.0 / math.sqrt(max(1, x.numel() * self.qmax))
        s = grad_scale(self.scale.abs().clamp(min=1e-6), g)
        b = grad_scale(self.beta, g)
        x_q = torch.clamp(round_pass((x - b) / s), self.qmin, self.qmax) * s + b
        return x_q


class MQBenchLSQConv2d(nn.Module):
    def __init__(self, conv: nn.Conv2d, w_bits: int = 4, a_bits: int = 8):
        super().__init__()
        self.in_channels = conv.in_channels
        self.out_channels = conv.out_channels
        self.kernel_size = conv.kernel_size
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups

        self.weight = nn.Parameter(conv.weight.detach().clone())
        self.bias = nn.Parameter(conv.bias.detach().clone()) if conv.bias is not None else None
        self.w_quant = LSQWeightFakeQuant(conv.out_channels, bits=w_bits)
        self.in_quant = LSQActFakeQuant(bits=a_bits)
        self.out_quant = LSQActFakeQuant(bits=a_bits)
        self.w_quant.init_from_weight_mse(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xq = self.in_quant(x)
        wq = self.w_quant(self.weight)
        out = F.conv2d(xq, wq, self.bias, self.stride, self.padding, self.dilation, self.groups)
        return self.out_quant(out)


def convert_to_mqbench_lsq(model: nn.Module, w_bits: int = 4, a_bits: int = 8, w8_layers: list[str] | None = None):
    m = copy.deepcopy(model)
    w8_set = set(w8_layers or [])

    def _replace(mod: nn.Module, prefix: str = ""):
        for name, child in list(mod.named_children()):
            full = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Conv2d):
                wb = 8 if full in w8_set else w_bits
                setattr(mod, name, MQBenchLSQConv2d(child, w_bits=wb, a_bits=a_bits))
            else:
                _replace(child, full)

    _replace(m)
    return m


def set_qdrop_prob(model: nn.Module, prob: float):
    for mod in model.modules():
        if isinstance(mod, LSQActFakeQuant):
            mod.qdrop_prob = prob


@torch.no_grad()
def calibrate_lsq_acts(model: nn.Module, calib_batches, device: torch.device):
    model.eval()
    for mod in model.modules():
        if isinstance(mod, LSQActFakeQuant):
            mod.inited.fill_(0)
    # Run 2 passes to let EMA initialize all activation scales cleanly
    for b in calib_batches:
        _ = model(b.to(device))


def sobel_edge_loss(pred, target, sx, sy):
    gx_p, gx_t = F.conv2d(pred, sx, padding=1, groups=3), F.conv2d(target, sx, padding=1, groups=3)
    gy_p, gy_t = F.conv2d(pred, sy, padding=1, groups=3), F.conv2d(target, sy, padding=1, groups=3)
    return 0.5 * (F.l1_loss(gx_p, gx_t) + F.l1_loss(gy_p, gy_t))


def eval_sr_val(model, val_items, device, overlap=8, max_images=20):
    model.eval()
    pc, sc, pd, sd = [], [], [], []
    with torch.no_grad():
        for _, lr_c, lr_d, hr in val_items[:max_images]:
            lr_ct = torch.from_numpy(lr_c).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            lr_dt = torch.from_numpy(lr_d).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            hr_t = torch.from_numpy(hr).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            oc = infer_tiled(model, lr_ct, tile=128, overlap=overlap, scale=2).clamp(0.0, 1.0)
            od = infer_tiled(model, lr_dt, tile=128, overlap=overlap, scale=2).clamp(0.0, 1.0)
            pc.append(calc_psnr(oc, hr_t, 4, True))
            sc.append(calc_ssim_y(oc, hr_t, 4))
            pd.append(calc_psnr(od, hr_t, 4, True))
            sd.append(calc_ssim_y(od, hr_t, 4))
    return {
        "clean_psnr": round(float(np.mean(pc)), 2),
        "clean_ssim": round(float(np.mean(sc)), 4),
        "deg_psnr": round(float(np.mean(pd)), 2),
        "deg_ssim": round(float(np.mean(sd)), 4),
    }


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_vis = "/home/jason/Project/SuperResolution/comparisons/quark_w4a8"
    os.makedirs(out_vis, exist_ok=True)

    # ==================== PART 1: L8 SR with MQBench-style LSQ + QDrop ====================
    print("\n=== MQBench-LSQ + QDrop (8a4w per-channel) on L8 SR ===", flush=True)
    fp32_sr = build_model("exp0_baseline").to(device)
    fp32_sr.load_state_dict(torch.load("/home/jason/Project/SuperResolution/runs/L8_deblur_denoise_sharp/best_deployed.pt", map_location=device, weights_only=True))
    fp32_sr.eval()

    div2k_lr_paths = sorted(glob.glob("/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_train_LR_bicubic/X2/*.png"))
    div2k_hr_paths = sorted(glob.glob("/home/jason/Project/SuperResolution/data/DIV2K/DIV2K_train_HR/*.png"))
    rng = random.Random(42)
    patches = []
    for idx in range(0, min(len(div2k_lr_paths), 640), 2):
        lr_img = load_bgr_uint8(div2k_lr_paths[idx])
        hr_img = load_bgr_uint8(div2k_hr_paths[idx])
        lh, lw = lr_img.shape[:2]
        y, x = rng.randint(0, max(0, lh - 128)), rng.randint(0, max(0, lw - 128))
        lr_c = lr_img[y : y + 128, x : x + 128]
        hr_c = hr_img[y * 2 : (y + 128) * 2, x * 2 : (x + 128) * 2]
        if idx % 3 != 0:
            lr_c = apply_deblur_denoise_degradation(lr_c, hr_c, rng=rng)
        patches.append(torch.from_numpy(np.ascontiguousarray(lr_c)).permute(2, 0, 1).float().div_(255.0))

    calib_batches = [torch.stack(patches[i : i + 8], dim=0) for i in range(0, 64, 8)]
    qat_loader = DataLoader(TensorDataset(torch.stack(patches, dim=0)), batch_size=16, shuffle=True, drop_last=True)
    val_items = build_fixed_degraded_val("/home/jason/Project/SuperResolution/data/DIV2K", scale=2)

    def run_lsq_sr(w8_layers, tag, iters=3000):
        qm = convert_to_mqbench_lsq(fp32_sr, w_bits=4, a_bits=8, w8_layers=w8_layers).to(device)
        calibrate_lsq_acts(qm, calib_batches, device)
        ptq_m = eval_sr_val(qm, val_items, device, overlap=8, max_images=20)
        print(f"  [{tag} MSE-PTQ] Clean={ptq_m['clean_psnr']:.2f}dB/{ptq_m['clean_ssim']:.4f} | Deg={ptq_m['deg_psnr']:.2f}dB/{ptq_m['deg_ssim']:.4f}", flush=True)

        qm.train()
        charb = CharbonnierLoss(eps=1e-3).to(device)
        sx = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]], device=device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
        sy = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]], device=device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)

        # Separate LR for weights vs LSQ scales (standard MQBench best practice)
        scale_params = [p for n, p in qm.named_parameters() if "scale" in n or "beta" in n]
        weight_params = [p for n, p in qm.named_parameters() if not ("scale" in n or "beta" in n)]
        opt = torch.optim.AdamW([{"params": weight_params, "lr": 3e-4}, {"params": scale_params, "lr": 1e-4}], weight_decay=1e-5)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=5e-6)

        set_qdrop_prob(qm, 0.7)  # QDrop during first half
        t0 = time.time()
        it = 0
        while it < iters:
            for (lr_b,) in qat_loader:
                it += 1
                if it == iters // 2:
                    set_qdrop_prob(qm, 1.0)  # Full quantization for second half
                lr_b = lr_b.to(device, non_blocking=True)
                if random.random() < 0.5:
                    lr_b = torch.flip(lr_b, dims=[3])
                if random.random() < 0.5:
                    lr_b = torch.flip(lr_b, dims=[2])
                with torch.no_grad():
                    teacher = fp32_sr(lr_b).clamp(0.0, 1.0)
                opt.zero_grad(set_to_none=True)
                out = qm(lr_b)
                loss = charb(out, teacher) + 0.15 * sobel_edge_loss(out, teacher, sx, sy)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(qm.parameters(), 1.0)
                opt.step()
                sch.step()
                if it % 1000 == 0 or it == iters:
                    print(f"  [{tag} LSQ-QAT] iter {it:4d}/{iters} | loss={loss.item():.4f} | {time.time()-t0:.1f}s", flush=True)
                if it >= iters:
                    break
        qm.eval()
        qat_m = eval_sr_val(qm, val_items, device, overlap=8, max_images=20)
        print(f"  [{tag} LSQ-QAT] Clean={qat_m['clean_psnr']:.2f}dB/{qat_m['clean_ssim']:.4f} | Deg={qat_m['deg_psnr']:.2f}dB/{qat_m['deg_ssim']:.4f}", flush=True)
        return qm, ptq_m, qat_m

    qm_all, ptq_all, qat_all = run_lsq_sr(None, "MQBench-LSQ All-W4A8", iters=3000)
    qm_mix, ptq_mix, qat_mix = run_lsq_sr(["conv_near", "fusion.0", "fusion.1"], "MQBench-LSQ W4A8+W8IO", iters=3000)

    os.makedirs("/home/jason/Project/SuperResolution/runs/mqbench_lsq_w4a8_l8_sr", exist_ok=True)
    torch.save(qm_all.state_dict(), "/home/jason/Project/SuperResolution/runs/mqbench_lsq_w4a8_l8_sr/all_w4a8_lsq.pt")
    torch.save(qm_mix.state_dict(), "/home/jason/Project/SuperResolution/runs/mqbench_lsq_w4a8_l8_sr/w4a8_w8io_lsq.pt")

    # Save 3 representative visual strips comparing FP32 vs MQBench-LSQ All-W4A8 vs MQBench-LSQ W4A8+W8IO
    for si in [0, 7, 15]:
        stem, lr_c, lr_d, hr = val_items[si]
        lr_dt = torch.from_numpy(lr_d).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        hr_t = torch.from_numpy(hr).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
        with torch.no_grad():
            o_fp = infer_tiled(fp32_sr, lr_dt, tile=128, overlap=8, scale=2).clamp(0.0, 1.0)
            o_all = infer_tiled(qm_all, lr_dt, tile=128, overlap=8, scale=2).clamp(0.0, 1.0)
            o_mix = infer_tiled(qm_mix, lr_dt, tile=128, overlap=8, scale=2).clamp(0.0, 1.0)
        h, w = hr_t.shape[2], hr_t.shape[3]
        y0 = min(max(0, (h // 512) * 256 - 256), h - 512)
        x0 = min(max(0, (w // 512) * 256 - 256), w - 512)
        sl = (slice(None), slice(None), slice(y0, y0 + 512), slice(x0, x0 + 512))
        save_row_strip(
            [
                (f"1. FP32 ({calc_psnr(o_fp, hr_t, 4, True):.2f}dB)", _to_pil_rgb(o_fp[sl])),
                (f"2. MQBench-LSQ All-W4A8 ({calc_psnr(o_all, hr_t, 4, True):.2f}dB)", _to_pil_rgb(o_all[sl])),
                (f"3. MQBench-LSQ W4A8+W8IO ({calc_psnr(o_mix, hr_t, 4, True):.2f}dB)", _to_pil_rgb(o_mix[sl])),
                ("4. Clean GT", _to_pil_rgb(hr_t[sl])),
            ],
            os.path.join(out_vis, f"mqbench_lsq_sr_{stem}_compare.png"),
        )

    # ==================== PART 2: PostNet v5-MS with MQBench-LSQ ====================
    print("\n=== MQBench-LSQ + QDrop (8a4w per-channel) on PostNet v5-MS ===", flush=True)
    fp32_defog = MultiScaleAffineDefogHead().to(device)
    fp32_defog.load_state_dict(torch.load("/home/jason/Project/SuperResolution/runs/postnet_v5_ms_defog/best_defog_ms_head.pt", map_location=device, weights_only=True))
    fp32_defog.eval()

    root_defog = "/home/jason/Project/SuperResolution/data/Defog_Synth"
    ds_defog = DefogDataset(os.path.join(root_defog, "train", "hazy"), os.path.join(root_defog, "train", "clean"), patch=256, repeat=6)
    calib_defog_b = [torch.stack([ds_defog[i][0] for i in range(j, j + 8)], dim=0) for j in range(0, 64, 8)]
    qat_defog_loader = DataLoader(ds_defog, batch_size=16, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    qd_lsq = convert_to_mqbench_lsq(fp32_defog, w_bits=4, a_bits=8, w8_layers=None).to(device)
    # Calibrate
    qd_lsq.eval()
    with torch.no_grad():
        for b in calib_defog_b:
            _ = qd_lsq(b.to(device), strength=1.0)

    qd_lsq.train()
    charb = CharbonnierLoss(eps=1e-3).to(device)
    sp = [p for n, p in qd_lsq.named_parameters() if "scale" in n or "beta" in n]
    wp = [p for n, p in qd_lsq.named_parameters() if not ("scale" in n or "beta" in n)]
    opt = torch.optim.AdamW([{"params": wp, "lr": 4e-4}, {"params": sp, "lr": 1e-4}], weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=3000, eta_min=5e-6)
    set_qdrop_prob(qd_lsq, 0.7)
    t0 = time.time()
    it = 0
    while it < 3000:
        for hz, cl in qat_defog_loader:
            it += 1
            if it == 1500:
                set_qdrop_prob(qd_lsq, 1.0)
            hz, cl = hz.to(device, non_blocking=True), cl.to(device, non_blocking=True)
            with torch.no_grad():
                fp_o, _, _ = fp32_defog(hz, strength=1.0)
            opt.zero_grad(set_to_none=True)
            q_o, _, _ = qd_lsq(hz, strength=1.0)
            loss = charb(q_o, cl) + 0.5 * charb(q_o, fp_o)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(qd_lsq.parameters(), 1.0)
            opt.step()
            sch.step()
            if it % 1000 == 0 or it == 3000:
                print(f"  [Defog MQBench-LSQ All-W4A8] iter {it:4d}/3000 | loss={loss.item():.4f} | {time.time()-t0:.1f}s", flush=True)
            if it >= 3000:
                break
    qd_lsq.eval()

    cats = ["day_fog", "night_mist", "battle_smoke", "clear"]
    val_hazy_paths = sorted(glob.glob(os.path.join(root_defog, "val", "hazy", "*.png")))
    dstats = {c: {"psnr": [], "ssim": []} for c in cats}
    with torch.no_grad():
        for hp in val_hazy_paths:
            fn = os.path.basename(hp)
            cat = next(c for c in cats if c in fn)
            cp = os.path.join(root_defog, "val", "clean", fn)
            hz_t = torch.from_numpy(_load_bgr(hp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            cl_t = torch.from_numpy(_load_bgr(cp)).permute(2, 0, 1).unsqueeze(0).float().div_(255.0).to(device)
            o, _, _ = qd_lsq(hz_t, strength=1.0)
            dstats[cat]["psnr"].append(calc_psnr(o, cl_t, 2, True))
            dstats[cat]["ssim"].append(calc_ssim_y(o, cl_t, 2))
    defog_lsq = {c: {"psnr": round(float(np.mean(dstats[c]["psnr"])), 2), "ssim": round(float(np.mean(dstats[c]["ssim"])), 4)} for c in cats}
    print("[Defog MQBench-LSQ All-W4A8 100-Val]", json.dumps(defog_lsq, indent=2), flush=True)

    summary = {
        "l8_sr": {
            "mqbench_lsq_all_w4a8_ptq": ptq_all,
            "mqbench_lsq_all_w4a8_qat": qat_all,
            "mqbench_lsq_w4a8_w8io_ptq": ptq_mix,
            "mqbench_lsq_w4a8_w8io_qat": qat_mix,
        },
        "postnet_v5_ms": {"mqbench_lsq_all_w4a8_qat": defog_lsq},
    }
    with open(os.path.join(out_vis, "metrics_mqbench_lsq_w4a8.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n[MQBENCH-LSQ ALL DONE]", flush=True)


if __name__ == "__main__":
    main()
