import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def bgr_to_y(img: torch.Tensor) -> torch.Tensor:
    """
    Standard BT.601 Y channel in [0, 255] range (matching MATLAB rgb2ycbcr).
    Input img: (B, 3, H, W) BGR in [0, 1].
    """
    b = img[:, 0:1] * 255.0
    g = img[:, 1:2] * 255.0
    r = img[:, 2:3] * 255.0
    y = 16.0 + (65.481 * r + 128.553 * g + 24.966 * b) / 255.0
    return y


def calc_psnr(pred: torch.Tensor, target: torch.Tensor, shave: int = 2, y_only: bool = True) -> float:
    pred = pred.clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)
    if shave > 0:
        pred = pred[:, :, shave:-shave, shave:-shave]
        target = target[:, :, shave:-shave, shave:-shave]
    if y_only:
        p = bgr_to_y(pred)
        t = bgr_to_y(target)
        mse = ((p - t) ** 2).mean().item()
        max_val = 255.0
    else:
        mse = ((pred - target) ** 2).mean().item()
        max_val = 1.0
    if mse < 1e-12:
        return 100.0
    return 10.0 * math.log10((max_val * max_val) / mse)


def calc_ssim_y(pred: torch.Tensor, target: torch.Tensor, shave: int = 2) -> float:
    pred = pred.clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)
    if shave > 0:
        pred = pred[:, :, shave:-shave, shave:-shave]
        target = target[:, :, shave:-shave, shave:-shave]
    p = bgr_to_y(pred)
    t = bgr_to_y(target)

    # 11x11 Gaussian window, sigma=1.5
    coords = torch.arange(11, dtype=p.dtype, device=p.device) - 5.0
    g = torch.exp(-(coords ** 2) / (2.0 * 1.5 * 1.5))
    g = g / g.sum()
    win = (g[:, None] * g[None, :]).view(1, 1, 11, 11)

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu1 = F.conv2d(p, win)
    mu2 = F.conv2d(t, win)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(p * p, win) - mu1_sq
    sigma2_sq = F.conv2d(t * t, win) - mu2_sq
    sigma12 = F.conv2d(p * t, win) - mu1_mu2

    ssim_map = ((2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    return ssim_map.mean().item()


def calc_dark_psnr(pred: torch.Tensor, target: torch.Tensor, shave: int = 2, thresh: float = 0.25):
    """
    PSNR specifically on dark pixels (luma < thresh), simulating post_net 2x dark lift.
    Returns None if image has < 256 dark pixels.
    """
    pred = pred.clamp(0.0, 1.0)
    target = target.clamp(0.0, 1.0)
    if shave > 0:
        pred = pred[:, :, shave:-shave, shave:-shave]
        target = target[:, :, shave:-shave, shave:-shave]
    luma = 0.114 * target[:, 0:1] + 0.587 * target[:, 1:2] + 0.299 * target[:, 2:3]
    mask = (luma < thresh).expand_as(target)
    if mask.sum().item() < 256:
        return None
    mse = ((pred[mask] - target[mask]) ** 2).mean().item()
    if mse < 1e-12:
        return 100.0
    return 10.0 * math.log10(1.0 / mse)


@torch.no_grad()
def infer_tiled(model: nn.Module, lr: torch.Tensor, tile: int = 128, overlap: int = 0, scale: int = 2) -> torch.Tensor:
    """
    Tile-based inference matching edge NPU 128x128 tile deployment.
    """
    b, c, h, w = lr.shape
    out = torch.zeros((b, c, h * scale, w * scale), dtype=lr.dtype, device=lr.device)
    step = tile - 2 * overlap
    assert step > 0

    for y0 in range(0, h, step):
        for x0 in range(0, w, step):
            # Desired output region in LR coords: [y0, min(y0+step, h))
            y1 = min(y0 + step, h)
            x1 = min(x0 + step, w)

            # Input tile with overlap, clamped to image bounds
            iy0 = max(0, y0 - overlap)
            ix0 = max(0, x0 - overlap)
            iy1 = min(h, y1 + overlap)
            ix1 = min(w, x1 + overlap)

            patch = lr[:, :, iy0:iy1, ix0:ix1]
            sr_patch = model(patch)

            # Crop valid region
            cy0 = (y0 - iy0) * scale
            cx0 = (x0 - ix0) * scale
            cy1 = cy0 + (y1 - y0) * scale
            cx1 = cx0 + (x1 - x0) * scale

            out[:, :, y0 * scale : y1 * scale, x0 * scale : x1 * scale] = sr_patch[:, :, cy0:cy1, cx0:cx1]
    return out


@torch.no_grad()
def profile_model_edge(model: nn.Module, tile: int = 128):
    """
    Compute exact Conv MACs, parameter count, Conv node count, and EXACT Peak Live SRAM (KB)
    under the hardware rule:
      SRAM_live = sum(live branch buffers) + layer_in + layer_out + layer_params (INT8 weight + INT32 bias)
    Reports both:
      - peak_sram_best_kb: deep-branch-first schedule (only INPUT 48KB kept alive during backbone)
      - peak_sram_worst_kb: near-branch-first schedule (near_out 192KB kept alive during backbone)
    """
    model.eval()
    device = next(model.parameters()).device
    x = torch.zeros(1, 3, tile, tile, device=device)

    total_macs = 0
    conv_nodes = 0
    max_single_fmap_kb = 0.0

    hooks = []

    def conv_hook(mod, inp, out):
        nonlocal total_macs, conv_nodes, max_single_fmap_kb
        conv_nodes += 1
        _, oc, oh, ow = out.shape
        ic = mod.in_channels
        kh, kw = mod.kernel_size
        groups = mod.groups
        macs = oh * ow * oc * (ic // groups) * kh * kw
        total_macs += macs
        fmap_kb = (oc * oh * ow) / 1024.0  # INT8 = 1 byte
        if fmap_kb > max_single_fmap_kb:
            max_single_fmap_kb = fmap_kb

    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            hooks.append(m.register_forward_hook(conv_hook))

    _ = model(x)
    for h in hooks:
        h.remove()

    # Exact liveness SRAM calculation for EdgeSRNet & QuickRepSRNet
    c = getattr(model, "channels", 8)
    s2d = getattr(model, "s2d", False)
    skip_free = getattr(model, "skip_free", False)
    kb_per_ch = ((tile // 2) ** 2) / 1024.0 if s2d else (tile ** 2) / 1024.0
    input_kb = (3 * tile * tile) / 1024.0          # 48 KB
    near_out_kb = (12 * tile * tile) / 1024.0      # 192 KB
    block_param_kb = (c * c * 9 + c * 4) / 1024.0  # INT8 weight + INT32 bias
    fusion_out_c = 48 if s2d else 12
    fusion_param_kb = (c * fusion_out_c * 9 + fusion_out_c * 4) / 1024.0

    # Peak inside backbone:
    #   - Skip-free QuickRepSR: 2 buffers (layer_in + layer_out) + layer_params
    #   - Residual SPABV2:      3 buffers (base + f1 + f2) + layer_params
    n_live_bufs = 2.0 if skip_free else 3.0
    backbone_buf_kb = n_live_bufs * c * kb_per_ch + block_param_kb
    fusion_step_kb = c * kb_per_ch + near_out_kb + fusion_param_kb
    conv_near_step_kb = input_kb + near_out_kb + near_out_kb + (12 * 9 + 12 * 4) / 1024.0  # 432 KB

    peak_best = max(input_kb + backbone_buf_kb, input_kb + fusion_step_kb, conv_near_step_kb)
    peak_worst = max(near_out_kb + backbone_buf_kb, near_out_kb + fusion_step_kb, conv_near_step_kb)

    params = sum(p.numel() for p in model.parameters())
    return {
        "params": params,
        "macs_M": total_macs / 1e6,
        "conv_nodes": conv_nodes,
        "max_fmap_kb_int8": max_single_fmap_kb,
        "peak_sram_best_kb": round(peak_best, 1),
        "peak_sram_worst_kb": round(peak_worst, 1),
    }
