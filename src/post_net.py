import torch
import torch.nn as nn
import torch.nn.functional as F


class GlobalToneChain(nn.Module):
    """
    Reproduces Global Tone Chain from ref/1000014943.jpg:
      y -> Zero-DCE (gamma x2, curve_scale=1.5) -> clamp[0,1]
        -> luma_conv 1x1 (static Rec.601 BGR)
        -> sat mix: y_c = luma + sat * (y_c - luma)
        -> contrast pivot around 0.5 + clamp[0,1]
    Expects BGR tensor in [0, 1].
    """

    def __init__(self, curve_scale: float = 1.5, curve_iters: int = 2):
        super().__init__()
        self.curve_scale = curve_scale
        self.curve_iters = curve_iters

        # Static Rec.601 luma 1x1 conv (3 params, frozen; avoids ReduceSum degeneration on CNN3)
        self.luma_conv = nn.Conv2d(3, 1, kernel_size=1, bias=False)
        with torch.no_grad():
            # BGR order: [B=0.114, G=0.587, R=0.299]
            self.luma_conv.weight.copy_(torch.tensor([[[[0.114]], [[0.587]], [[0.299]]]]))
        for p in self.luma_conv.parameters():
            p.requires_grad = False

    def forward(
        self,
        x: torch.Tensor,
        gamma: float = 0.85,
        sat: float = 1.3,
        contrast: float = 1.0,
    ) -> torch.Tensor:
        y = x.clamp(0.0, 1.0)
        a = (1.0 - gamma) * self.curve_scale
        for _ in range(self.curve_iters):
            y = y + a * y * (1.0 - y)
        y = y.clamp(0.0, 1.0)

        # OptA_Algebraic (bit-exact collapse of sat mix + contrast pivot, -34.8% 256^2x3 I/O):
        # y0 = (c*s)*y + (c*(1-s)*luma + 0.5*(1-c))
        luma = self.luma_conv(y)
        k1 = contrast * sat
        k2 = contrast * (1.0 - sat)
        k3 = 0.5 * (1.0 - contrast)
        y = (k1 * y + (k2 * luma + k3)).clamp(0.0, 1.0)
        return y


class LocalGainHead(nn.Module):
    """
    Reproduces the 117-parameter Local Light-Up / Light-Down Head from
    ref/1000014943.jpg ~ 1000014945.jpg:
      - local_s: Conv 3x3 (stride=2 on 256^2 OR stride=1 on 128^2 fast variant), 3 -> 4 (112 params)
      - local_g: Conv 1x1, 4 -> 1 (5 params), no activation between local_s & local_g
      - gain = clamp(1 + local * h, gain_min, gain_max)
          * bidirectional light-up + light-down: gain_min=0.75, gain_max=1.70
          * light-up only (v3):                  gain_min=1.00, gain_max=2.00
      - v3 low-pass guardrail: Pad(replicate/edge, 2) + AvgPool2d(5, stride=1) @ 128^2
      - Resize 2x nearest -> 256^2 x 1
    Zero-initialized so local=0 or fresh init -> gain === 1.0 (exact identity).
    """

    def __init__(
        self,
        gain_min: float = 0.75,
        gain_max: float = 1.70,
        use_v3_smooth: bool = True,
        fast_128_input: bool = False,
        use_relu: bool = False,
    ):
        super().__init__()
        self.gain_min = gain_min
        self.gain_max = gain_max
        self.use_v3_smooth = use_v3_smooth
        self.fast_128_input = fast_128_input
        self.use_relu = use_relu

        stride = 1 if fast_128_input else 2
        self.local_s = nn.Conv2d(3, 4, kernel_size=3, stride=stride, padding=1, bias=True)
        self.local_g = nn.Conv2d(4, 1, kernel_size=1, stride=1, padding=0, bias=True)

        # Zero-init local_g so initial h == 0 -> gain == 1.0 (identity)
        nn.init.kaiming_normal_(self.local_s.weight, nonlinearity="relu" if use_relu else "linear")
        nn.init.zeros_(self.local_s.bias)
        nn.init.zeros_(self.local_g.weight)
        nn.init.zeros_(self.local_g.bias)

    def forward(
        self,
        y0: torch.Tensor,
        local_strength: torch.Tensor | float = 0.3,
        lr_128: torch.Tensor | None = None,
    ):
        src = lr_128 if (self.fast_128_input and lr_128 is not None) else y0
        f = self.local_s(src)
        if self.use_relu:
            f = F.relu(f, inplace=True)
        h = self.local_g(f)  # signed exposure shift map: h>0 brighten, h<0 darken

        if isinstance(local_strength, torch.Tensor):
            loc = local_strength.view(-1, 1, 1, 1)
        else:
            loc = local_strength

        gain_128 = (1.0 + loc * h).clamp(self.gain_min, self.gain_max)

        if self.use_v3_smooth:
            # CNN30-safe two-node guardrail: Pad(mode='edge') + AvgPool 5x5 (no dark border!)
            gain_128 = F.pad(gain_128, (2, 2, 2, 2), mode="replicate")
            gain_128 = F.avg_pool2d(gain_128, kernel_size=5, stride=1, padding=0)

        gain_256 = F.interpolate(gain_128, size=y0.shape[-2:], mode="nearest")
        out = (y0 * gain_256).clamp(0.0, 1.0)
        return out, gain_128, gain_256


class PostNet(nn.Module):
    """
    Full PostNet combining GlobalToneChain + LocalGainHead (124 params total including post_params[4]).
    """

    def __init__(
        self,
        gain_min: float = 0.75,
        gain_max: float = 1.70,
        use_v3_smooth: bool = True,
        fast_128_input: bool = False,
        tone_first: bool = True,
        use_relu: bool = False,
    ):
        super().__init__()
        self.tone_first = tone_first
        self.global_tone = GlobalToneChain()
        self.local_head = LocalGainHead(
            gain_min=gain_min,
            gain_max=gain_max,
            use_v3_smooth=use_v3_smooth,
            fast_128_input=fast_128_input,
            use_relu=use_relu,
        )

    def forward(
        self,
        sr_bgr: torch.Tensor,
        gamma: float = 0.85,
        sat: float = 1.3,
        contrast: float = 1.0,
        local_strength: torch.Tensor | float = 0.3,
        lr_128: torch.Tensor | None = None,
    ):
        if self.tone_first:
            y0 = self.global_tone(sr_bgr, gamma=gamma, sat=sat, contrast=contrast)
            out, g128, g256 = self.local_head(y0, local_strength=local_strength, lr_128=lr_128)
        else:
            y_lifted, g128, g256 = self.local_head(sr_bgr, local_strength=local_strength, lr_128=lr_128)
            out = self.global_tone(y_lifted, gamma=gamma, sat=sat, contrast=contrast)
        return out, g128, g256


# ==============================================================================
# Teacher Formula (Offline Distillation Only — ref/1000014944.jpg)
# ==============================================================================

def box_filter(x: torch.Tensor, r: int) -> torch.Tensor:
    k = 2 * r + 1
    x_pad = F.pad(x, (r, r, r, r), mode="replicate")
    return F.avg_pool2d(x_pad, kernel_size=k, stride=1, padding=0)


@torch.no_grad()
def guided_filter_gray(guide: torch.Tensor, src: torch.Tensor, r: int = 16, eps: float = 0.01) -> torch.Tensor:
    """
    Edge-preserving Guided Filter on single-channel illumination map (r=16, eps=0.01).
    """
    mean_i = box_filter(guide, r)
    mean_p = box_filter(src, r)
    corr_i = box_filter(guide * guide, r)
    corr_ip = box_filter(guide * src, r)

    var_i = (corr_i - mean_i * mean_i).clamp(min=0.0)
    cov_ip = corr_ip - mean_i * mean_p

    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    mean_a = box_filter(a, r)
    mean_b = box_filter(b, r)
    return (mean_a * guide + mean_b).clamp(0.0, 1.0)


@torch.no_grad()
def compute_teacher_local_gain(
    y0_bgr: torch.Tensor,
    local_strength: torch.Tensor | float,
    mode: str = "bidirectional",  # 'bidirectional' (0.75..1.70) or 'lightup_only' (1.0..2.0)
    guided_r: int = 16,
    guided_eps: float = 0.01,
    blur_r: int = 7,
):
    """
    Computes on-the-fly teacher gain map & target image matching ref/1000014944.jpg:
      1. Guided filter (r=16, eps=0.01) on luma -> smooth illumination map
      2. Teacher gain: clip((0.5 / illum)^local, gain_min, gain_max)
      3. v2 Rule 1 (平暗不拉): suppress gain toward 1.0 in flat very-dark regions
      4. v2 Rule 2 (逐像素防爆白 cap): gain <= 1.0 / max(RGB) (teacher-only!)
      5. v3 Low-pass blur (r=7) so gain contains only smooth illumination
    Returns: (target_bgr_256, teacher_gain_128)
    """
    y0 = y0_bgr.clamp(0.0, 1.0)
    luma = 0.114 * y0[:, 0:1] + 0.587 * y0[:, 1:2] + 0.299 * y0[:, 2:3]
    illum = guided_filter_gray(luma, luma, r=guided_r, eps=guided_eps)

    if isinstance(local_strength, torch.Tensor):
        loc = local_strength.view(-1, 1, 1, 1)
    else:
        loc = local_strength

    if mode == "bidirectional":
        g_min, g_max = 0.75, 1.70
        g = ((0.5 / illum.clamp(min=0.03)) ** loc).clamp(g_min, g_max)
    elif mode == "lightup_only":
        g_min, g_max = 1.00, 2.00
        g = ((0.5 / illum.clamp(min=0.03)) ** loc).clamp(g_min, g_max)
    elif mode == "v4_dark_hump":
        # v4: Stronger shadow lift up to 2.20x + highlight compression down to 0.75x
        #     + strong pure-black protection (illum < 0.025 stays near 1.0 so black borders don't turn gray!)
        g_min, g_max = 0.75, 2.20
        g = ((0.50 / illum.clamp(min=0.025)) ** (loc * 1.35)).clamp(g_min, g_max)
        # Smooth black-level gate: illum <= 0.012 -> 0 (no lift), illum >= 0.045 -> 1 (full lift)
        black_gate = ((illum - 0.012) / (0.045 - 0.012)).clamp(0.0, 1.0)
        g = torch.where(g > 1.0, 1.0 + (g - 1.0) * black_gate, g)
    else:
        raise ValueError(f"Unknown teacher mode: {mode}")

    # v2 Rule 1 (平暗不拉): flat (low gradient) & very dark pixels (bottom 5% / luma < 0.08) -> keep near 1.0
    gx = (luma[:, :, :, 1:] - luma[:, :, :, :-1]).abs()
    gy = (luma[:, :, 1:, :] - luma[:, :, :-1, :]).abs()
    grad = F.pad(gx, (0, 1, 0, 0)) + F.pad(gy, (0, 0, 0, 1))
    grad_smooth = box_filter(grad, r=3)
    flat_mask = (1.0 - (grad_smooth / 0.03).clamp(0.0, 1.0))  # 1 = flat, 0 = textured
    dark_mask = (1.0 - (illum / 0.08).clamp(0.0, 1.0))        # 1 = very dark
    suppress = (flat_mask * dark_mask).clamp(0.0, 1.0)
    # Only suppress lifting (>1.0) in flat dark areas
    g = torch.where(g > 1.0, 1.0 + (g - 1.0) * (1.0 - suppress), g)

    # v2 Rule 2 (逐像素防爆白 cap): <= 1.0 / max(BGR)
    max_rgb = y0.amax(dim=1, keepdim=True).clamp(min=1e-4)
    g = torch.minimum(g, 1.0 / max_rgb)

    # v3 Low-pass blur (r=7) so gain only carries illumination
    g = box_filter(g, r=blur_r).clamp(g_min, g_max)

    target_256 = (y0 * g).clamp(0.0, 1.0)
    g_128 = F.avg_pool2d(g, kernel_size=2, stride=2)
    return target_256, g_128
