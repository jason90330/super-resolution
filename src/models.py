import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def make_act(act_name: str) -> nn.Module:
    if act_name == "relu":
        return nn.ReLU(inplace=True)
    elif act_name == "lrelu":
        return nn.LeakyReLU(negative_slope=0.1, inplace=True)
    elif act_name == "prelu":
        return nn.PReLU()
    else:
        raise ValueError(f"Unknown activation: {act_name}")


class RepConv3x3(nn.Module):
    """
    Training-time over-parameterized Edge-oriented RepConv (ECB + linear expand),
    mathematically 100% equivalent to a single Conv2d(in_c, out_c, 3, padding=1)
    even on image borders (because intermediate 1x1 branches have bias=False).
    """

    def __init__(self, in_c: int, out_c: int, expand_ratio: int = 2, use_ecb: bool = True):
        super().__init__()
        self.in_c = in_c
        self.out_c = out_c
        self.use_ecb = use_ecb
        self.has_id = (in_c == out_c)

        # Branch 1: standard 3x3
        self.conv3x3 = nn.Conv2d(in_c, out_c, 3, padding=1, bias=True)

        # Branch 2: 1x1
        self.conv1x1 = nn.Conv2d(in_c, out_c, 1, padding=0, bias=True)

        # Branch 3: identity with learnable per-channel scale (if in_c == out_c)
        if self.has_id:
            self.id_scale = nn.Parameter(torch.full((out_c,), 0.1))

        # Branch 4: linear expand 1x1 (bias=False) -> 3x3 (bias=True)
        mid_c = max(in_c, out_c) * expand_ratio
        self.exp_1x1 = nn.Conv2d(in_c, mid_c, 1, padding=0, bias=False)
        self.exp_3x3 = nn.Conv2d(mid_c, out_c, 3, padding=1, bias=True)

        # Branch 5: ECB Sobel-X, Sobel-Y, Laplacian (1x1 bias=False -> fixed DW 3x3)
        if self.use_ecb:
            self.ecb_sx_1x1 = nn.Conv2d(in_c, out_c, 1, padding=0, bias=False)
            self.ecb_sy_1x1 = nn.Conv2d(in_c, out_c, 1, padding=0, bias=False)
            self.ecb_lap_1x1 = nn.Conv2d(in_c, out_c, 1, padding=0, bias=False)

            sx = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]]) * 0.25
            sy = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]]) * 0.25
            lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]) * 0.25

            self.register_buffer("k_sx", sx.view(1, 1, 3, 3).repeat(out_c, 1, 1, 1))
            self.register_buffer("k_sy", sy.view(1, 1, 3, 3).repeat(out_c, 1, 1, 1))
            self.register_buffer("k_lap", lap.view(1, 1, 3, 3).repeat(out_c, 1, 1, 1))

            self.sx_scale = nn.Parameter(torch.full((out_c,), 0.1))
            self.sy_scale = nn.Parameter(torch.full((out_c,), 0.1))
            self.lap_scale = nn.Parameter(torch.full((out_c,), 0.1))

    def compute_equivalent_kernel_bias(self):
        """
        Differentiable weight-space folding of all 6 linear branches into a single (out, in, 3, 3) kernel.
        100% mathematically and gradient-wise identical to running 6 separate conv2d ops on x,
        while being ~7x faster on GPU!
        """
        # 1. standard 3x3
        w = self.conv3x3.weight
        b = self.conv3x3.bias

        # 2. 1x1 -> pad to 3x3
        w = w + F.pad(self.conv1x1.weight, [1, 1, 1, 1])
        b = b + self.conv1x1.bias

        # 3. identity
        if self.has_id:
            id_w = torch.zeros_like(w)
            idx = torch.arange(self.out_c, device=w.device)
            id_w[idx, idx, 1, 1] = self.id_scale
            w = w + id_w

        # 4. linear expand: W2(out, mid, 3, 3) @ W1(mid, in, 1, 1) -> (out, in, 3, 3)
        w1 = self.exp_1x1.weight.squeeze(-1).squeeze(-1)  # (mid, in)
        w2 = self.exp_3x3.weight  # (out, mid, 3, 3)
        w = w + torch.einsum("omhw,mi->oihw", w2, w1)
        b = b + self.exp_3x3.bias

        # 5. ECB branches: DW_fixed(out, 1, 3, 3) * scale(out) @ W1x1(out, in)
        if self.use_ecb:
            for conv1x1, k_fixed, scale in [
                (self.ecb_sx_1x1, self.k_sx, self.sx_scale),
                (self.ecb_sy_1x1, self.k_sy, self.sy_scale),
                (self.ecb_lap_1x1, self.k_lap, self.lap_scale),
            ]:
                w1e = conv1x1.weight.squeeze(-1).squeeze(-1)  # (out, in)
                kf = k_fixed[:, 0, :, :] * scale.view(-1, 1, 1)  # (out, 3, 3)
                w = w + torch.einsum("oi,ohw->oihw", w1e, kf)

        return w, b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w, b = self.compute_equivalent_kernel_bias()
        return F.conv2d(x, w, b, padding=1)

    @torch.no_grad()
    def get_equivalent_kernel_bias(self):
        w, b = self.compute_equivalent_kernel_bias()
        return w.detach().clone(), b.detach().clone()

    @torch.no_grad()
    def fold(self) -> nn.Conv2d:
        w, b = self.get_equivalent_kernel_bias()
        conv = nn.Conv2d(self.in_c, self.out_c, 3, padding=1, bias=True).to(w.device, w.dtype)
        conv.weight.copy_(w)
        conv.bias.copy_(b)
        return conv


class RepConv1x1(nn.Module):
    """
    Training-time over-parameterized 1x1 Conv (1x1 + identity + linear expand 1x1->1x1),
    mathematically 100% equivalent to a single Conv2d(in_c, out_c, 1, padding=0).
    """

    def __init__(self, in_c: int, out_c: int, expand_ratio: int = 2):
        super().__init__()
        self.in_c = in_c
        self.out_c = out_c
        self.has_id = (in_c == out_c)
        self.conv1x1 = nn.Conv2d(in_c, out_c, 1, padding=0, bias=True)
        if self.has_id:
            self.id_scale = nn.Parameter(torch.full((out_c,), 0.1))
        mid_c = max(in_c, out_c) * expand_ratio
        self.exp_a = nn.Conv2d(in_c, mid_c, 1, padding=0, bias=False)
        self.exp_b = nn.Conv2d(mid_c, out_c, 1, padding=0, bias=True)

    def compute_equivalent_kernel_bias(self):
        w = self.conv1x1.weight
        b = self.conv1x1.bias
        if self.has_id:
            id_w = torch.zeros_like(w)
            idx = torch.arange(self.out_c, device=w.device)
            id_w[idx, idx, 0, 0] = self.id_scale
            w = w + id_w
        wa = self.exp_a.weight.squeeze(-1).squeeze(-1)  # (mid, in)
        wb = self.exp_b.weight.squeeze(-1).squeeze(-1)  # (out, mid)
        w = w + (wb @ wa).unsqueeze(-1).unsqueeze(-1)
        b = b + self.exp_b.bias
        return w, b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w, b = self.compute_equivalent_kernel_bias()
        return F.conv2d(x, w, b, padding=0)

    @torch.no_grad()
    def fold(self) -> nn.Conv2d:
        w, b = self.compute_equivalent_kernel_bias()
        conv = nn.Conv2d(self.in_c, self.out_c, 1, padding=0, bias=True).to(w.device, w.dtype)
        conv.weight.copy_(w.detach())
        conv.bias.copy_(b.detach())
        return conv


class SPABV2Block(nn.Module):
    """
    Reproduces SPABV2 block from ref/1000014942.jpg:
      - block0 (in_c != out_c): f1 = act(conv1(x)), base = f1, f2 = act(conv2(f1)), f3 = conv3(f2), y = base + f3
      - block1..N (in_c == out_c): base = x, f1 = act(conv1(x)), f2 = act(conv2(f1)), f3 = conv3(f2), y = base + f3
    Supports kernel_pattern=(k1, k2, k3) e.g. (3,3,3), (3,3,1), (3,1,3).
    Optional training-time RepConv and LayerScale (both fold to plain Conv at deploy).
    """

    def __init__(
        self,
        in_c: int,
        out_c: int,
        act: str = "relu",
        use_rep: bool = False,
        use_layerscale: bool = False,
        ls_init: float = 0.1,
        kernel_pattern=(3, 3, 3),
    ):
        super().__init__()
        self.is_first = (in_c != out_c)
        self.use_layerscale = use_layerscale

        def make_conv(ic, oc, k):
            if k == 3:
                return RepConv3x3(ic, oc) if use_rep else nn.Conv2d(ic, oc, 3, padding=1, bias=True)
            elif k == 1:
                return RepConv1x1(ic, oc) if use_rep else nn.Conv2d(ic, oc, 1, padding=0, bias=True)
            else:
                raise ValueError(f"Unsupported kernel size: {k}")

        k1, k2, k3 = kernel_pattern
        self.conv1 = make_conv(in_c, out_c, k1)
        self.act1 = make_act(act)
        self.conv2 = make_conv(out_c, out_c, k2)
        self.act2 = make_act(act)
        self.conv3 = make_conv(out_c, out_c, k3)

        if use_layerscale:
            self.ls = nn.Parameter(torch.full((1, out_c, 1, 1), ls_init))
        else:
            self.ls = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f1 = self.act1(self.conv1(x))
        base = f1 if self.is_first else x
        f2 = self.act2(self.conv2(f1))
        f3 = self.conv3(f2)
        if self.ls is not None:
            f3 = f3 * self.ls
        return base + f3

    @torch.no_grad()
    def deploy_inplace(self):
        if isinstance(self.conv1, (RepConv3x3, RepConv1x1)):
            self.conv1 = self.conv1.fold()
        if isinstance(self.conv2, (RepConv3x3, RepConv1x1)):
            self.conv2 = self.conv2.fold()
        if isinstance(self.conv3, (RepConv3x3, RepConv1x1)):
            self.conv3 = self.conv3.fold()
        if self.ls is not None:
            scale = self.ls.detach().view(-1)
            self.conv3.weight.mul_(scale.view(-1, 1, 1, 1))
            if self.conv3.bias is not None:
                self.conv3.bias.mul_(scale)
            self.ls = None
            self.use_layerscale = False


class EdgeSRNet(nn.Module):
    """
    Tile-based 2x Super-Resolution Backbone matching ref/1000014942.jpg + ablation variants.
    """

    def __init__(
        self,
        channels: int = 8,
        num_blocks: int = 8,
        fusion: str = "dwpw",        # 'dwpw' (baseline) or 'conv3x3'
        act: str = "relu",           # 'relu' or 'lrelu'
        use_rep: bool = False,
        use_layerscale: bool = False,
        s2d: bool = False,           # Space-to-Depth 64x64 deep branch
        kernel_pattern=(3, 3, 3),
        block_patterns=None,         # Optional list of (k1,k2,k3) per block (e.g. asymmetric 333-331-333)
        scale: int = 2,
    ):
        super().__init__()
        self.channels = channels
        self.num_blocks = num_blocks
        self.fusion_type = fusion
        self.act_name = act
        self.use_rep = use_rep
        self.use_layerscale = use_layerscale
        self.s2d = s2d
        self.kernel_pattern = kernel_pattern
        self.block_patterns = block_patterns
        self.scale = scale

        out_sub = 3 * (scale * scale)  # 12 for 2x SR

        # Top branch: conv_near (dw3x3 3->12, groups=3) initialized as nearest identity
        self.conv_near = nn.Conv2d(3, out_sub, kernel_size=3, padding=1, groups=3, bias=True)
        self._init_near_identity()

        # Bottom branch
        if s2d:
            self.unshuffle = nn.PixelUnshuffle(2)
            in_deep_c = 3 * 4  # 12
        else:
            self.unshuffle = None
            in_deep_c = 3

        blocks = []
        for i in range(num_blocks):
            ic = in_deep_c if i == 0 else channels
            kp = block_patterns[i] if block_patterns is not None else kernel_pattern
            blocks.append(
                SPABV2Block(
                    ic,
                    channels,
                    act=act,
                    use_rep=use_rep,
                    use_layerscale=use_layerscale,
                    kernel_pattern=kp,
                )
            )
        self.blocks = nn.ModuleList(blocks)

        # Fusion layer (maps deep channels -> 12ch at 128x128)
        if s2d:
            # 64x64: channels -> 48 -> PixelShuffle(2) -> 12ch @ 128x128
            self.fusion = (
                RepConv3x3(channels, out_sub * 4)
                if use_rep
                else nn.Conv2d(channels, out_sub * 4, 3, padding=1, bias=True)
            )
            self.deep_upsample = nn.PixelShuffle(2)
        else:
            self.deep_upsample = None
            if fusion == "dwpw":
                self.fusion = nn.Sequential(
                    nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=True),
                    nn.Conv2d(channels, out_sub, 1, padding=0, bias=True),
                )
            elif fusion == "conv3x3":
                self.fusion = (
                    RepConv3x3(channels, out_sub)
                    if use_rep
                    else nn.Conv2d(channels, out_sub, 3, padding=1, bias=True)
                )
            else:
                raise ValueError(f"Unknown fusion: {fusion}")

        self.pixel_shuffle = nn.PixelShuffle(scale)

    def _init_near_identity(self):
        nn.init.zeros_(self.conv_near.weight)
        nn.init.zeros_(self.conv_near.bias)
        # weight shape: (12, 1, 3, 3) -> center pixel = 1.0
        with torch.no_grad():
            self.conv_near.weight[:, 0, 1, 1] = 1.0

    def forward_with_feat(self, x: torch.Tensor):
        near = self.conv_near(x)
        h = self.unshuffle(x) if self.unshuffle is not None else x
        for blk in self.blocks:
            h = blk(h)
        deep = self.fusion(h)
        if self.deep_upsample is not None:
            deep = self.deep_upsample(deep)
        out = self.pixel_shuffle(near + deep)
        return out, h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_with_feat(x)
        return out

    @torch.no_grad()
    def get_deployed_model(self) -> "EdgeSRNet":
        m = copy.deepcopy(self)
        m.eval()
        for blk in m.blocks:
            blk.deploy_inplace()
        if isinstance(m.fusion, RepConv3x3):
            m.fusion = m.fusion.fold()
        m.use_rep = False
        m.use_layerscale = False
        return m


class QuickRepSRNet(nn.Module):
    """
    Skip-Free Plain Chain C=16 Backbone (QuickRepSR-C16):
      - Relies on top conv_near (dw3x3 3->12) for global residual identity.
      - Bottom branch has ZERO live residual skip buffer at deployment!
        Only 2 feature buffers (layer_in + layer_out = 2 * 256KB = 512KB) are live:
          * Best Peak SRAM (deep-first):  48 + 512 + 3 = 563 KB < 768 KB
          * Worst Peak SRAM (near-first): 192 + 512 + 3 = 707 KB < 768 KB
      - During training, every layer uses ECB/RepConv3x3 (which includes Identity + 1x1 + Sobel/Laplacian)
        for effortless optimization, then folds into a single plain Conv3x3 at deploy!
    """

    def __init__(
        self,
        channels: int = 16,
        num_layers: int = 12,
        act: str = "lrelu",
        use_rep: bool = True,
        scale: int = 2,
    ):
        super().__init__()
        self.channels = channels
        self.num_layers = num_layers
        self.skip_free = True
        self.s2d = False
        self.scale = scale

        out_sub = 3 * (scale * scale)
        self.conv_near = nn.Conv2d(3, out_sub, kernel_size=3, padding=1, groups=3, bias=True)
        nn.init.zeros_(self.conv_near.weight)
        nn.init.zeros_(self.conv_near.bias)
        with torch.no_grad():
            self.conv_near.weight[:, 0, 1, 1] = 1.0

        layers = []
        for i in range(num_layers):
            ic = 3 if i == 0 else channels
            conv = RepConv3x3(ic, channels) if use_rep else nn.Conv2d(ic, channels, 3, padding=1, bias=True)
            layers.append(conv)
            layers.append(make_act(act))
        self.body = nn.Sequential(*layers)

        self.fusion = RepConv3x3(channels, out_sub) if use_rep else nn.Conv2d(channels, out_sub, 3, padding=1, bias=True)
        self.pixel_shuffle = nn.PixelShuffle(scale)

    def forward_with_feat(self, x: torch.Tensor):
        near = self.conv_near(x)
        h = self.body(x)
        deep = self.fusion(h)
        out = self.pixel_shuffle(near + deep)
        return out, h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.forward_with_feat(x)
        return out

    @torch.no_grad()
    def get_deployed_model(self) -> "QuickRepSRNet":
        m = copy.deepcopy(self)
        m.eval()
        for i, layer in enumerate(m.body):
            if isinstance(layer, RepConv3x3):
                m.body[i] = layer.fold()
        if isinstance(m.fusion, RepConv3x3):
            m.fusion = m.fusion.fold()
        return m


MODEL_REGISTRY = {
    "exp0_baseline": dict(channels=8, num_blocks=8, fusion="dwpw", act="relu", use_rep=False, use_layerscale=False, s2d=False),
    "exp1_fusion3x3_ls_lrelu": dict(channels=8, num_blocks=8, fusion="conv3x3", act="lrelu", use_rep=False, use_layerscale=True, s2d=False),
    "exp2_repconv_ecb": dict(channels=8, num_blocks=8, fusion="conv3x3", act="lrelu", use_rep=True, use_layerscale=True, s2d=False),
    "exp3_freq_dark_loss": dict(channels=8, num_blocks=8, fusion="conv3x3", act="lrelu", use_rep=True, use_layerscale=True, s2d=False),
    "exp4_wide_c10_b6": dict(channels=10, num_blocks=6, fusion="conv3x3", act="lrelu", use_rep=True, use_layerscale=True, s2d=False),
    "exp5_s2d_64_c24_b4": dict(channels=24, num_blocks=4, fusion="conv3x3", act="lrelu", use_rep=True, use_layerscale=True, s2d=True),
    "exp6_s2d_64_c32_b4": dict(channels=32, num_blocks=4, fusion="conv3x3", act="lrelu", use_rep=True, use_layerscale=True, s2d=True),
    "exp7_wide_c12_b5": dict(channels=12, num_blocks=5, fusion="conv3x3", act="lrelu", use_rep=True, use_layerscale=True, s2d=False),
    "exp8_c10_b6_331": dict(channels=10, num_blocks=6, fusion="conv3x3", act="lrelu", use_rep=True, use_layerscale=True, s2d=False, kernel_pattern=(3, 3, 1)),
    "exp9_c10_b6_313": dict(channels=10, num_blocks=6, fusion="conv3x3", act="lrelu", use_rep=True, use_layerscale=True, s2d=False, kernel_pattern=(3, 1, 3)),
    "exp10_c12_b5_331": dict(channels=12, num_blocks=5, fusion="conv3x3", act="lrelu", use_rep=True, use_layerscale=True, s2d=False, kernel_pattern=(3, 3, 1)),
    # Phase 2 Next-Gen Candidates & Teacher
    "p2_quickrepsr_c16_12L": dict(_cls="QuickRepSRNet", channels=16, num_layers=12, act="lrelu", use_rep=True),
    "p2_asym_c12_b5": dict(
        channels=12, num_blocks=5, fusion="conv3x3", act="lrelu", use_rep=True, use_layerscale=True, s2d=False,
        block_patterns=[(3, 3, 3), (3, 3, 1), (3, 3, 1), (3, 3, 1), (3, 3, 3)],
    ),
    "p2_c12_b5_df2k": dict(channels=12, num_blocks=5, fusion="conv3x3", act="lrelu", use_rep=True, use_layerscale=True, s2d=False),
    "p2_teacher_c32_b8": dict(channels=32, num_blocks=8, fusion="conv3x3", act="lrelu", use_rep=False, use_layerscale=True, s2d=False),
}


def build_model(exp_name: str):
    if exp_name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown exp_name: {exp_name}. Available: {list(MODEL_REGISTRY.keys())}")
    cfg = dict(MODEL_REGISTRY[exp_name])
    cls_name = cfg.pop("_cls", "EdgeSRNet")
    if cls_name == "QuickRepSRNet":
        return QuickRepSRNet(**cfg)
    return EdgeSRNet(**cfg)
