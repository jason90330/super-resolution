import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


def fake_quant_sym_per_channel(w: torch.Tensor, bits: int = 8) -> torch.Tensor:
    qmax = (1 << (bits - 1)) - 1  # 127
    # per-output-channel max abs
    max_val = w.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-8)
    scale = max_val / qmax
    w_q = torch.clamp(torch.round(w / scale), -qmax, qmax) * scale
    return w + (w_q - w).detach()  # STE


def fake_quant_asym_per_tensor(x: torch.Tensor, min_val: torch.Tensor, max_val: torch.Tensor, bits: int = 8) -> torch.Tensor:
    qmin, qmax = 0, (1 << bits) - 1  # 0..255
    scale = ((max_val - min_val).clamp(min=1e-8)) / (qmax - qmin)
    zp = torch.clamp(torch.round(-min_val / scale), qmin, qmax)
    x_q = (torch.clamp(torch.round(x / scale + zp), qmin, qmax) - zp) * scale
    return x + (x_q - x).detach()  # STE


class FakeQuantAct(nn.Module):
    """
    Per-tensor asymmetric INT8 activation fake-quantizer with EMA observer
    matching typical NPU (CNN30 / gentool) INT8 activation quantization.
    """

    def __init__(self, bits: int = 8, momentum: float = 0.05):
        super().__init__()
        self.bits = bits
        self.momentum = momentum
        self.register_buffer("min_val", torch.tensor(0.0))
        self.register_buffer("max_val", torch.tensor(1.0))
        self.register_buffer("inited", torch.tensor(0, dtype=torch.int32))
        self.observing = True
        self.quant_enabled = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.observing:
            # Use 99.99% percentile-like clamp or min/max for stable calibration
            cur_min = x.detach().amin()
            cur_max = x.detach().amax()
            if self.inited.item() == 0:
                self.min_val.copy_(cur_min)
                self.max_val.copy_(cur_max)
                self.inited.fill_(1)
            else:
                self.min_val.mul_(1.0 - self.momentum).add_(cur_min * self.momentum)
                self.max_val.mul_(1.0 - self.momentum).add_(cur_max * self.momentum)

        if self.quant_enabled:
            return fake_quant_asym_per_tensor(x, self.min_val, self.max_val, self.bits)
        return x


class QuantConv2d(nn.Module):
    """
    Drop-in INT8 fake-quantized Conv2d (per-channel symmetric weights, per-tensor asymmetric output act).
    """

    def __init__(self, conv: nn.Conv2d, bits: int = 8):
        super().__init__()
        self.in_channels = conv.in_channels
        self.out_channels = conv.out_channels
        self.kernel_size = conv.kernel_size
        self.stride = conv.stride
        self.padding = conv.padding
        self.dilation = conv.dilation
        self.groups = conv.groups
        self.bits = bits

        self.weight = nn.Parameter(conv.weight.detach().clone())
        self.bias = nn.Parameter(conv.bias.detach().clone()) if conv.bias is not None else None
        self.act_quant = FakeQuantAct(bits=bits)
        self.weight_quant_enabled = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = fake_quant_sym_per_channel(self.weight, self.bits) if self.weight_quant_enabled else self.weight
        out = F.conv2d(x, w, self.bias, self.stride, self.padding, self.dilation, self.groups)
        return self.act_quant(out)


class QuantWrapper(nn.Module):
    """
    Wraps a deployed EdgeSRNet with input quantization + QuantConv2d for every Conv2d
    for NPU-faithful INT8 PTQ calibration and QAT fine-tuning.
    """

    def __init__(self, deployed_model: nn.Module, bits: int = 8):
        super().__init__()
        self.model = copy.deepcopy(deployed_model)
        self.input_quant = FakeQuantAct(bits=bits)
        self._replace_convs(self.model, bits)

    def _replace_convs(self, module: nn.Module, bits: int):
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Conv2d):
                setattr(module, name, QuantConv2d(child, bits=bits))
            else:
                self._replace_convs(child, bits)

    def set_mode(self, observing: bool, quant_enabled: bool):
        for m in self.modules():
            if isinstance(m, FakeQuantAct):
                m.observing = observing
                m.quant_enabled = quant_enabled
            if isinstance(m, QuantConv2d):
                m.weight_quant_enabled = quant_enabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_quant(x)
        return self.model(x)


@torch.no_grad()
def calibrate_ptq(qmodel: QuantWrapper, calib_loader, device: torch.device, max_batches: int = 30):
    qmodel.eval()
    qmodel.set_mode(observing=True, quant_enabled=False)
    for idx, batch in enumerate(calib_loader):
        if idx >= max_batches:
            break
        lr = batch[0].to(device)
        _ = qmodel(lr)
    qmodel.set_mode(observing=False, quant_enabled=True)
