import torch
import torch.nn as nn
import torch.nn.functional as F


class CharbonnierLoss(nn.Module):
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps2 = eps * eps

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.sqrt((pred - target) ** 2 + self.eps2).mean()


class DarkFreqEdgeLoss(nn.Module):
    """
    Loss tailored for Edge SR + downstream local light-up post_net:
      1. Dark-weighted Charbonnier loss (weights dark regions up to 2.0x)
      2. FFT amplitude spectrum L1 loss (sharp high-frequency textures)
      3. Sobel edge gradient L1 loss (crisp edges without USM halos)
    Expects BGR input in [0, 1].
    """

    def __init__(
        self,
        eps: float = 1e-3,
        dark_boost: float = 1.0,
        fft_weight: float = 0.05,
        edge_weight: float = 0.05,
    ):
        super().__init__()
        self.eps2 = eps * eps
        self.dark_boost = dark_boost
        self.fft_weight = fft_weight
        self.edge_weight = edge_weight

        sx = torch.tensor([[1.0, 0.0, -1.0], [2.0, 0.0, -2.0], [1.0, 0.0, -1.0]]).view(1, 1, 3, 3)
        sy = torch.tensor([[1.0, 2.0, 1.0], [0.0, 0.0, 0.0], [-1.0, -2.0, -1.0]]).view(1, 1, 3, 3)
        self.register_buffer("sx", sx.repeat(3, 1, 1, 1))
        self.register_buffer("sy", sy.repeat(3, 1, 1, 1))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # BGR -> Rec.601 luma
        y_gt = 0.114 * target[:, 0:1] + 0.587 * target[:, 1:2] + 0.299 * target[:, 2:3]
        weight = 1.0 + self.dark_boost * (1.0 - y_gt).clamp(0.0, 1.0).pow(2)
        charb = (weight * torch.sqrt((pred - target) ** 2 + self.eps2)).mean()

        loss = charb
        if self.fft_weight > 0:
            p_fft = torch.view_as_real(torch.fft.rfft2(pred.float(), norm="ortho"))
            t_fft = torch.view_as_real(torch.fft.rfft2(target.float(), norm="ortho"))
            loss = loss + self.fft_weight * F.l1_loss(p_fft, t_fft)

        if self.edge_weight > 0:
            px = F.conv2d(pred, self.sx, padding=1, groups=3)
            tx = F.conv2d(target, self.sx, padding=1, groups=3)
            py = F.conv2d(pred, self.sy, padding=1, groups=3)
            ty = F.conv2d(target, self.sy, padding=1, groups=3)
            loss = loss + self.edge_weight * (F.l1_loss(px, tx) + F.l1_loss(py, ty)) * 0.5

        return loss


class VGGPerceptualLoss(nn.Module):
    """
    Lightweight VGG19 perceptual loss (relu2_2 + relu3_4) for tiny edge SR models.
    Expects BGR tensors in [0, 1]. Frozen weights, runs in bf16 for speed.
    """

    def __init__(self, weights=(0.5, 0.5)):
        super().__init__()
        from torchvision.models import vgg19, VGG19_Weights

        feats = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features
        # relu2_2 = index 8 (slice :9), relu3_4 = index 17 (slice 9:18)
        self.slice1 = nn.Sequential(*list(feats.children())[:9]).eval()
        self.slice2 = nn.Sequential(*list(feats.children())[9:18]).eval()
        for p in self.parameters():
            p.requires_grad = False
        self.weights = weights
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _norm_rgb(self, x_bgr: torch.Tensor) -> torch.Tensor:
        x_rgb = x_bgr[:, [2, 1, 0], :, :]
        return (x_rgb - self.mean) / self.std

    def forward(self, pred_bgr: torch.Tensor, target_bgr: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p = self._norm_rgb(pred_bgr)
            t = self._norm_rgb(target_bgr)
            p1 = self.slice1(p)
            p2 = self.slice2(p1)
            with torch.no_grad():
                t1 = self.slice1(t)
                t2 = self.slice2(t1)
        return self.weights[0] * F.l1_loss(p1.float(), t1.float()) + self.weights[1] * F.l1_loss(p2.float(), t2.float())
