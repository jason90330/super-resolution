import torch
import torch.nn as nn
import torch.nn.functional as F


class AODNet(nn.Module):
    """
    Canonical AOD-Net (Li et al., ICCV 2017, "AOD-Net: All-in-One Dehazing Network"):
      Exact 5-layer multi-scale concatenation CNN (1,761 params):
        conv1: 3->3 (1x1)
        conv2: 3->3 (3x3)
        conv3: 6->3 (5x5)  [concat1 = cat(x1, x2)]
        conv4: 6->3 (7x7)  [concat2 = cat(x2, x3)]
        conv5: 12->3 (3x3) [concat3 = cat(x1, x2, x3, x4)]
      Physical reformulation: J = ReLU(K * x - K + 1)
    """

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 3, kernel_size=1, stride=1, padding=0, bias=True)
        self.conv2 = nn.Conv2d(3, 3, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv3 = nn.Conv2d(6, 3, kernel_size=5, stride=1, padding=2, bias=True)
        self.conv4 = nn.Conv2d(6, 3, kernel_size=7, stride=1, padding=3, bias=True)
        self.conv5 = nn.Conv2d(12, 3, kernel_size=3, stride=1, padding=1, bias=True)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.relu(self.conv1(x))
        x2 = self.relu(self.conv2(x1))
        cat1 = torch.cat([x1, x2], dim=1)
        x3 = self.relu(self.conv3(cat1))
        cat2 = torch.cat([x2, x3], dim=1)
        x4 = self.relu(self.conv4(cat2))
        cat3 = torch.cat([x1, x2, x3, x4], dim=1)
        k = self.relu(self.conv5(cat3))
        out = k * x - k + 1.0
        return out.clamp(0.0, 1.0)
