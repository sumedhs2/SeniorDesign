"""Compact PyTorch architectures for EmotiBit BLE and Wi-Fi multi-state inference.

Designed for low-power mobile (Google Tensor G1) deployment:
- TinyPhysioMLP: Pure tabular physiological+baseline-delta MLP (< 15 KB INT8).
- TinyPhysioTCN: Depthwise-separable 1D Temporal ConvNet on raw 25Hz/4Hz signals
  fused with standardized physiological+baseline-delta features (< 80 KB INT8).
"""
from __future__ import annotations

from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F


class DepthwiseSeparableConv1d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int, stride: int = 1, dilation: int = 1):
        super().__init__()
        pad = ((k - 1) * dilation) // 2
        self.dw = nn.Conv1d(
            in_ch, in_ch, kernel_size=k, stride=stride, padding=pad,
            dilation=dilation, groups=in_ch, bias=False,
        )
        self.pw = nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)
        self.norm = nn.GroupNorm(min(4, out_ch), out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(self.norm(self.pw(self.dw(x))))


class TinyPhysioMLP(nn.Module):
    """Ultra-lightweight calibrated feature classifier with embedded standardization."""

    def __init__(self, feat_dim: int, num_classes: int = 3, hidden: int = 64):
        super().__init__()
        self.register_buffer("feat_mean", torch.zeros(feat_dim))
        self.register_buffer("feat_std", torch.ones(feat_dim))
        self.net = nn.Sequential(
            nn.Linear(feat_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden // 2, num_classes),
        )

    def set_norm_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.feat_mean.copy_(mean)
        self.feat_std.copy_(std.clamp(min=1e-4))

    def forward(self, x_feat: torch.Tensor) -> torch.Tensor:
        z = (x_feat - self.feat_mean) / self.feat_std
        z = torch.clamp(z, -8.0, 8.0)
        return self.net(z)


class TinyPhysioTCN(nn.Module):
    """Depthwise-separable 1D-TCN raw-signal + physiological feature fusion."""

    def __init__(self, feat_dim: int, mode: str = "ble", num_classes: int = 3):
        super().__init__()
        self.mode = mode
        self.register_buffer("feat_mean", torch.zeros(feat_dim))
        self.register_buffer("feat_std", torch.ones(feat_dim))

        # 25 Hz PPG + ACC branch (input channels: 1 PPG + 3 ACC = 4)
        self.fast_stem = nn.Sequential(
            nn.Conv1d(4, 16, kernel_size=7, stride=2, padding=3, bias=False),
            nn.GroupNorm(4, 16),
            nn.SiLU(),
            DepthwiseSeparableConv1d(16, 24, k=5, stride=2),
            DepthwiseSeparableConv1d(24, 32, k=5, stride=2, dilation=2),
            DepthwiseSeparableConv1d(32, 32, k=3, stride=1, dilation=4),
        )
        raw_dim = 64  # mean + max pool = 32 * 2

        if mode in ("wifi", "gw5"):
            slow_ch = 2 if mode == "wifi" else 1
            # 4 Hz EDA+TEMP (wifi) or TEMP-only (gw5) branch
            self.slow_stem = nn.Sequential(
                nn.Conv1d(slow_ch, 12, kernel_size=5, stride=2, padding=2, bias=False),
                nn.GroupNorm(4, 12),
                nn.SiLU(),
                DepthwiseSeparableConv1d(12, 16, k=5, stride=2),
                DepthwiseSeparableConv1d(16, 16, k=3, stride=1, dilation=2),
            )
            raw_dim += 32  # mean + max pool = 16 * 2
        else:
            self.slow_stem = None

        self.feat_net = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
        )

        self.head = nn.Sequential(
            nn.Linear(raw_dim + 32, 48),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(48, num_classes),
        )

    def set_norm_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.feat_mean.copy_(mean)
        self.feat_std.copy_(std.clamp(min=1e-4))

    def _pool(self, z: torch.Tensor) -> torch.Tensor:
        return torch.cat([z.mean(dim=-1), z.amax(dim=-1)], dim=-1)

    def forward(
        self,
        x_feat: torch.Tensor,
        ppg: torch.Tensor,
        acc: torch.Tensor,
        eda: torch.Tensor = None,
        temp: torch.Tensor = None,
    ) -> torch.Tensor:
        zf = torch.clamp((x_feat - self.feat_mean) / self.feat_std, -8.0, 8.0)
        f_emb = self.feat_net(zf)

        fast_in = torch.cat([ppg, acc], dim=1)  # [B, 4, T_25]
        fast_emb = self._pool(self.fast_stem(fast_in))

        if self.slow_stem is not None and self.mode == "wifi" and eda is not None and temp is not None:
            slow_in = torch.cat([eda, temp], dim=1)  # [B, 2, T_4]
            slow_emb = self._pool(self.slow_stem(slow_in))
            raw_emb = torch.cat([fast_emb, slow_emb], dim=-1)
        elif self.slow_stem is not None and self.mode == "gw5" and temp is not None:
            slow_emb = self._pool(self.slow_stem(temp))
            raw_emb = torch.cat([fast_emb, slow_emb], dim=-1)
        else:
            raw_emb = fast_emb

        return self.head(torch.cat([raw_emb, f_emb], dim=-1))
