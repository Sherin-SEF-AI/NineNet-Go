"""
AlphaZero-style convolutional policy-value network for Go.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import Config, DEFAULT_CONFIG


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = F.relu(out + residual)
        return out


class GoModel(nn.Module):
    def __init__(self, config: Config = DEFAULT_CONFIG) -> None:
        super().__init__()
        c = config.model_channels
        self.input_conv = nn.Conv2d(3, c, kernel_size=3, padding=1, bias=False)
        self.input_bn = nn.BatchNorm2d(c)
        self.res_blocks = nn.ModuleList([ResidualBlock(c) for _ in range(config.num_res_blocks)])

        # Policy head
        self.policy_conv = nn.Conv2d(c, 2, kernel_size=1, bias=False)
        self.policy_bn = nn.BatchNorm2d(2)
        self.policy_fc = nn.Linear(2 * config.board_size * config.board_size, config.policy_size())

        # Value head
        self.value_conv = nn.Conv2d(c, 1, kernel_size=1, bias=False)
        self.value_bn = nn.BatchNorm2d(1)
        self.value_fc1 = nn.Linear(config.board_size * config.board_size, c)
        self.value_fc2 = nn.Linear(c, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # x: [B, 3, H, W]
        out = F.relu(self.input_bn(self.input_conv(x)))
        for block in self.res_blocks:
            out = block(out)

        # Policy
        pol = F.relu(self.policy_bn(self.policy_conv(out)))
        pol = pol.view(pol.size(0), -1)
        policy_logits = self.policy_fc(pol)

        # Value
        val = F.relu(self.value_bn(self.value_conv(out)))
        val = val.view(val.size(0), -1)
        val = F.relu(self.value_fc1(val))
        value = torch.tanh(self.value_fc2(val)).squeeze(-1)
        return policy_logits, value
