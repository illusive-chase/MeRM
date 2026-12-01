
from __future__ import annotations

from typing import Union

import torch
from torch import nn


def _format_number(num: int) -> str:
    if num >= 1_000_000_000:
        return f"{num / 1_000_000_000:.2f}B"
    elif num >= 1_000_000:
        return f"{num / 1_000_000:.2f}M"
    elif num >= 1_000:
        return f"{num / 1_000:.2f}K"
    return str(num)

class Module(nn.Module):
    @property
    def device(self) -> torch.device:
        return next(iter(self.parameters())).device

    def freeze(self) -> None:
        for param in self.parameters():
            param.requires_grad = False

    def num_trainable_parameters(self, *, format: bool = False) -> Union[int, str]:
        num = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if format:
            return _format_number(num)
        return num

    def num_parameters(self, *, format: bool = False) -> Union[int, str]:
        num = sum(p.numel() for p in self.parameters())
        if format:
            return _format_number(num)
        return num
