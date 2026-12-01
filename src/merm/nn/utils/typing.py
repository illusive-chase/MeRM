from __future__ import annotations

from torch import Tensor, nn


class UnaryModuleType(nn.Module):
    def __call__(self, x: Tensor) -> Tensor: ...

class BinaryModuleType(nn.Module):
    def __call__(self, x: Tensor, y: Tensor) -> Tensor: ...
