from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Optional, Tuple, TypeVar, Union

import torch
import torch.distributed as dist
from torch import Tensor

from merm.utils.tensor_dataclass import TensorDataclass

T = TypeVar('T', bound='BaseMetrics')

@dataclass
class BaseMetrics(TensorDataclass):

    def div(self: T, scalar: float) -> T:
        return self._recursively_map_shaped(lambda t, s: t.div(scalar))

    def mean(self: T, dim: Optional[int] = None) -> T:
        return self._recursively_map_shaped(lambda t, s: t.mean(dim))

    def sum(self: T, dim: Optional[int] = None) -> T:
        return self._recursively_map_shaped(lambda t, s: t.sum(dim))

    def max(self: T, dim: Optional[int] = None) -> T:
        return self._recursively_map_shaped(lambda t, s: t.max(dim).values)

    def min(self: T, dim: Optional[int] = None) -> T:
        return self._recursively_map_shaped(lambda t, s: t.min(dim).values)

    def argmin(self: T) -> T:
        return self._recursively_map_shaped(lambda t, s: t.argmin())

    def argmax(self: T) -> T:
        return self._recursively_map_shaped(lambda t, s: t.argmax())

    def as_printable_dict(self, *, float_precision: int = 6) -> Dict[str, Tuple[int, float]]:
        result = self.mean().as_dict(allow_nested=True)

        def _convert(d: Dict[str, Union[Tensor, Dict]]) -> Dict[str, Union[Tensor, Dict]]:
            return {
                k: (
                    _convert(v)
                    if isinstance(v, dict)
                    else (round(v.item(), float_precision) if torch.is_floating_point(v) else v.item())
                )
                for k, v in d.items()
                if v is not None
            }

        return _convert(result)

    @torch.no_grad()
    def all_reduce(self: T, op: Literal['sum', 'mean', 'max', 'min']) -> T:
        N = self.numel()
        assert N > 0
        if op == 'sum':
            dist_op = dist.ReduceOp.SUM
        elif op == 'mean':
            dist_op = dist.ReduceOp.AVG
        elif op == 'max':
            dist_op = dist.ReduceOp.MAX
        elif op == 'min':
            dist_op = dist.ReduceOp.MIN
        else:
            raise ValueError(op)

        dist.barrier()
        metrics = {}
        for field in self._data_annotations:
            if field.fixed:
                raise RuntimeError(f"Do not support fixed fields @ .{field.name}")
            if field.shape != ():
                raise RuntimeError(f"Do not support shaped fields @ .{field.name}")
            field_value = getattr(self, field.name)
            if field_value is None and field.optional:
                continue
            if not isinstance(field_value, (Tensor, BaseMetrics)):
                raise RuntimeError(f"Do not support non-tensor fields @ .{field.name}")
            if op in ('sum', 'mean'):
                tensor = field_value.sum()
            elif op == 'max':
                tensor = field_value.max()
            elif op == 'min':
                tensor = field_value.min()
            if isinstance(tensor, BaseMetrics):
                tensor = tensor.all_reduce(op)
            else:
                dist.all_reduce(tensor, op=dist_op)
            metrics[field.name] = tensor
        if op == 'mean':
            counts = torch.tensor(N, device=self.device)
            dist.all_reduce(counts, op=dist_op)
            return self.__class__(**{k: v.div(counts) for k, v in metrics.items()})
        return self.__class__(**metrics)
