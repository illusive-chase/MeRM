"""Declarative JSON model specs."""
from dataclasses import asdict, dataclass, is_dataclass
import json
from pathlib import Path


@dataclass
class ModelSpec:
    backend: str
    image_size: int = 518
    views: int = 8
    """Number of views used in training. Inference accepts any number of views."""
    provenance: str = 'release'
    """Free-form note on where the weights come from; not interpreted."""

    def __post_init__(self):
        if self.backend not in {'geometry', 'slat', 'vecset'}:
            raise ValueError(f'unknown model backend: {self.backend}')
        if self.image_size != 518:
            raise ValueError('only 518x518 inputs are supported by the released architecture')
        if self.views < 1:
            raise ValueError('views must be positive')


def read_spec(path):
    return ModelSpec(**json.loads(Path(path).read_text()))


def build_model(spec, device='cpu'):
    import torch
    if spec.backend == 'geometry':
        from merm.models.geometry import GeometryConfig
        config = GeometryConfig(image_size=spec.image_size)
    elif spec.backend == 'slat':
        from merm.models.slat import SLATConfig
        config = SLATConfig(image_size=spec.image_size)
    else:
        from merm.models.vecset import VecSetConfig
        config = VecSetConfig(image_size=spec.image_size)
    return config.init(torch.device(device))


def write_json(path, data):
    with Path(path).open('x') as stream:
        json.dump(asdict(data) if is_dataclass(data) else data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
