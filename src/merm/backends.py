"""Frozen TRELLIS.2 / Hunyuan3D-2.1 autoencoders are loaded from an explicit local snapshot, never downloaded implicitly."""
from pathlib import Path

_PATHS = {}


def configure(backend, directory):
    root = Path(directory).resolve(strict=True)
    if not root.is_dir():
        raise ValueError('--backend-root must be a directory')
    files = (['hunyuan3d-vae-v2-1/config.yaml', 'hunyuan3d-vae-v2-1/model.fp16.ckpt'] if backend == 'vecset' else
             [f'ckpts/shape_{kind}_next_dc_f16c32_fp16.{suffix}' for kind in ['enc', 'dec'] for suffix in ['json', 'safetensors']])
    for filename in files:
        if not (root / filename).is_file():
            raise FileNotFoundError(f'{root / filename} not found; see docs/installation.md for downloading the {backend} decoder snapshot')
    if backend in _PATHS and _PATHS[backend] != root:
        raise ValueError('cannot switch to a different backend snapshot within one process')
    _PATHS[backend] = root


def backend_path(backend):
    if backend not in _PATHS:
        raise ValueError(f'no local snapshot configured for the {backend} decoder; pass --backend-root')
    return _PATHS[backend]
