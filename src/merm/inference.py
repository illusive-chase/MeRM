"""Mesh inference from calibrated multi-view images (no ground truth needed)."""
from pathlib import Path
import time

from .config import write_json
from .resources import sha256


def new_output(path, inputs=()):
    """Create a fresh output directory, refusing to overwrite or to write inside an input."""
    path = Path(path).absolute()
    if path.exists() or path.is_symlink():
        raise FileExistsError(f'output already exists, refusing to overwrite: {path}')
    if any(parent.is_symlink() for parent in path.parents):
        raise ValueError('output path must not go through a symlink')
    for item in inputs:
        item = Path(item).resolve()
        protected = item if item.is_dir() else item.parent
        if path.resolve().is_relative_to(protected):
            raise ValueError(f'output must not be written inside an input directory: {protected}')
    path.mkdir(parents=True)
    return path


def predict(model, spec, scene, indices, device, background='white', postprocess='lightweight'):
    import torch
    from .data import views
    batch = views(scene, indices, spec.image_size, background).view(1).to(device)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=str(device).startswith('cuda')):
        if spec.backend == 'slat':
            latent, _ = model.reconstruct(batch, ref_slats=None)
        elif spec.backend == 'vecset':
            latent = model.reconstruct(batch)
        else:
            raise ValueError('mesh inference requires a slat or vecset checkpoint')
    mesh = latent.as_mesh(postprocess=postprocess) if spec.backend == 'slat' else latent.as_mesh()
    if mesh.vertices.shape[0] < 3 or mesh.faces.shape[0] == 0 or not torch.isfinite(mesh.vertices).all():
        raise ValueError('decoded mesh is empty or has non-finite vertices')
    # The VecSet decoder returns a tiny placeholder triangle when marching cubes finds no surface.
    if mesh.vertices.shape[0] == 3 and mesh.vertices.abs().max() <= 1e-4:
        raise ValueError('VecSet decoder found no surface')
    if mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices):
        raise ValueError('decoded mesh has out-of-range face indices')
    return mesh


def infer(scene_path, checkpoint, backend_root, output, indices, device='cuda:0', background='white',
          postprocess='lightweight'):
    import torch
    from .backends import configure
    from .data import load_scene
    from .weights import load_model, checkpoint_digest
    scene = load_scene(scene_path)
    model, spec = load_model(checkpoint, device)
    configure(spec.backend, backend_root)
    root = new_output(output, [scene_path, checkpoint, backend_root])
    record = {'scene_id': scene['id'], 'scene_sha256': sha256(scene_path),
              'checkpoint_sha256': checkpoint_digest(checkpoint),
              'indices': indices, 'background': background, 'postprocess': postprocess,
              'device': str(device), 'status': 'failed'}
    try:
        model.eval()
        if str(device).startswith('cuda'):
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        mesh = predict(model, spec, scene, indices, device, background, postprocess)
        if str(device).startswith('cuda'):
            torch.cuda.synchronize(device)
        record['compute_seconds'] = time.perf_counter() - start
        mesh.export(root / 'mesh.ply')
        record['status'] = 'ok'
    except Exception as error:
        record['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        write_json(root / 'run.json', record)
    print(f'wrote {(root / "mesh.ply").resolve()}')
    return root
