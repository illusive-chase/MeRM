"""Per-object evaluation on a scene manifest; failed objects stay in the denominator."""
import json
import math
from pathlib import Path
import random

from .config import write_json
from .resources import sha256


def metric_values(metric):
    values = {}
    def visit(data, prefix=''):
        for key, value in data.items():
            if isinstance(value, dict):
                visit(value, prefix + key + '.')
            elif value is not None:
                values[prefix + key] = float(value)
    visit(metric.mean().as_dict(allow_nested=True))
    return values


def summarize(records):
    successful = [r for r in records if r['status'] == 'ok']
    keys = set.intersection(*(set(r['metrics']) for r in successful)) if successful else set()
    return {'requested': len(records), 'succeeded': len(successful), 'failed': len(records)-len(successful),
            'coverage': len(successful)/len(records) if records else 0,
            'mean_over_successful': {key: sum(r['metrics'][key] for r in successful)/len(successful) for key in keys},
            'all_requested_succeeded': bool(records) and len(records) == len(successful)}


def evaluate(config_path, checkpoint, backend_root, output, device='cuda:0'):
    import numpy as np
    import torch
    from .backends import configure
    from .data import manifest, load_mesh, views
    from .inference import new_output, predict
    from .weights import load_model, checkpoint_digest
    from .representations import MultiViewMeshes
    config = json.loads(Path(config_path).read_text())
    paths, scenes = manifest(Path(config_path).parent / config['manifest'])
    model, spec = load_model(checkpoint, device)
    indices = config['indices']
    configure(spec.backend, backend_root)
    root = new_output(output, [*paths, checkpoint, backend_root])
    model.eval()
    records = []
    for number, (path, scene) in enumerate(zip(paths, scenes), 1):
        row = {'id': scene['id'], 'status': 'failed', 'input_sha256': sha256(path)}
        try:
            random.seed(config['seed'])
            np.random.seed(config['seed'])
            torch.manual_seed(config['seed'])
            mesh = predict(model, spec, scene, indices, device, config['background'], config['postprocess'])
            gt = load_mesh(scene['mesh']).view(1).to(device)
            # Depth/normal metrics are rendered from every frame of the scene. With the visibility
            # filter on, CD/F1 only use surface regions visible from at least one of these frames.
            all_views = views(scene, list(range(len(scene['frames']))), spec.image_size, config['background'])
            all_views = all_views.view(1).to(device)
            target = MultiViewMeshes(meshes=gt, views=all_views)
            metric = target.replace(meshes=mesh).eval_with(
                target, cd=True, f1=True,
                mesh_visibility_filter=config['visibility_filter'],
                mesh_visibility_resolution=config['visibility_resolution'],
                mesh_threshold=config['threshold_squared'], mesh_num_samples=config['num_samples'],
                depth_absrel=True, depth_acc=True, normal_mae=True, normal_psnr=True, normal_ssim=True,
                normal_lpips=True)
            values = metric_values(metric)
            if not values or not all(math.isfinite(v) for v in values.values()):
                raise ValueError('metrics are empty or non-finite')
            mesh.export(root / (scene['id'] + '.ply'))
            row.update(status='ok', metrics=values)
        except Exception as error:
            row['error'] = f'{type(error).__name__}: {error}'
        records.append(row)
        write_json(root / (scene['id'] + '.json'), row)
        detail = f"cd={row['metrics']['mesh.cd']:.6f} f1={row['metrics']['mesh.f1']:.5f}" if row['status'] == 'ok' else row['error']
        print(f'[{number}/{len(paths)}] {scene["id"]}: {detail}', flush=True)
    result = {**summarize(records), 'records': records, 'config': config,
              'config_sha256': sha256(config_path), 'checkpoint_sha256': checkpoint_digest(checkpoint)}
    write_json(root / 'summary.json', result)
    print(json.dumps({k: result[k] for k in ['requested', 'succeeded', 'failed', 'mean_over_successful']}, indent=2))
    return result
