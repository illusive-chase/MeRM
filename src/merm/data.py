"""Calibrated object-centric multi-view scenes. Cameras are never estimated and coordinates are never changed."""
import json
from pathlib import Path
import re
import shutil

import numpy as np
from PIL import Image


def load_scene(path):
    path = Path(path).resolve(strict=True)
    scene = json.loads(path.read_text())
    if scene.get('schema') != 'merm.scene.v1' or scene.get('coordinates') != 'object-opencv':
        raise ValueError(f'{path}: expected "schema": "merm.scene.v1" and "coordinates": "object-opencv"')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', scene['id']) or scene['id'] in {'.', '..'}:
        raise ValueError(f'{path}: scene id must match [A-Za-z0-9_.-]+')
    if not scene.get('frames'):
        raise ValueError(f'{path}: scene has no frames')
    for frame in scene['frames']:
        k = np.asarray(frame['fxfycxcy'], dtype=np.float64)
        matrix = np.asarray(frame['w2c'], dtype=np.float64)
        if k.shape != (4,) or not np.isfinite(k).all() or min(k[:2]) <= 0:
            raise ValueError(f'{path}: fxfycxcy must be 4 finite numbers with positive focal lengths (pixels)')
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all() or not np.allclose(matrix[3], [0, 0, 0, 1]):
            raise ValueError(f'{path}: w2c must be a finite 4x4 homogeneous matrix')
        rot = matrix[:3, :3]
        if not np.allclose(rot @ rot.T, np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(rot), 1, atol=1e-4):
            raise ValueError(f'{path}: w2c rotation must be orthonormal and right-handed')
        frame['image_path'] = str((path.parent / frame['image_path']).resolve(strict=True))
    for key in ['mesh', 'slat', 'vecset', 'geometry']:
        if key in scene:
            scene[key] = str((path.parent / scene[key]).resolve(strict=True))
    return scene


def preprocess(frame, image_size=518, background='white'):
    if background not in {'white', 'gray'}:
        raise ValueError('background must be white or gray')
    with Image.open(frame['image_path']) as raw:
        width, height = raw.size
        if height > width:
            raise ValueError('portrait images (height > width) are not supported; crop or pad them to landscape/square first')
        rgba = raw.convert('RGBA')
        bg = (255, 255, 255) if background == 'white' else (127, 127, 127)
        image = Image.new('RGB', raw.size, bg)
        image.paste(rgba, (0, 0), rgba)
    resized_w = int(round(int(image_size / height * width) / 14) * 14)
    left = (resized_w - image_size) // 2
    image = image.resize((resized_w, image_size), Image.Resampling.LANCZOS)
    image = image.crop((left, 0, left + image_size, image_size))
    k = np.asarray(frame['fxfycxcy'], dtype=np.float64).copy()
    k *= [resized_w / width, image_size / height, resized_w / width, image_size / height]
    k[2] -= left
    return np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255, k.astype(np.float32)


def views(scene, indices, image_size=518, background='white'):
    import torch
    from merm.representations import Cameras, PosedViews, RGBImages
    if not indices or len(set(indices)) != len(indices) or min(indices) < 0 or max(indices) >= len(scene['frames']):
        raise ValueError(f'view indices must be distinct and within [0, {len(scene["frames"])})')
    frames = [scene['frames'][i] for i in indices]
    prepared = [preprocess(frame, image_size, background) for frame in frames]
    return PosedViews(
        images=RGBImages(pixels=torch.from_numpy(np.stack([x[0] for x in prepared]))),
        cameras=Cameras(c2w=torch.from_numpy(np.linalg.inv(np.asarray([f['w2c'] for f in frames])).astype(np.float32)),
                        fxfycxcy=torch.from_numpy(np.stack([x[1] for x in prepared]))),
        indices=torch.tensor(indices, dtype=torch.long),
    )


def manifest(path):
    path = Path(path)
    records = json.loads(path.read_text())
    if not isinstance(records, list) or not records:
        raise ValueError('manifest must be a non-empty JSON list of scene.json paths')
    paths = [(path.parent / item).resolve(strict=True) for item in records]
    if len(set(paths)) != len(paths):
        raise ValueError('manifest contains duplicate paths')
    scenes = [load_scene(item) for item in paths]
    if len({s['id'] for s in scenes}) != len(scenes):
        raise ValueError('manifest contains duplicate scene ids')
    return paths, scenes


def load_mesh(path):
    import torch
    import trimesh
    from merm.representations import Meshes
    mesh = trimesh.load(path, force='mesh', process=False)
    if len(mesh.vertices) < 3 or len(mesh.faces) == 0 or not np.isfinite(mesh.vertices).all():
        raise ValueError(f'{path}: mesh is empty or has non-finite vertices')
    if mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices):
        raise ValueError(f'{path}: mesh has out-of-range face indices')
    return Meshes.from_data(vertices=torch.from_numpy(np.array(mesh.vertices)).float(),
                            faces=torch.from_numpy(np.array(mesh.faces)).long())


def prepare_images(scene_path, output):
    from .inference import new_output
    from .config import write_json
    source = Path(scene_path).resolve(strict=True)
    metadata = json.loads(source.read_text())
    root = new_output(output, [source])
    (root / 'images').mkdir()
    frames = []
    for index, frame in enumerate(metadata['frames']):
        image = (source.parent / frame['image_path']).resolve(strict=True)
        target = root / 'images' / f'{index:05d}{image.suffix.lower()}'
        shutil.copyfile(image, target)
        frames.append({'image_path': str(target.relative_to(root)), 'fxfycxcy': frame['fxfycxcy'], 'w2c': frame['w2c']})
    result = {'schema': 'merm.scene.v1', 'coordinates': 'object-opencv',
              'id': metadata.get('id', metadata.get('scene_name', source.stem)), 'frames': frames}
    write_json(root / 'scene.json', result)
    load_scene(root / 'scene.json')
    return root / 'scene.json'


def prepare(scene_path, stage, output, backend_root=None, device='cuda:0'):
    """Encode the scene mesh into a training target (SLAT / VecSet latent or rendered geometry maps).

    The mesh must already be in the scene's object frame, i.e. inside [-0.5, 0.5]^3.
    """
    import torch
    from .backends import configure
    from .config import write_json
    from .inference import new_output
    from .representations import SLATs, VecSet, MultiViewMeshes
    scene = load_scene(scene_path)
    if 'mesh' not in scene:
        raise ValueError('latent preparation needs a "mesh" entry in the scene')
    root = new_output(output, [scene_path, scene['mesh']])
    mesh = load_mesh(scene['mesh']).to(device)
    if stage == 'geometry':
        batch = MultiViewMeshes(meshes=mesh.view(1), views=views(scene, list(range(len(scene['frames'])))).view(1).to(device))
        geometry = batch.rendered(memory_efficient=True)
        geometry.export(root / 'geometry.npz')
    else:
        configure(stage, backend_root)
        latent = SLATs.from_mesh(mesh, resolution=16, device=torch.device(device)) if stage == 'slat' else VecSet.from_mesh(mesh, device=device)
        latent.export(root / f'{stage}.npz')
    write_json(root / 'preparation.json', {'scene': scene['id'], 'stage': stage, 'coordinate_transform': 'none'})
