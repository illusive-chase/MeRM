"""Unpack the released GSO / ORB .torch packs into merm.scene.v1 scenes (CPU only)."""
import hashlib
import json
import re
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .config import write_json
from .data import load_scene
from .inference import new_output
from .resources import sha256


def pack_index(source):
    source = Path(source)
    index_path = source / 'index.json'
    if source.is_symlink() or index_path.is_symlink():
        raise ValueError('pack directory and index.json must not be symlinks')
    index = json.loads(index_path.read_text())
    if not isinstance(index, dict) or not index:
        raise ValueError('index.json must be a non-empty mapping from object name to pack file')
    for key, name in index.items():
        if not isinstance(key, str) or not key or not isinstance(name, str) or not re.fullmatch(r'[0-9]{6}\.torch', name):
            raise ValueError('invalid object name or pack file name in index.json')
    files = sorted(source.glob('*.torch'))
    if {p.name for p in files} != set(index.values()):
        raise ValueError('pack files do not match index.json; the download is incomplete or mixes versions')
    if any(p.is_symlink() or not p.is_file() for p in files):
        raise ValueError('pack files must be regular files')
    return index, files


def scene_id(key):
    if re.fullmatch(r'[A-Za-z0-9_.-]+', key) and key not in {'.', '..'}:
        return key
    # Original names may contain non-ASCII characters; they are kept in source_key, not used as paths.
    return 'object-' + hashlib.sha256(key.encode('utf-8')).hexdigest()


def validate_record(record):
    import torch
    if not isinstance(record, dict) or not isinstance(record.get('key'), str):
        raise TypeError('every packed scene needs a string key')
    images, masks, cameras = (record.get(k) for k in ['images', 'masks', 'cameras'])
    if not isinstance(images, list) or not images or not isinstance(masks, list) or len(masks) != len(images):
        raise ValueError('images and masks must be non-empty and equal in number')
    if not isinstance(cameras, torch.Tensor) or cameras.shape != (len(images), 18):
        raise ValueError('camera tensor has the wrong shape')
    if not cameras.is_floating_point() or not torch.isfinite(cameras).all() or (cameras[:, :2] <= 0).any():
        raise ValueError('camera parameters must be finite with positive focal lengths')
    if (cameras[:, 4:6] != 0).any():
        raise ValueError('non-zero distortion is not supported')
    rotations = cameras[:, 6:].reshape(-1, 3, 4)[:, :, :3].double()
    if not torch.allclose(rotations @ rotations.transpose(-1, -2), torch.eye(3, dtype=torch.float64).expand_as(rotations), atol=1e-4):
        raise ValueError('camera rotations must be orthonormal')
    if not torch.allclose(torch.linalg.det(rotations), torch.ones(len(images), dtype=torch.float64), atol=1e-4):
        raise ValueError('camera rotations must be right-handed')
    mesh = record.get('mesh')
    if not isinstance(mesh, dict) or set(mesh) != {'vertices', 'faces'}:
        raise ValueError('missing ground-truth mesh')
    vertices, faces = mesh['vertices'], mesh['faces']
    if not isinstance(vertices, torch.Tensor) or vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3:
        raise ValueError('invalid mesh vertices')
    if not vertices.is_floating_point() or not torch.isfinite(vertices).all():
        raise ValueError('mesh vertices must be finite floats')
    if not isinstance(faces, torch.Tensor) or faces.ndim != 2 or faces.shape[1] != 3 or not len(faces):
        raise ValueError('invalid mesh faces')
    if faces.dtype not in {torch.int32, torch.int64} or faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError('mesh face indices have the wrong dtype or are out of range')
    return record


def records(path):
    import torch
    chunk = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    if not isinstance(chunk, list) or not chunk:
        raise ValueError('a pack must contain a non-empty list of scenes')
    for record in chunk:
        yield validate_record(record)


def decode_image(value):
    import torch
    if not isinstance(value, torch.Tensor) or value.dtype != torch.uint8:
        raise ValueError('encoded images must be uint8 tensors')
    with Image.open(BytesIO(value.numpy().tobytes())) as image:
        image.load()
        return image.copy()


def unpack(source, output):
    import trimesh
    index, files = pack_index(source)
    root = new_output(output, [source])
    marker = root / '.incomplete'
    marker.touch()
    seen, ids, paths, hashes = set(), set(), [], {}
    for path in files:
        hashes[path.name] = sha256(path)
        for record in records(path):
            key = record['key']
            identifier = scene_id(key)
            if key in seen or identifier in ids or index.get(key) != path.name:
                raise ValueError(f'duplicate object or object in the wrong pack: {key}')
            seen.add(key)
            ids.add(identifier)
            directory = root / 'scenes' / identifier
            (directory / 'images').mkdir(parents=True)
            frames = []
            for i, (encoded, mask) in enumerate(zip(record['images'], record['masks'])):
                image, alpha = decode_image(encoded).convert('RGB'), decode_image(mask).convert('L')
                if image.size != alpha.size:
                    raise ValueError(f'image and mask sizes differ: {key}/{i}')
                width, height = image.size
                image.putalpha(alpha)
                name = f'images/{i:05d}.png'
                image.save(directory / name)
                pose = record['cameras'][i].double().numpy()
                w2c = np.eye(4)
                w2c[:3] = pose[6:].reshape(3, 4)
                frames.append({'image_path': name, 'fxfycxcy': (pose[:4] * [width, height, width, height]).tolist(),
                               'w2c': w2c.tolist()})
            mesh = record['mesh']
            trimesh.Trimesh(vertices=mesh['vertices'].numpy(), faces=mesh['faces'].numpy(), process=False).export(directory / 'mesh.ply')
            scene = {'schema': 'merm.scene.v1', 'coordinates': 'object-opencv', 'id': identifier,
                     'source_key': key, 'frames': frames, 'mesh': 'mesh.ply'}
            write_json(directory / 'scene.json', scene)
            load_scene(directory / 'scene.json')
            paths.append(str((directory / 'scene.json').relative_to(root)))
        print(f'unpacked {path.name}, {len(paths)} objects so far', flush=True)
    if seen != set(index):
        raise ValueError('unpacked objects do not match index.json')
    write_json(root / 'unpack.json', {'schema': 'merm.unpack.v1', 'objects': len(paths),
                                     'packs': hashes, 'index_sha256': sha256(Path(source) / 'index.json'),
                                     'coordinate_transform': 'none', 'latent_cache': False})
    marker.unlink()
    # The manifest is written last, so an interrupted unpack never leaves a usable-looking manifest.
    write_json(root / 'manifest.json', sorted(paths))
    return root / 'manifest.json'
