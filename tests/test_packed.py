import json
import subprocess
import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from merm.data import load_scene, manifest
from merm.packed import pack_index, scene_id, unpack


def encoded(mode, color):
    stream = BytesIO()
    Image.new(mode, (28, 28), color).save(stream, format='PNG')
    return torch.from_numpy(np.frombuffer(stream.getvalue(), dtype=np.uint8).copy())


def record(key='test'):
    return {'key': key, 'images': [encoded('RGB', (123, 45, 67))], 'masks': [encoded('L', 128)],
            'cameras': torch.tensor([[1., 2., .5, .5, 0., 0., *np.eye(4)[:3].reshape(-1)]]),
            'mesh': {'vertices': torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
                     'faces': torch.tensor([[0, 1, 2]], dtype=torch.int32)}}


def packed(tmp_path, items=None, index=None):
    source = tmp_path / 'packs'
    source.mkdir()
    items = [record()] if items is None else items
    torch.save(items, source / '000000.torch')
    (source / 'index.json').write_text(json.dumps(index if index is not None else {r['key']: '000000.torch' for r in items}))
    return source


def test_unpack_roundtrip(tmp_path):
    import trimesh
    source = packed(tmp_path)
    target = unpack(source, tmp_path / 'expanded')
    paths, scenes = manifest(target)
    assert len(scenes) == 1
    scene = scenes[0]
    assert scene['frames'][0]['fxfycxcy'] == [28, 56, 14, 14]
    np.testing.assert_equal(scene['frames'][0]['w2c'], np.eye(4))
    image = Image.open(scene['frames'][0]['image_path'])
    assert image.mode == 'RGBA' and image.getpixel((0, 0)) == (123, 45, 67, 128)
    mesh = trimesh.load(scene['mesh'], process=False)
    np.testing.assert_equal(mesh.vertices, record()['mesh']['vertices'].numpy())
    np.testing.assert_equal(mesh.faces, [[0, 1, 2]])
    raw = json.loads(paths[0].read_text())
    assert not Path(raw['frames'][0]['image_path']).is_absolute()
    assert not (target.parent / '.incomplete').exists()
    with pytest.raises(FileExistsError):
        unpack(source, target.parent)
    with pytest.raises(ValueError):
        unpack(source, source / 'expanded')


@pytest.mark.parametrize('key', ['../escape', '/absolute', '.', 'Pok\u00e9mon'])
def test_source_key_is_not_a_path(tmp_path, key):
    source = packed(tmp_path, [record(key)])
    target = unpack(source, tmp_path / 'expanded')
    paths, scenes = manifest(target)
    assert scenes[0]['source_key'] == key
    assert scenes[0]['id'] == scene_id(key)
    assert paths[0].is_relative_to(target.parent)


@pytest.mark.parametrize('fault', ['missing', 'extra', 'index_path', 'duplicate', 'wrong_key', 'camera', 'mesh', 'mask', 'distortion'])
def test_reject_incomplete_or_invalid_pack(tmp_path, fault):
    item = record()
    index = {'test': '000000.torch'}
    items = [item]
    if fault == 'missing':
        index['missing'] = '000001.torch'
    elif fault == 'extra':
        index['test'] = '000001.torch'
    elif fault == 'index_path':
        index['test'] = '../000000.torch'
    elif fault == 'duplicate':
        items.append(record())
    elif fault == 'wrong_key':
        index = {'another': '000000.torch'}
    elif fault == 'camera':
        item['cameras'][0, 6] = -1
    elif fault == 'mesh':
        item['mesh']['faces'][0, 0] = 100
    elif fault == 'mask':
        item['masks'] = []
    elif fault == 'distortion':
        item['cameras'][0, 4] = 1
    source = packed(tmp_path, items, index)
    output = tmp_path / 'expanded'
    with pytest.raises(ValueError):
        unpack(source, output)
    assert not (output / 'manifest.json').exists()


def test_pack_symlink_rejected(tmp_path):
    source = packed(tmp_path)
    (source / '000000.torch').rename(tmp_path / 'original.torch')
    (source / '000000.torch').symlink_to(tmp_path / 'original.torch')
    with pytest.raises(ValueError):
        pack_index(source)


def test_unpack_cli(tmp_path):
    source = packed(tmp_path)
    subprocess.run([sys.executable, '-m', 'merm.cli', 'data', 'unpack', '--source', str(source),
                    '--output', str(tmp_path / 'expanded')], check=True)
    assert load_scene(tmp_path / 'expanded/scenes/test/scene.json')['id'] == 'test'
    result = subprocess.run([sys.executable, '-m', 'merm.cli', 'data', 'validate'], capture_output=True, check=False)
    assert result.returncode == 2
