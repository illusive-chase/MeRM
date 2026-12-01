import ast
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from merm.config import ModelSpec
from merm.data import load_scene, preprocess, manifest
from merm.evaluation import summarize
from merm.inference import new_output
from merm.resources import Resource, relative_file, fetch, sha256
from merm.weights import mapped_key, read_legacy


@pytest.mark.parametrize('backend', ['geometry', 'slat', 'vecset'])
def test_model_spec(backend):
    assert ModelSpec(backend).image_size == 518
    with pytest.raises(ValueError):
        ModelSpec(backend, image_size=336)


@pytest.mark.parametrize('path', sorted((Path(__file__).resolve().parents[1] / 'configs').rglob('*.json')))
def test_configs_parse(path):
    config = json.loads(path.read_text())
    if path.parent.name == 'models':
        ModelSpec(**config)
    elif path.parent.name in {'train', 'smoke'}:
        from merm.training.loop import TrainConfig
        TrainConfig(**config)
    else:
        assert config['dataset'] in {'gso', 'orb'} and len(set(config['indices'])) == len(config['indices'])


def test_no_old_runtime():
    root = Path(__file__).resolve().parents[1] / 'src/merm'
    for path in root.rglob('*.py'):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or '').startswith(('thirdparty',))
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {'exec', 'eval'}


def test_help_does_not_import_torch():
    code = "import sys; from merm.cli import main; sys.argv=['merm','--help'];\ntry: main()\nexcept SystemExit: pass\nassert 'torch' not in sys.modules"
    subprocess.run([sys.executable, '-c', code], check=True)


@pytest.mark.parametrize('bad', ['../escape', '/root/x', 'a/../../x', 'a\\b'])
def test_path_rejection(bad):
    with pytest.raises(ValueError):
        relative_file(bad)


def test_todo_resource():
    with pytest.raises(ValueError):
        Resource('TODO-MeRM/examples', 'dataset', 'TODO', 'TODO', {}).validate()


def test_offline_resource_reuse(tmp_path):
    destination = tmp_path / 'snapshot'
    destination.mkdir()
    item = destination / 'a.json'
    item.write_text('{}')
    catalog = tmp_path / 'catalog.json'
    catalog.write_text(json.dumps({'test': {'repo_id': 'example/test', 'repo_type': 'dataset', 'revision': 'a'*40,
        'license': 'MIT', 'status': 'ready', 'files': {'a.json': sha256(item)}}}))
    assert fetch(catalog, 'test', destination, offline=True) == destination
    item.write_text('bad')
    with pytest.raises(ValueError):
        fetch(catalog, 'test', destination, offline=True)


def test_output_protection(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    link = tmp_path / 'link'
    link.symlink_to(source, target_is_directory=True)
    with pytest.raises(ValueError):
        new_output(link / 'run')
    with pytest.raises(ValueError):
        new_output(source / 'run', [source])
    result = new_output(tmp_path / 'new', [source])
    with pytest.raises(FileExistsError):
        new_output(result)


def test_preprocess_keeps_camera_alignment(tmp_path):
    image = tmp_path / 'input.png'
    Image.new('RGBA', (56, 28), (0, 0, 0, 0)).save(image)
    pixels, intrinsic = preprocess({'image_path': image, 'fxfycxcy': [28, 28, 28, 14]}, image_size=28)
    assert pixels.shape == (3, 28, 28)
    assert (pixels == 1).all()
    np.testing.assert_equal(intrinsic, [28, 28, 14, 14])


def test_scene_and_duplicate_manifest(tmp_path):
    image = tmp_path / 'input.png'
    Image.new('RGB', (28, 28)).save(image)
    path = tmp_path / 'scene.json'
    scene = {'schema': 'merm.scene.v1', 'coordinates': 'object-opencv', 'id': 'test',
        'frames': [{'image_path': 'input.png', 'fxfycxcy': [28, 28, 14, 14], 'w2c': np.eye(4).tolist()}]}
    path.write_text(json.dumps(scene))
    assert load_scene(path)['id'] == 'test'
    items = tmp_path / 'list.json'
    items.write_text(json.dumps(['scene.json', 'scene.json']))
    with pytest.raises(ValueError):
        manifest(items)
    scene['frames'][0]['w2c'][0][0] = -1
    path.write_text(json.dumps(scene))
    with pytest.raises(ValueError):
        load_scene(path)


def test_evaluation_denominator():
    result = summarize([{'status': 'ok', 'metrics': {'cd': 1.0}}, {'status': 'failed', 'error': 'empty'}])
    assert (result['requested'], result['succeeded'], result['failed']) == (2, 1, 1)
    assert result['coverage'] == 0.5 and not result['all_requested_succeeded']
    assert not summarize([])['all_requested_succeeded']


def test_weight_mapping():
    assert mapped_key('mvformer.geometry_tokenizer.decoder_transformer.blocks.0.weight') == 'ngtformer.geometry_backbone.multiview_transformer.blocks.0.weight'


def test_legacy_tensor_only(tmp_path):
    import torch
    path = tmp_path / 'weights.pt'
    torch.save({'model': {'x': torch.ones(2)}}, path)
    assert list(read_legacy(path)) == ['x']
    torch.save({'optimizer': {'x': 1}}, path)
    with pytest.raises(ValueError):
        read_legacy(path)


def test_sharded_migration(tmp_path, monkeypatch):
    import torch
    import merm.weights as weights
    model = torch.nn.Linear(3, 2)
    source = tmp_path / 'old.pt'
    torch.save(model.state_dict(), source)
    config = tmp_path / 'model.json'
    config.write_text(json.dumps({'backend': 'geometry'}))
    monkeypatch.setattr(weights, 'build_model', lambda spec, device: torch.nn.Linear(3, 2, device=device))
    output = weights.migrate(source, config, tmp_path / 'converted')
    loaded, _ = weights.load_model(output, 'cpu')
    for key, value in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[key], value)
    with pytest.raises(FileExistsError):
        weights.migrate(source, config, output, resume_incomplete=True)


def test_prepare_images(tmp_path):
    from merm.data import prepare_images
    source = tmp_path / 'source'
    source.mkdir()
    Image.new('RGB', (28, 28)).save(source / 'image.png')
    metadata = source / 'metadata.json'
    metadata.write_text(json.dumps({'scene_name': 'test', 'frames': [{'image_path': 'image.png',
        'fxfycxcy': [20, 20, 14, 14], 'w2c': np.eye(4).tolist()}]}))
    output = prepare_images(metadata, tmp_path / 'package')
    result = json.loads(output.read_text())
    assert result['frames'][0]['image_path'] == 'images/00000.png'
    assert load_scene(output)['id'] == 'test'


def test_export_new_training_model(tmp_path, monkeypatch):
    import torch
    import merm.weights as weights
    model = torch.nn.Linear(3, 2)
    checkpoint = tmp_path / 'training.pt'
    torch.save({'schema': 'merm.training.v1', 'model': model.state_dict(), 'step': 7,
                'config': {'stage': 'geometry', 'views': 8, 'provenance': 'smoke'}}, checkpoint)
    monkeypatch.setattr(weights, 'build_model', lambda spec, device: torch.nn.Linear(3, 2, device=device))
    weights.export_training(checkpoint, tmp_path / 'model')
    loaded, _ = weights.load_model(tmp_path / 'model', 'cpu')
    assert torch.equal(loaded.weight, model.weight)
