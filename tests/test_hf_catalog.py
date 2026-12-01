import json
from pathlib import Path

import pytest

from merm.resources import Resource, relative_file

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('backend,count,shards', [('geometry', 3, 1), ('slat', 40, 37), ('vecset', 37, 34)])
def test_weight_catalog_paths(backend, count, shards):
    catalog = json.loads((ROOT / 'resources/catalog.json').read_text())
    entry = Resource(**catalog[backend])
    entry.validate()
    assert entry.repo_id == 'illusive-chase/MeRM'
    assert entry.repo_type == 'model'
    assert entry.revision == '0566863ef1a31ba352b7f0e01e3219b1129d81e6'
    assert len(entry.files) == count
    assert sum(name.endswith('.safetensors') for name in entry.files) == shards
    assert f'{backend}/model.json' in entry.files
    assert f'{backend}/migration.json' in entry.files
    assert all(relative_file(name).parts[0] == backend for name in entry.files)
    if shards > 1:
        assert f'{backend}/model.safetensors.index.json' in entry.files
        expected = {f'{backend}/model-{i:05d}-of-{shards:05d}.safetensors' for i in range(1, shards + 1)}
        assert expected == {name for name in entry.files if name.endswith('.safetensors')}
    if backend != 'geometry':
        for group in ['train', 'smoke']:
            path = ROOT / 'configs' / group / f'{backend}.json'
            config = json.loads(path.read_text())
            assert (path.parent / config['init_geometry']).resolve() == ROOT / 'local/weights/geometry'


@pytest.mark.parametrize('name,dataset,count', [('gso_full', 'gso', 34), ('orb_eval', 'orb', 3)])
def test_dataset_catalog_paths(name, dataset, count):
    catalog = json.loads((ROOT / 'resources/catalog.json').read_text())
    entry = Resource(**catalog[name])
    entry.validate()
    assert entry.repo_id == 'illusive-chase/MeRM-Data'
    assert entry.repo_type == 'dataset'
    assert entry.revision == 'c7711de6077bf280937f96a0bd14e31713c7e20b'
    assert len(entry.files) == count
    assert f'{dataset}/index.json' in entry.files
    expected = {f'{dataset}/{i:06d}.torch' for i in range(count - 1)}
    assert set(entry.files) == expected | {f'{dataset}/index.json'}
    for config_path in sorted((ROOT / 'configs/eval').glob(f'{dataset}-*.json')):
        config = json.loads(config_path.read_text())
        assert (config_path.parent / config['manifest']).resolve() == ROOT / f'local/data/{dataset}/manifest.json'


def test_only_registered_resources():
    catalog = json.loads((ROOT / 'resources/catalog.json').read_text())
    assert set(catalog) == {'geometry', 'slat', 'vecset', 'gso_full', 'orb_eval'}
