"""Sharded safetensors model directories: loading, exporting from training checkpoints, and key migration."""
import json
from pathlib import Path

from .config import build_model, read_spec, write_json
from .resources import sha256

MAPPING_VERSION = 1
SEGMENTS = {'mvformer': 'ngtformer', 'geometry_tokenizer': 'geometry_backbone',
            're_tokenizer': 'ray_tokenizer', 'decoder_transformer': 'multiview_transformer'}


def mapped_key(key):
    return '.'.join(SEGMENTS.get(part, part) for part in key.split('.'))


def read_legacy(path):
    import torch
    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if isinstance(state, dict) and set(state) == {'model'}:
        state = state['model']
    if not isinstance(state, dict) or not state:
        raise ValueError('expected a non-empty tensor state dict')
    if any(not isinstance(k, str) or not isinstance(v, torch.Tensor) for k, v in state.items()):
        raise ValueError('legacy weights must contain tensors only')
    return state


def _write_shard(shard, path, connection):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    try:
        if not path.exists():
            save_file(shard, str(path), metadata={'mapping_version': str(MAPPING_VERSION)})
        with safe_open(path, framework='pt', device='cpu') as restored:
            if set(restored.keys()) != set(shard):
                raise ValueError('existing shard has different keys')
            for key, value in shard.items():
                tensor = restored.get_tensor(key)
                if tensor.shape != value.shape or tensor.dtype != value.dtype or not torch.equal(
                    value.reshape(-1).view(torch.uint8), tensor.reshape(-1).view(torch.uint8)
                ):
                    raise ValueError(f'tensor bytes changed after writing: {key}')
        connection.send({'sha256': sha256(path)})
    except Exception as error:
        connection.send({'error': f'{type(error).__name__}: {error}'})
    finally:
        connection.close()


def _validate_structure(state, spec, connection):
    import torch
    try:
        with torch.device('meta'):
            model = build_model(spec, 'meta')
        expected = model.state_dict()
        if expected.keys() != state.keys():
            raise ValueError({'missing': sorted(expected.keys() - state.keys()),
                              'extra': sorted(state.keys() - expected.keys())})
        for key in expected:
            if expected[key].shape != state[key].shape or expected[key].dtype != state[key].dtype:
                raise ValueError(f'shape/dtype mismatch: {key}')
        model.load_state_dict(state, strict=True, assign=True)
        connection.send({'strict_load': True})
    except Exception as error:
        connection.send({'error': f'{type(error).__name__}: {error}'})
    finally:
        connection.close()


def _isolated(function, *args):
    import multiprocessing
    context = multiprocessing.get_context('fork')
    reader, writer = context.Pipe(duplex=False)
    worker = context.Process(target=function, args=(*args, writer))
    worker.start()
    writer.close()
    worker.join()
    if worker.exitcode != 0 or not reader.poll():
        reader.close()
        raise RuntimeError(f'validation subprocess failed: {function.__name__}, exit={worker.exitcode}')
    result = reader.recv()
    reader.close()
    if 'error' in result:
        raise ValueError(result['error'])
    return result


def migrate(source, config, output, resume_incomplete=False):
    import torch
    torch.set_num_threads(1)
    spec = read_spec(config)
    output = Path(output)
    old = read_legacy(source)
    state = {}
    for key, value in old.items():
        target = mapped_key(key)
        if target in state:
            raise ValueError(f'key collision after mapping: {target}')
        if not value.is_contiguous():
            raise ValueError(f'non-contiguous tensor: {key}')
        state[target] = value
    hashes = _export_state(state, spec, output, resume_incomplete)
    write_json(output / 'migration.json', {
        'source_name': Path(source).name, 'source_sha256': sha256(source),
        'target_sha256': sha256(output / 'model.safetensors.index.json'), 'shards': hashes, 'mapping_version': MAPPING_VERSION,
        'keys': {key: {'target': mapped_key(key), 'shape': list(value.shape), 'dtype': str(value.dtype)}
                 for key, value in old.items()},
        'strict_load': True, 'tensor_bytes_equal': True, 'gpu_regression': 'pending',
    })
    return output


def _export_state(state, spec, output, resume_incomplete=False):
    if output.exists() and (not resume_incomplete or (output / 'migration.json').exists() or (output / 'export.json').exists()):
        raise FileExistsError(output)
    if output.is_symlink() or any(p.is_symlink() for p in output.absolute().parents):
        raise ValueError('export path must not go through a symlink')
    _isolated(_validate_structure, state, spec)
    output.mkdir(parents=True, exist_ok=resume_incomplete)
    # Write ~128 MiB shards one at a time so that exporting never holds the whole model twice.
    shards, shard, size = [], {}, 0
    for key, value in state.items():
        count = value.numel() * value.element_size()
        if shard and size + count > 128 * 1024 * 1024:
            shards.append(shard)
            shard, size = {}, 0
        shard[key] = value
        size += count
    if shard:
        shards.append(shard)
    weight_map, hashes = {}, {}
    for number, shard in enumerate(shards, 1):
        filename = f'model-{number:05d}-of-{len(shards):05d}.safetensors'
        if (output / filename).is_symlink():
            raise ValueError('shard path must not be a symlink')
        # A forked child writes and verifies each shard, so touched mmap pages are released when it exits.
        result = _isolated(_write_shard, shard, output / filename)
        for key in shard:
            weight_map[key] = filename
        hashes[filename] = result['sha256']
        print(f'verified shard {number}/{len(shards)}', flush=True)
    write_json(output / 'model.safetensors.index.json', {'weight_map': weight_map, 'sha256': hashes})
    write_json(output / 'model.json', spec)
    return hashes


def export_training(checkpoint, output):
    import torch
    from .config import ModelSpec
    torch.set_num_threads(1)
    saved = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    if saved.get('schema') != 'merm.training.v1':
        raise ValueError('not a MeRM training checkpoint (schema merm.training.v1)')
    spec = ModelSpec(saved['config']['stage'], views=saved['config']['views'], provenance=saved['config']['provenance'])
    state = saved['model']
    if any(not isinstance(v, torch.Tensor) or not v.is_contiguous() for v in state.values()):
        raise ValueError('model weights must be contiguous tensors')
    root = Path(output)
    hashes = _export_state(state, spec, root)
    write_json(root / 'export.json', {'schema': 'merm.model.v1', 'training_step': saved['step'],
                                    'source_sha256': sha256(checkpoint), 'shards': hashes,
                                    'strict_load': True, 'tensor_bytes_equal': True})


def load_model(directory, device):
    import torch
    root = Path(directory)
    spec = read_spec(root / 'model.json')
    state = load_state(root, device)
    with torch.device('meta'):
        model = build_model(spec, 'meta')
    expected = model.state_dict()
    for key, value in state.items():
        if key in expected and (value.dtype != expected[key].dtype or value.shape != expected[key].shape):
            raise ValueError(f'shape/dtype mismatch: {key}')
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device), spec


def load_state(root, device='cpu'):
    from safetensors.torch import load_file
    from .resources import relative_file
    root = Path(root)
    index_path = root / 'model.safetensors.index.json'
    if not index_path.exists():
        return load_file(str(root / 'model.safetensors'), device=str(device))
    index = json.loads(index_path.read_text())
    state = {}
    for filename in sorted(set(index['weight_map'].values())):
        relative_file(filename)
        if not (root / filename).resolve().is_relative_to(root.resolve()):
            raise ValueError('shard path escapes the model directory')
        if sha256(root / filename) != index['sha256'][filename]:
            raise ValueError(f'SHA256 mismatch for weight shard {filename}; re-download it')
        shard = load_file(str(root / filename), device=str(device))
        if state.keys() & shard.keys() or any(index['weight_map'].get(k) != filename for k in shard):
            raise ValueError('weight shards overlap or do not match the index')
        state.update(shard)
    if state.keys() != index['weight_map'].keys():
        raise ValueError('weight shards are missing keys listed in the index')
    return state


def checkpoint_digest(root):
    root = Path(root)
    path = root / 'model.safetensors.index.json'
    return sha256(path if path.exists() else root / 'model.safetensors')
