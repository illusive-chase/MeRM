"""Training checkpoints: model, optimizer, scheduler, scaler and per-rank RNG state."""
import random
import numpy as np
import torch


def rng_state():
    state = np.random.get_state()
    return {'python': random.getstate(), 'numpy': [state[0], state[1].tolist(), *state[2:]],
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python'])
    value = state['numpy']
    np.random.set_state((value[0], np.asarray(value[1], dtype=np.uint32), *value[2:]))
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])


def save(path, model, optimizer, scheduler, scaler, step, config, states):
    with open(path, 'xb') as stream:
        torch.save({'schema': 'merm.training.v1', 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(), 'step': step,
                    'config': config, 'rank_rng': states}, stream)


def restore(path, model, optimizer, scheduler, scaler, config, rank=0, world_size=1):
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state['schema'] != 'merm.training.v1' or state['config'] != config:
        raise ValueError('the resumed checkpoint was trained with a different config; resume requires an identical config')
    if len(state['rank_rng']) != world_size:
        raise ValueError(f'checkpoint was saved with world size {len(state["rank_rng"])}, but this run has {world_size}')
    model.load_state_dict(state['model'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    scheduler.load_state_dict(state['scheduler'])
    scaler.load_state_dict(state['scaler'])
    restore_rng(state['rank_rng'][rank])
    return state['step']
