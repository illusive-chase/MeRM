import random
import numpy as np
import pytest
import torch

from merm.training.checkpoint import save, restore, rng_state


def test_exact_cpu_resume(tmp_path):
    torch.set_num_threads(2)
    model = torch.nn.Linear(3, 1)
    frozen = torch.nn.Parameter(torch.ones(1), requires_grad=False)
    model.register_parameter('frozen', frozen)
    optim = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optim, step_size=2)
    scaler = torch.amp.GradScaler('cuda', enabled=False)
    def step():
        optim.zero_grad()
        loss = model(torch.randn(2, 3)).square().mean()
        loss.backward()
        optim.step()
        scheduler.step()
        return loss.detach()
    step()
    state = rng_state()
    path = tmp_path / 'checkpoint.pt'
    save(path, model, optim, scheduler, scaler, 1, {'test': True}, [state])
    expected_loss = step()
    expected = {k: v.clone() for k, v in model.state_dict().items()}
    expected_rng = (random.random(), float(np.random.rand()))
    assert restore(path, model, optim, scheduler, scaler, {'test': True}) == 1
    assert torch.equal(step(), expected_loss)
    assert (random.random(), float(np.random.rand())) == expected_rng
    assert all(torch.equal(v, expected[k]) for k, v in model.state_dict().items())
    assert model.frozen.item() == 1
    with pytest.raises(ValueError):
        restore(path, model, optim, scheduler, scaler, {'test': False})
    with pytest.raises(ValueError):
        restore(path, model, optim, scheduler, scaler, {'test': True}, world_size=2)
