"""Training loop shared by the geometry, slat and vecset stages."""
from dataclasses import asdict, dataclass, field
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
import torch.distributed as dist

from merm.config import ModelSpec, build_model, write_json
from merm.data import load_mesh, manifest, views
from merm.inference import new_output
from .checkpoint import restore, rng_state, restore_rng, save


@dataclass
class TrainConfig:
    stage: str
    train_manifest: str
    validation_manifest: str
    provenance: str = 'custom'
    steps: int = 100000
    batch_size: int = 1
    """Per-GPU batch size."""
    accumulation: int = 1
    learning_rate: float = 0.0004
    weight_decay: float = 0.05
    betas: tuple = (0.9, 0.95)
    warmup: int = 3000
    seed: int = 42
    precision: str = 'bf16'
    views: int = 8
    clip_norm: float = 1.0
    checkpoint_every: int = 5000
    log_every: int = 50
    init_geometry: str | None = None
    """Geometry (stage-1) weights that initialize the frozen NGT encoder of slat/vecset."""
    init_checkpoint: str | None = None
    """Full model weights of the same stage to start from (fine-tuning)."""
    geometry_loss: dict = field(default_factory=lambda: {
        'depth_l2': 1.0, 'normal_angular_l1': 0.5, 'normal_perceptual': 0.5, 'mask_mse': 1.0})
    loss_type: str = 'sinkhorn'
    sinkhorn_epsilon: float = 1.0
    sinkhorn_iters: int = 10
    validation_batches: int = 1

    def __post_init__(self):
        ModelSpec(self.stage, views=self.views)
        if min(self.steps, self.batch_size, self.accumulation, self.checkpoint_every, self.log_every,
               self.validation_batches) <= 0:
            raise ValueError('steps, batch_size, accumulation, checkpoint_every, log_every and '
                             'validation_batches must be positive')
        if self.precision not in {'fp32', 'fp16', 'bf16'} or self.loss_type not in {'mse', 'sinkhorn'}:
            raise ValueError('precision must be fp32/fp16/bf16 and loss_type must be mse/sinkhorn')
        if self.stage != 'geometry' and not (self.init_geometry or self.init_checkpoint):
            raise ValueError('slat/vecset training needs init_geometry (stage-1 weights) or init_checkpoint')


class ObjectiveModule(nn.Module):
    def __init__(self, model, config):
        super().__init__()
        self.model = model
        if config.stage == 'geometry':
            from merm.losses import GeometryLoss
            from .geometry import GeometryObjective
            self.objective = GeometryObjective()
            self.objective.loss = GeometryLoss(**config.geometry_loss)
        elif config.stage == 'slat':
            from .slat import SLATObjective
            self.objective = SLATObjective()
        else:
            from .vecset import VecSetObjective
            self.objective = VecSetObjective()
            self.objective.loss_type = config.loss_type
            self.objective.sinkhorn_epsilon = config.sinkhorn_epsilon
            self.objective.sinkhorn_iters = config.sinkhorn_iters

    def forward(self, batch):
        loss, _, _ = self.objective.train_step(self.model, batch, visual=False)
        return loss


def get_batch(scenes, config, device):
    from merm.representations import MultiViewMeshes, MultiViewSLATs, MultiViewVecSet, SLATs, VecSet
    samples = []
    for _ in range(config.batch_size):
        scene = random.choice(scenes)
        indices = random.sample(range(len(scene['frames'])), config.views)
        posed = views(scene, indices)
        if config.stage == 'geometry':
            sample = MultiViewMeshes(meshes=load_mesh(scene['mesh']), views=posed)
        elif config.stage == 'slat':
            sample = MultiViewSLATs(slats=SLATs.from_file(Path(scene['slat'])), views=posed)
        else:
            sample = MultiViewVecSet(vecset=VecSet.from_file(Path(scene['vecset'])), views=posed)
        samples.append(sample)
    if config.stage == 'geometry':
        from merm.representations import Meshes, PosedViews
        return MultiViewMeshes(meshes=Meshes.stack([s.meshes for s in samples], dim=0),
                               views=PosedViews.stack([s.views for s in samples], dim=0)).to(device)
    return type(samples[0]).stack(samples, dim=0).to(device)


def _check_targets(scenes, stage, name):
    key = {'geometry': 'mesh', 'slat': 'slat', 'vecset': 'vecset'}[stage]
    missing = [s['id'] for s in scenes if key not in s]
    if missing:
        raise ValueError(f'{len(missing)} {name} scene(s) have no "{key}" entry (needed by the {stage} stage), '
                         f'e.g. {missing[:3]}; run `merm data prepare --stage {stage}` first')


def train(config_path, output, resume=None, stop_after=None, device='cuda:0', wandb='disabled', wandb_project='merm'):
    raw = json.loads(Path(config_path).read_text())
    config = TrainConfig(**raw)
    normalized = json.loads(json.dumps(asdict(config)))
    base = Path(config_path).parent
    train_paths, scenes = manifest(base / config.train_manifest)
    valid_paths, valid = manifest(base / config.validation_manifest)
    if {s['id'] for s in scenes} & {s['id'] for s in valid}:
        raise ValueError('train and validation manifests share scene ids')
    if any(len(s['frames']) < config.views for s in [*scenes, *valid]):
        raise ValueError(f'every training/validation scene needs at least {config.views} frames')
    _check_targets(scenes, config.stage, 'train')
    _check_targets(valid, config.stage, 'validation')
    rank, world = int(os.environ.get('RANK', 0)), int(os.environ.get('WORLD_SIZE', 1))
    distributed = world > 1
    if distributed:
        local = int(os.environ['LOCAL_RANK'])
        device = f'cuda:{local}'
        torch.cuda.set_device(local)
        dist.init_process_group('nccl')
    run = None
    try:
        torch.manual_seed(config.seed + rank)
        random.seed(config.seed + rank)
        np.random.seed(config.seed + rank)
        if config.init_checkpoint:
            from merm.weights import load_model
            model, spec = load_model(base / config.init_checkpoint, device)
            if spec.backend != config.stage:
                raise ValueError(f'init_checkpoint is a {spec.backend} model but this is the {config.stage} stage')
        else:
            model = build_model(ModelSpec(config.stage, views=config.views), device)
            if config.init_geometry:
                from merm.weights import load_state
                model.ngtformer.geometry_backbone.load_state_dict(load_state(base / config.init_geometry), strict=True)
        model.train()
        objective = ObjectiveModule(model, config)
        if distributed:
            objective = torch.nn.parallel.DistributedDataParallel(objective, device_ids=[int(os.environ['LOCAL_RANK'])])
        parameters = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate, betas=config.betas, weight_decay=config.weight_decay)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step:
            (step+1)/max(1, config.warmup) if step < config.warmup else
            0.5*(1+math.cos(math.pi*(step-config.warmup)/max(1, config.steps-config.warmup))))
        scaler = torch.amp.GradScaler('cuda', enabled=config.precision == 'fp16')
        step = restore(resume, model, optimizer, scheduler, scaler, normalized, rank, world) if resume else 0
        end = min(config.steps, stop_after) if stop_after else config.steps
        if end <= step:
            raise ValueError(f'--stop-after ({end}) must be larger than the resumed step ({step})')
        root = Path(output).absolute()
        if rank == 0:
            root = new_output(output, [*train_paths, *valid_paths])
            write_json(root / 'config.json', normalized)
            if wandb != 'disabled':
                import wandb as wandb_lib
                run = wandb_lib.init(project=wandb_project, name=root.name, dir=str(root), mode=wandb,
                                     config=normalized, resume='allow')
            n_trainable = sum(p.numel() for p in parameters)
            print(f'[{config.stage}] {n_trainable / 1e6:.1f}M trainable parameters, steps {step} -> {end}, '
                  f'world size {world}, output {root}', flush=True)
        if distributed:
            dist.barrier()
        records = []
        dtype = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}[config.precision]
        for index in range(step, end):
            optimizer.zero_grad(set_to_none=True)
            losses = []
            for micro in range(config.accumulation):
                sync = objective.no_sync() if distributed and micro < config.accumulation-1 else nullcontext()
                with sync:
                    batch = get_batch(scenes, config, device)
                    with torch.autocast('cuda', dtype=dtype, enabled=config.precision != 'fp32'):
                        loss = objective(batch) / config.accumulation
                    finite = torch.isfinite(loss).int()
                    if distributed:
                        dist.all_reduce(finite, op=dist.ReduceOp.MIN)
                    if not finite.item():
                        raise FloatingPointError(f'non-finite training loss at step {index+1}')
                    scaler.scale(loss).backward()
                    losses.append(loss.detach().float().item())
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(parameters, config.clip_norm, error_if_nonfinite=True)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            record = {'step': index+1, 'loss': sum(losses), 'grad_norm': float(norm),
                      'lr': optimizer.param_groups[0]['lr']}
            records.append(record)
            if rank == 0 and ((index+1) % config.log_every == 0 or index == step or index+1 == end):
                print(f"step {record['step']}: loss {record['loss']:.5f} grad_norm {record['grad_norm']:.4f} "
                      f"lr {record['lr']:.3e}", flush=True)
            if run is not None:
                run.log({'train/loss': record['loss'], 'train/grad_norm': record['grad_norm'],
                         'train/lr': record['lr']}, step=record['step'])
            if (index+1) % config.checkpoint_every == 0 or index+1 == end:
                state = rng_state()
                states = [None]*world if rank == 0 else None
                if distributed:
                    dist.gather_object(state, states, dst=0)
                else:
                    states = [state]
                if rank == 0:
                    save(root / f'step-{index+1:08d}.pt', model, optimizer, scheduler, scaler, index+1, normalized, states)
                    print(f'saved {root / f"step-{index+1:08d}.pt"}', flush=True)
                if distributed:
                    dist.barrier()
        # Teacher-forced validation loss: the same objective as training, on held-out scenes.
        before_validation = rng_state()
        try:
            random.seed(config.seed + rank)
            torch.manual_seed(config.seed + rank)
            np.random.seed(config.seed + rank)
            validation_loss = torch.zeros((), device=device)
            with torch.no_grad():
                for _ in range(config.validation_batches):
                    batch = get_batch(valid, config, device)
                    with torch.autocast('cuda', dtype=dtype, enabled=config.precision != 'fp32'):
                        validation_loss += objective(batch).float() / config.validation_batches
            if distributed:
                dist.all_reduce(validation_loss)
                validation_loss /= world
            if not torch.isfinite(validation_loss):
                raise FloatingPointError('non-finite validation loss')
        finally:
            restore_rng(before_validation)
        if rank == 0:
            print(f'validation loss (teacher-forced): {float(validation_loss):.5f}', flush=True)
            if run is not None:
                run.log({'val/loss': float(validation_loss)}, step=end)
            write_json(root / 'training.json', {'records': records, 'world_size': world, 'completed_steps': end,
                'validation_teacher_forced_loss': float(validation_loss),
                'validation_batches_per_rank': config.validation_batches})
    finally:
        if run is not None:
            run.finish()
        if distributed:
            dist.destroy_process_group()
