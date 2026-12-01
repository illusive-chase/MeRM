# Training

MeRM is trained in three stages with one entry point, `merm train --config <json> --output <run dir>`.

| Stage | Trains | Supervision | Init | Config |
| --- | --- | --- | --- | --- |
| `geometry` | NGT encoder (24-layer multi-view transformer + 4-layer per-view header), 202M params | depth / normal / mask maps rendered on the fly from the GT mesh | scratch | `configs/train/geometry.json` |
| `slat` | NGTFormer aggregator + occupancy filter, 895M params | SLAT latents of the TRELLIS.2 shape encoder (MSE) + voxel occupancy (BCE) | frozen stage-1 encoder | `configs/train/slat.json` |
| `vecset` | NGTFormer aggregator with 4096 learnable queries, 799M params | VecSet latents of the Hunyuan3D-2.1 ShapeVAE (Sinkhorn OT) | frozen stage-1 encoder | `configs/train/vecset.json` |

The two decoder stages are independent of each other; both start from the same stage-1 weights
(`init_geometry`, by default the released `local/weights/geometry`).

## Recipe

`configs/train/*.json` follow the paper (Supp., Training Details):

- AdamW, lr 4 × 10⁻⁴, betas (0.9, 0.95), weight decay 0.05, gradient clipping at 1.0
- 3 000 linear warm-up steps, cosine decay, 100 000 steps per stage, bf16 autocast
- per-GPU batch 8 (geometry) / 16 (slat, vecset); 8 GPUs → global batch 64 / 128
- V = 8 input views sampled at random per training instance from the object's frames
- geometry loss: 1.0 · depth L2 + 0.5 · normal angular L1 + 0.5 · normal perceptual (VGG19) + 1.0 · mask MSE
- slat loss: 0.04 · latent MSE + 0.4 · occupancy BCE; vecset loss: Sinkhorn OT with ε = 1, 10 iterations

The released weights were trained with this recipe in the original research codebase; this repository
reimplements the training loop, so curves will not match those runs step for step.

Peak GPU memory at these batch sizes is about 44 GB (geometry) and 21 GB (slat, vecset) per GPU;
lower `batch_size` and raise `accumulation` to keep the same global batch on smaller GPUs.

## Training data

A training scene is a `scene.json` (see [data.md](data.md)) with

- several views (at least `views`, i.e. 8) of a single object normalized into `[-0.5, 0.5]^3`, rendered
  on a white background with alpha masks, at 518 × 518 or larger;
- a `mesh` entry for the geometry stage — depth, normal and mask targets are rendered from it with
  nvdiffrast at every step, so no target maps need to be stored;
- a `slat` or `vecset` entry for the decoder stages, produced by `merm data prepare`.

The paper uses 160K objects from the TRELLIS-curated Objaverse subset with a pool of 24 views per object
(upper hemisphere, random distance and field of view, HDRI lighting). These renders are not
redistributed; any renderer that produces images and cameras in the scene format works.

### 1. Encode latents

```bash
merm data prepare --stage slat   --scene <scene.json> --backend-root local/backends/trellis2  --output local/latents/slat/<id>
merm data prepare --stage vecset --scene <scene.json> --backend-root local/backends/hunyuan3d --output local/latents/vecset/<id>
```

Each call encodes the scene's mesh once (a few seconds per object on a GPU) and writes
`<output>/slat.npz` or `<output>/vecset.npz`. SLAT uses a 16³ coarse grid (×16 = 256³ dual grid);
VecSet samples 81 920 surface points and encodes them into 4096 × 64 latents. For large datasets, run
several of these in parallel, one per GPU.

### 2. Split and attach latents

```bash
python tools/make_split.py --scenes <all-scenes manifest.json> --latents local/latents \
    --output local/split --validation 256 --require slat vecset
```

This writes `local/split/scenes/<id>/scene.json` (pointing to the original images and mesh, plus the
latents found under `--latents`) and object-level disjoint `local/split/train.json` /
`local/split/validation.json`. Training refuses manifests that share scene ids, or scenes that lack the
target the stage needs.

### 3. Train

`configs/train/*.json` read `local/split/{train,validation}.json` by default; change `train_manifest` /
`validation_manifest` (relative to the config file) if your split lives elsewhere. Then:

```bash
torchrun --nproc-per-node=8 --master-port=29571 -m merm.cli train \
    --config configs/train/geometry.json --output runs/train-geometry --wandb online
merm export-model --checkpoint runs/train-geometry/step-00100000.pt --output local/weights/my-geometry
# point init_geometry in configs/train/{slat,vecset}.json at local/weights/my-geometry, then
torchrun --nproc-per-node=8 --master-port=29571 -m merm.cli train \
    --config configs/train/slat.json --output runs/train-slat --wandb online
```

Single-GPU training works without `torchrun` (`merm train --config ...`). Each run directory contains
`config.json`, checkpoints `step-XXXXXXXX.pt` every `checkpoint_every` steps and at the end, and
`training.json` with per-step loss / gradient norm / learning rate and a teacher-forced validation loss
computed at the end of the run.

### Logging

`--wandb offline` writes a W&B run under `<run dir>/wandb/` (upload later with `wandb sync`);
`--wandb online` logs live to `--wandb-project` (default `merm`). The default is no W&B at all. Loss,
gradient norm and learning rate are also printed every `log_every` steps.

### Resuming and exporting

```bash
merm train --config configs/train/slat.json --output runs/train-slat-2 --resume runs/train-slat/step-00050000.pt
merm export-model --checkpoint runs/train-slat-2/step-00100000.pt --output local/weights/my-slat
merm infer --checkpoint local/weights/my-slat ...
```

Training checkpoints store model, optimizer, scheduler, grad scaler, step and every rank's RNG state.
Resuming requires the identical config and world size and writes to a new run directory. `export-model`
keeps only the model weights, as sharded safetensors with SHA256 index, the format of the released
weights.

## Config fields

| Field | Meaning |
| --- | --- |
| `stage` | `geometry`, `slat` or `vecset` |
| `train_manifest`, `validation_manifest` | manifests, relative to the config file |
| `steps`, `warmup` | total optimizer steps; linear warm-up steps before cosine decay |
| `batch_size`, `accumulation` | per-GPU batch; gradient accumulation steps |
| `learning_rate`, `weight_decay`, `betas`, `clip_norm` | AdamW and gradient clipping |
| `precision` | `bf16` (default), `fp16` (with grad scaling) or `fp32` |
| `views` | input views per training instance |
| `checkpoint_every`, `log_every` | checkpoint / console + W&B logging interval |
| `init_geometry` | stage-1 weights loaded into the (frozen) encoder of slat / vecset |
| `init_checkpoint` | full weights of the same stage to fine-tune from |
| `geometry_loss` | geometry-stage loss weights: `depth_l1`, `depth_l2`, `normal_l1`, `normal_angular_l1`, `normal_perceptual`, `normal_lpips`, `mask_l1`, `mask_mse` |
| `loss_type`, `sinkhorn_epsilon`, `sinkhorn_iters` | vecset loss: `sinkhorn` (default) or `mse` |
| `validation_batches` | batches per rank for the final validation loss |
| `seed` | base seed (rank is added) |

## Smoke test

`configs/smoke/*.json` keep the full architecture but use batch 1 and 7 steps, reading
`local/smoke/{train,validation}.json`. The README lists the commands that build that split from four GSO
objects and exercise every stage, resuming, two-GPU DDP, offline W&B and export. A smoke run only shows
that the pipeline works end to end; with a handful of objects the loss is noisy and says nothing about
convergence.

Data loading is a simple single-process loop (images are decoded and preprocessed each step), which is
fine for a few GPUs but may become the bottleneck for large-scale training on fast GPUs.
