# MeRM: Large Mesh Reconstruction Model via Neural Geometry Tokens (SIGGRAPH Asia 2026, ACM TOG)

#### [Project Page](https://illusive-chase.github.io/MeRM-Homepage/) | [arXiv Paper](http://arxiv.org/abs/2611.35307) | [Weights](https://huggingface.co/illusive-chase/MeRM) | [Data](https://huggingface.co/datasets/illusive-chase/MeRM-Data)

[Kai Ye](https://illusive-chase.github.io/)\*, [Haoru Wang](https://ou524u.github.io/)\*, Zhongyu Shi, Ding Liang, Yan-Pei Cao, [Wenzheng Chen](https://wenzhengchen.github.io/)†, [Baoquan Chen](https://baoquanchen.info/)†

\* equal contribution, † equal advisory

![teaser](assets/teaser.jpg)

MeRM reconstructs a triangle mesh from 4–8 calibrated RGB views in a single feed-forward pass.
A multi-view transformer is first pretrained to predict per-view depth, normal and mask maps; its
intermediate tokens — *Neural Geometry Tokens (NGTs)* — are then read out by *NGTFormer* into the
latent space of a frozen pretrained 3D autoencoder. Two decoders are supported:

| Backend | Latent | Frozen decoder | Mesh extraction |
| --- | --- | --- | --- |
| `slat` (SpVox in the paper) | sparse-voxel structured latent | TRELLIS.2 shape VAE | flexible dual grid |
| `vecset` | 4096 × 64 vector set | Hunyuan3D-2.1 ShapeVAE | marching cubes |

This repository contains inference, evaluation, data preparation and training code for all three
stages (geometry pretraining, SLAT, VecSet), plus the released weights and the GSO / Stanford-ORB
evaluation data.

## Contents

- [Installation](#installation)
- [Download weights and decoders](#download-weights-and-decoders)
- [Inference on your own images](#inference-on-your-own-images)
- [Evaluation on GSO and Stanford-ORB](#evaluation-on-gso-and-stanford-orb)
- [Training](#training)
- [Licenses](#licenses) · [Citation](#citation)

Further details: [docs/installation.md](docs/installation.md), [docs/data.md](docs/data.md),
[docs/datasets.md](docs/datasets.md), [docs/evaluation.md](docs/evaluation.md),
[docs/training.md](docs/training.md).

## Installation

Linux with an NVIDIA GPU and a CUDA toolkit (`nvcc`) that matches your PyTorch build is required;
the TRELLIS.2 extensions are compiled from source. The commands below were tested with Python 3.12,
PyTorch 2.9.1 + CUDA 12.8, xformers 0.0.33.post2, GCC 13 on NVIDIA H20 GPUs.

```bash
conda create -n merm python=3.12 -y
conda activate merm

# 1. PyTorch + xformers (pick the wheels that match your CUDA toolkit)
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install xformers==0.0.33.post2 --index-url https://download.pytorch.org/whl/cu128
python -c "import torch, xformers; torch.zeros(1).cuda()"

# 2. CUDA extensions (compiled against the torch above)
pip install ninja
pip install git+https://github.com/NVlabs/nvdiffrast.git@v0.4.0 --no-build-isolation
pip install "git+https://github.com/illusive-chase/TRELLIS.2.git@e6eb282250457680d202bb78d3b4f8a29dd177e8#subdirectory=o-voxel" --no-build-isolation  # also builds cumesh + flex_gemm
pip install "git+https://github.com/illusive-chase/TRELLIS.2.git@e6eb282250457680d202bb78d3b4f8a29dd177e8" --no-build-isolation

# 3. MeRM
git clone https://github.com/illusive-chase/MeRM.git
cd MeRM
pip install -e '.[model]'
python -c "import nvdiffrast.torch, o_voxel, cumesh, flex_gemm, trellis2.models, merm; print('ok')"
```

See [docs/installation.md](docs/installation.md) for version notes and troubleshooting. All
commands below are run from the repository root; downloaded files go to `local/` (git-ignored).

## Download weights and decoders

MeRM weights are hosted at [illusive-chase/MeRM](https://huggingface.co/illusive-chase/MeRM) and pinned
by revision and per-file SHA256 in [`resources/catalog.json`](resources/catalog.json):

```bash
merm resources --name slat     --destination local/weights   # -> local/weights/slat     (4.1 GB)
merm resources --name vecset   --destination local/weights   # -> local/weights/vecset   (3.8 GB)
merm resources --name geometry --destination local/weights   # -> local/weights/geometry (0.8 GB, only needed for training)
```

Each backend also needs its frozen pretrained autoencoder, downloaded from the original authors:

```bash
# SLAT backend: TRELLIS.2 shape VAE (MIT)
hf download microsoft/TRELLIS.2-4B --revision af44b45f2e35a493886929c6d786e563ec68364d \
    ckpts/shape_enc_next_dc_f16c32_fp16.json ckpts/shape_enc_next_dc_f16c32_fp16.safetensors \
    ckpts/shape_dec_next_dc_f16c32_fp16.json ckpts/shape_dec_next_dc_f16c32_fp16.safetensors \
    --local-dir local/backends/trellis2
# VecSet backend: Hunyuan3D-2.1 ShapeVAE (Tencent Hunyuan 3D 2.1 Community License)
hf download tencent/Hunyuan3D-2.1 --revision 0b94677654c57bb9a6b6845cd7b704ccf551d327 \
    hunyuan3d-vae-v2-1/config.yaml hunyuan3d-vae-v2-1/model.fp16.ckpt \
    --local-dir local/backends/hunyuan3d
```

These directories are passed as `--backend-root`; MeRM never downloads them implicitly.

## Inference on your own images

MeRM is a *reconstruction* model: it needs calibrated images of an object, with cameras in the object's
coordinate frame. Describe the capture as a `scene.json` (full spec in [docs/data.md](docs/data.md)):

```json
{
  "schema": "merm.scene.v1",
  "coordinates": "object-opencv",
  "id": "my_object",
  "frames": [
    {"image_path": "images/00000.png", "fxfycxcy": [555.4, 555.4, 259.0, 259.0], "w2c": [[1,0,0,0],[0,1,0,0],[0,0,1,1.6],[0,0,0,1]]}
  ]
}
```

- `fxfycxcy` are pinhole intrinsics in pixels; `w2c` is an OpenCV (x right, y down, z forward) world-to-camera matrix.
- The object should be centered at the origin and fit inside `[-0.5, 0.5]^3`; mesh output is in the same frame.
- Images are composited onto white using their alpha channel, so RGBA images with a foreground mask work best.
  Images are resized to height 518 and center-cropped to 518×518 (intrinsics are adjusted accordingly).

Then reconstruct with the views you want to use (the released models are trained with 8 views and work
with other view counts, e.g. 4 or 24):

```bash
merm data validate --scene path/to/scene.json
merm infer --scene path/to/scene.json --indices 0 4 8 10 13 16 19 23 \
    --checkpoint local/weights/vecset --backend-root local/backends/hunyuan3d --output runs/my_object-vecset
merm infer --scene path/to/scene.json --indices 0 4 8 10 13 16 19 23 \
    --checkpoint local/weights/slat --backend-root local/backends/trellis2 --output runs/my_object-slat
```

Each run writes `mesh.ply` and `run.json` (inputs, checkpoint hash, timing). On an H20, 4-view
reconstruction of a GSO object takes about 4 s with `slat` and 13 s with `vecset` (most of it in
mesh decoding). To try it on released data first, download and unpack Stanford-ORB as described
below and run, for example, on `local/data/orb/scenes/baking_scene001/scene.json`.

## Evaluation on GSO and Stanford-ORB

The rendered GSO (1030 objects × 32 views, 518²) and Stanford-ORB (42 scenes, 68–76 real
captures, 2048²) evaluation sets are released as `.torch` packs in
[illusive-chase/MeRM-Data](https://huggingface.co/datasets/illusive-chase/MeRM-Data) (2.2 GB).
Unpacking writes plain PNG images, `scene.json` files and ground-truth meshes (~7 GB in total):

```bash
merm resources --name gso_full --destination local/packs
merm resources --name orb_eval --destination local/packs
merm data unpack --source local/packs/gso --output local/data/gso   # ~20 min on one CPU core
merm data unpack --source local/packs/orb --output local/data/orb   # ~10 min
```

Evaluation configs follow the paper protocol (white background, visibility-filtered CD / F1 with
τ = 0.005, depth and normal metrics rendered from all frames of each scene):

| Config | Input views | Used in the paper for |
| --- | --- | --- |
| [`configs/eval/gso-4v.json`](configs/eval/gso-4v.json) | GSO frames 16, 17, 26, 27 | GSO comparison (V = 4) |
| [`configs/eval/gso-8v.json`](configs/eval/gso-8v.json) | GSO frames 10, 11, 16, 17, 26, 27, 30, 31 | sparse vs. dense views (V = 8) |
| [`configs/eval/orb-8v.json`](configs/eval/orb-8v.json) | ORB frames 0, 4, 8, 10, 13, 16, 19, 23 | real-world evaluation (V = 8) |

```bash
merm evaluate --config configs/eval/gso-4v.json --checkpoint local/weights/vecset \
    --backend-root local/backends/hunyuan3d --output runs/eval-gso-4v-vecset
merm evaluate --config configs/eval/gso-4v.json --checkpoint local/weights/slat \
    --backend-root local/backends/trellis2 --output runs/eval-gso-4v-slat
```

On an H20 each GSO object takes about 10 s (`slat`) or 15 s (`vecset`) including metric rendering, so
the full set takes 3–4 GPU-hours per backend; [docs/evaluation.md](docs/evaluation.md) shows how to
shard it across GPUs. The output directory contains one mesh and one
JSON per object plus `summary.json`. Failed objects are kept in the denominator and listed there, and
`merm evaluate` exits non-zero if any object fails. CD is reported in raw units in the JSON files (the
paper reports CD × 10³). See [docs/evaluation.md](docs/evaluation.md) for metric definitions.

## Training

Training has three stages that share one entry point, `merm train`:

1. **geometry** — the NGT encoder, a 24-layer multi-view transformer supervised with depth / normal /
   mask maps rendered on the fly from ground-truth meshes.
2. **slat** and 3. **vecset** — NGTFormer, trained with the stage-1 encoder frozen, to regress latents
   precomputed by the frozen TRELLIS.2 / Hunyuan3D-2.1 encoders.

Training data are scenes in the same `scene.json` format, with a `mesh` entry for stage 1 and a
`slat` or `vecset` latent for stages 2/3. The paper uses 160K Objaverse objects (TRELLIS curation),
rendered with 24 views each; that render set is not redistributed. To train on your own data:

```bash
# 1. encode latents for each training scene (needs the backend snapshots above)
merm data prepare --stage slat   --scene <scene.json> --backend-root local/backends/trellis2  --output local/latents/slat/<id>
merm data prepare --stage vecset --scene <scene.json> --backend-root local/backends/hunyuan3d --output local/latents/vecset/<id>
# 2. attach latents and split train / validation at the object level
python tools/make_split.py --scenes <manifest.json> --latents local/latents --output local/split --validation 256
# 3. train (configs/train/*.json read local/split/{train,validation}.json), e.g. on 8 GPUs
torchrun --nproc-per-node=8 -m merm.cli train --config configs/train/slat.json --output runs/train-slat --wandb online
```

A smoke test that trains each stage for a few steps on four GSO objects (one held out) checks that the
whole pipeline runs, including resuming, multi-GPU training, offline W&B logging and exporting a
checkpoint for inference:

```bash
for id in $(python -c "import json; print(' '.join(p.split('/')[1] for p in json.load(open('local/data/gso/manifest.json'))[:4]))"); do
  merm data prepare --stage slat   --scene local/data/gso/scenes/$id/scene.json --backend-root local/backends/trellis2  --output local/latents/slat/$id
  merm data prepare --stage vecset --scene local/data/gso/scenes/$id/scene.json --backend-root local/backends/hunyuan3d --output local/latents/vecset/$id
done
python tools/make_split.py --scenes local/data/gso/manifest.json --latents local/latents --output local/smoke --validation 1 --require slat vecset

merm train --config configs/smoke/geometry.json --output runs/smoke-geometry --stop-after 5 --wandb offline
merm train --config configs/smoke/slat.json     --output runs/smoke-slat     --stop-after 5 --wandb offline
merm train --config configs/smoke/slat.json     --output runs/smoke-slat-resumed --resume runs/smoke-slat/step-00000005.pt
torchrun --nproc-per-node=2 --master-port=29571 -m merm.cli train --config configs/smoke/vecset.json --output runs/smoke-vecset-ddp --stop-after 3
merm export-model --checkpoint runs/smoke-slat-resumed/step-00000007.pt --output runs/smoke-slat-model
```

See [docs/training.md](docs/training.md) for the recipe, config fields, memory requirements and checkpoints.

## Licenses

MeRM code and weights are released under the [MIT license](LICENSE). The **VecSet backend is
additionally subject to the [Tencent Hunyuan 3D 2.1 Community License](src/merm/_vendor/hunyuan3d_vae/LICENSE)**,
because it regresses latents of, and decodes with, the Hunyuan3D-2.1 ShapeVAE (vendored in
`src/merm/_vendor/hunyuan3d_vae`). That license excludes the EU, the UK and South Korea, among other
terms. GSO renders are derived from Google Scanned Objects (CC BY 4.0) and Stanford-ORB data from the
Stanford-ORB benchmark. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for all components.

## Citation

If you find MeRM useful in your research, please consider citing our paper.

```bibtex
@article{ye2026merm,
  title={MeRM: Large Mesh Reconstruction Model via Neural Geometry Tokens},
  author={Ye, Kai and Wang, Haoru and Shi, Zhongyu and Liang, Ding and Cao, Yan-Pei and Chen, Wenzheng and Chen, Baoquan},
  journal={ACM Transactions on Graphics (TOG)},
  volume={45},
  number={6},
  pages={1--16},
  year={2026},
  publisher={ACM, New York, NY, USA}
}
```

## Acknowledgements

MeRM builds on [TRELLIS.2](https://github.com/microsoft/TRELLIS.2), [Hunyuan3D-2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1),
[nvdiffrast](https://github.com/NVlabs/nvdiffrast) and [FlexiCubes](https://github.com/nv-tlabs/FlexiCubes).
This work was supported by the National Natural Science Foundation of China (Project Number 62595772).
