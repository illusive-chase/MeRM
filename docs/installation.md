# Installation

MeRM depends on several CUDA extensions from the TRELLIS.2 ecosystem that are compiled from source
against your local PyTorch. Install in this order: PyTorch → xformers → extensions → MeRM.

## Tested configuration

| Component | Version |
| --- | --- |
| OS / compiler | Linux x86-64, GCC 13.3 |
| GPU / driver | NVIDIA H20 (sm_90), driver 535, CUDA toolkit 12.8 (`nvcc` on `PATH`) |
| Python | 3.12 (conda) |
| PyTorch / torchvision | 2.9.1 / 0.24.1 (cu128 wheels) |
| xformers | 0.0.33.post2 |
| nvdiffrast | 0.4.0 |
| o-voxel, cumesh, flex_gemm, trellis2 | [illusive-chase/TRELLIS.2](https://github.com/illusive-chase/TRELLIS.2) `@e6eb282250457680d202bb78d3b4f8a29dd177e8` (cumesh `ccc0ab6`, flex_gemm `6f88cd4`) |

Other combinations of PyTorch ≥ 2.4 and CUDA ≥ 12.1 should work as long as the extensions are compiled
against the same PyTorch you run with. Windows and macOS are not supported.

## Step by step

```bash
conda create -n merm python=3.12 -y
conda activate merm

# PyTorch and xformers. Choose the index URL that matches `nvcc --version`.
pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
pip install xformers==0.0.33.post2 --index-url https://download.pytorch.org/whl/cu128
python -c "import torch, xformers; torch.zeros(1).cuda(); print(torch.__version__, torch.version.cuda)"

# CUDA extensions. --no-build-isolation makes them build against the torch installed above.
pip install ninja
pip install git+https://github.com/NVlabs/nvdiffrast.git@v0.4.0 --no-build-isolation
pip install "git+https://github.com/illusive-chase/TRELLIS.2.git@e6eb282250457680d202bb78d3b4f8a29dd177e8#subdirectory=o-voxel" --no-build-isolation
pip install "git+https://github.com/illusive-chase/TRELLIS.2.git@e6eb282250457680d202bb78d3b4f8a29dd177e8" --no-build-isolation

# MeRM
git clone https://github.com/illusive-chase/MeRM.git
cd MeRM
pip install -e '.[model]'          # add ,dev for pytest / ruff
python -c "import nvdiffrast.torch, o_voxel, cumesh, flex_gemm, trellis2.models, merm; print('ok')"
merm --help
```

The o-voxel install also builds `cumesh` and `flex_gemm` from the illusive-chase forks; this is the
slowest step (several minutes). The `trellis2` package provides the TRELLIS.2 FlexiDualGrid VAE used by
the SLAT backend; the Hunyuan3D-2.1 ShapeVAE used by the VecSet backend is vendored in
`src/merm/_vendor/hunyuan3d_vae` and needs no separate install.

`pip install -e '.[model]'` does not pin torch / torchvision / xformers so that it never replaces the
build the extensions were compiled against. If pip still tries to change them, install MeRM with
`--no-deps` and add the remaining dependencies listed in `pyproject.toml` manually.

## Frozen decoder snapshots

Inference, evaluation and latent preparation need the pretrained autoencoders of the chosen backend.
They are passed explicitly with `--backend-root` and are never downloaded on the fly:

```bash
hf download microsoft/TRELLIS.2-4B --revision af44b45f2e35a493886929c6d786e563ec68364d \
    ckpts/shape_enc_next_dc_f16c32_fp16.json ckpts/shape_enc_next_dc_f16c32_fp16.safetensors \
    ckpts/shape_dec_next_dc_f16c32_fp16.json ckpts/shape_dec_next_dc_f16c32_fp16.safetensors \
    --local-dir local/backends/trellis2          # --backend-root for slat   (1.6 GB)
hf download tencent/Hunyuan3D-2.1 --revision 0b94677654c57bb9a6b6845cd7b704ccf551d327 \
    hunyuan3d-vae-v2-1/config.yaml hunyuan3d-vae-v2-1/model.fp16.ckpt \
    --local-dir local/backends/hunyuan3d         # --backend-root for vecset (0.6 GB)
```

## Other downloads on first use

- The LPIPS metric (evaluation) loads torchvision's VGG16 ImageNet weights into the torch hub cache.
- The normal perceptual loss of the geometry stage (training only) downloads the MatConvNet VGG19
  weights (`imagenet-vgg-verydeep-19.mat`, 535 MB) from vlfeat.org into `$TORCH_HOME/hub/checkpoints`.
  If that host is slow, download the file once by other means and place it there.

## Troubleshooting

- **`No module named 'cv2'` when importing o_voxel** — o-voxel imports OpenCV without declaring it;
  `pip install -e '.[model]'` installs `opencv-python-headless`. Install only one OpenCV package.
- **Extension import errors such as `undefined symbol`** — the extension was built against a different
  torch. Reinstall it with `--no-build-isolation --force-reinstall --no-cache-dir` after fixing torch.
- **`[SPARSE] Conv backend: flex_gemm; Attention backend: xformers`** is printed on import and is
  expected. `SPARSE_ATTN_BACKEND=flash_attn` switches the sparse attention to flash-attn if installed.
- **DDP `EADDRINUSE`** — pass a free `--master-port` to `torchrun`.
