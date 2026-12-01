# Evaluation

`merm evaluate` reconstructs every scene in a manifest and compares it with the scene's ground-truth
mesh. The configs in `configs/eval/` reproduce the protocol of the paper:

| Config | Dataset | Input views (frame indices) |
| --- | --- | --- |
| `gso-4v.json` | GSO, 1030 objects | 16, 17, 26, 27 |
| `gso-8v.json` | GSO, 1030 objects | 10, 11, 16, 17, 26, 27, 30, 31 |
| `orb-8v.json` | Stanford-ORB, 42 scenes | 0, 4, 8, 10, 13, 16, 19, 23 |

```bash
merm evaluate --config configs/eval/gso-4v.json --checkpoint local/weights/vecset \
    --backend-root local/backends/hunyuan3d --output runs/eval-gso-4v-vecset
merm evaluate --config configs/eval/orb-8v.json --checkpoint local/weights/slat \
    --backend-root local/backends/trellis2 --output runs/eval-orb-8v-slat
```

## Config fields

| Field | Meaning |
| --- | --- |
| `manifest` | manifest of scenes, relative to the config file |
| `indices` | frames used as input views (the same for every scene) |
| `background` | `white` (default, as in training) or `gray` |
| `postprocess` | SLAT only: `lightweight` fills small holes (perimeter < 0.07); `none`; `full` remeshes |
| `visibility_filter` | restrict CD / F1 to surface visible from the scene's cameras |
| `visibility_resolution` | rasterization resolution for the visibility test |
| `threshold_squared` | F1 threshold τ, applied to squared nearest-neighbor distances |
| `num_samples` | surface samples per mesh; `null` uses max(10 × #faces, 100 000) |
| `seed` | reseeded before every object |

## Metrics

All metrics are computed in the scene frame (objects normalized to `[-0.5, 0.5]^3`), without
alignment or rescaling.

- **Mesh**: CD is the sum of the mean squared nearest-neighbor distances in both directions between
  surface samples of the prediction and the ground truth (`mesh.cd`; the paper reports CD × 10³).
  F1 (`mesh.f1`) is the harmonic mean of precision and recall, where a sample counts if its squared
  distance is below τ = 0.005. With `visibility_filter`, samples are only drawn from faces visible in at
  least one of the scene's frames (rasterized with nvdiffrast), so unobserved surfaces such as the
  bottom of an object do not count.
- **Depth and normal**: both meshes are rendered from all frames of the scene at 518 × 518. AbsRel
  (`rendering.depth_absrel`, the paper reports %) and δ < 1.25 accuracy (`rendering.depth_acc`) use
  pixels covered by both renders. Normal metrics compare normal maps: mean angular error in degrees
  (`rendering.normal_mae`) and PSNR / SSIM / LPIPS of the color-coded normal images.

## Outputs

```text
runs/eval-gso-4v-vecset/
  <id>.ply        reconstructed mesh
  <id>.json       status, error message if any, metrics
  summary.json    requested / succeeded / failed counts, coverage, mean metrics over successful
                  scenes, all per-object records, config and checkpoint hashes
```

A scene fails if reconstruction raises, the mesh is empty (e.g. the VecSet decoder finds no surface) or
any metric is non-finite. Failures are listed in `summary.json`, `mean_over_successful` is the mean over
succeeded scenes only, and `merm evaluate` exits with status 1 if any scene failed, so that a partial
result is not mistaken for a full benchmark run.

## Runtime and sharding

Evaluation runs one object at a time on one GPU: on an H20 about 10 s per GSO object with `slat` and
15 s with `vecset`, including metric rendering. To spread the full GSO set over several GPUs, split the
manifest and run one process per GPU:

```bash
python - <<'EOF'
import json
manifest = json.load(open('local/data/gso/manifest.json'))
config = json.load(open('configs/eval/gso-4v.json'))
for k in range(8):
    json.dump(manifest[k::8], open(f'local/data/gso/manifest-{k}.json', 'w'))
    json.dump({**config, 'manifest': f'data/gso/manifest-{k}.json'}, open(f'local/gso-4v-{k}.json', 'w'))
EOF
for k in $(seq 0 7); do
  CUDA_VISIBLE_DEVICES=$k merm evaluate --config local/gso-4v-$k.json --checkpoint local/weights/vecset \
      --backend-root local/backends/hunyuan3d --output runs/eval-gso-4v-vecset/$k &
done; wait
```

Each shard writes its own `summary.json`; average `mean_over_successful` weighted by `succeeded`.

## Sanity check

On 24 randomly chosen GSO objects (`random.seed(0)`, `gso-4v` protocol) the released weights give:

| Backend | CD × 10³ | F1 | AbsRel (%) | Normal MAE (°) | Normal PSNR |
| --- | --- | --- | --- | --- | --- |
| `slat` | 0.269 | 0.9924 | 0.431 | 7.66 | 27.46 |
| `vecset` | 0.085 | 0.9996 | 0.278 | 6.44 | 29.46 |

These are the same order as the full-benchmark numbers in the paper (CD 0.238 / 0.110, F1 0.9943 /
0.9985 for SpVox / VecSet) but are not a substitute for running the full set.
