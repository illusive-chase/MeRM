# Released datasets: GSO and Stanford-ORB

The evaluation data of the paper are released at
[illusive-chase/MeRM-Data](https://huggingface.co/datasets/illusive-chase/MeRM-Data), pinned in
`resources/catalog.json` (revision `c7711de6077bf280937f96a0bd14e31713c7e20b`, per-file SHA256).

| Catalog name | Directory | Objects | Views per object | Resolution | Download | Unpacked |
| --- | --- | --- | --- | --- | --- | --- |
| `gso_full` | `gso/` | 1030 | 32 | 518 × 518 | 1.5 GB (33 packs) | 4.7 GB |
| `orb_eval` | `orb/` | 42 | 68–76 | 2048 × 2048 | 0.75 GB (2 packs) | 1.9 GB |

- **GSO**: every object of [Google Scanned Objects](https://goo.gle/scanned-objects), normalized to
  `[-0.5, 0.5]^3` and rendered with Blender from 32 upper-hemisphere viewpoints (50° field of view).
- **Stanford-ORB**: the 42 test scenes of [Stanford-ORB](https://stanfordorb.github.io), real
  photographs with foreground masks, scanned ground-truth meshes and calibrated cameras, transformed
  into the same normalized object frame.

Images and masks, cameras and ground-truth meshes are included. SLAT / VecSet latents are not; create
them with `merm data prepare` if you want to train on these objects.

## Download and unpack

```bash
merm resources --name gso_full --destination local/packs     # -> local/packs/gso
merm resources --name orb_eval --destination local/packs     # -> local/packs/orb
merm data unpack --source local/packs/gso --output local/data/gso
merm data unpack --source local/packs/orb --output local/data/orb
```

`merm resources` downloads through the Hugging Face cache, verifies every file's SHA256, and copies it
to the destination (existing files with the right hash are reused). Unpacking is single-threaded and
takes about 20 min (GSO) and 10 min (ORB); it is mostly PNG encoding. Reserve about 16 GB for packs, HF
cache and unpacked data together. Each unpack produces:

```text
local/data/gso/
  manifest.json                 # list of all scene.json paths (written last)
  unpack.json                   # SHA256 of the source packs
  scenes/<id>/scene.json        # merm.scene.v1 (see docs/data.md), with "mesh"
  scenes/<id>/images/00000.png  # RGBA, alpha = foreground mask
  scenes/<id>/mesh.ply          # ground-truth mesh in the scene frame
```

The output directory must not exist. If unpacking is interrupted, delete the directory and run it again;
`manifest.json` is only written after every object succeeded. Object names that are not plain ASCII are
mapped to a stable `object-<sha256>` id; the original name is kept as `source_key` in `scene.json`.

The `.torch` packs are PyTorch-serialized lists of tensors and are loaded with `weights_only=True`.

## Licenses

GSO renders are derived from Google Scanned Objects (CC BY 4.0). Stanford-ORB data are derived from the
Stanford-ORB benchmark; follow the original dataset's terms. MeRM's MIT license does not cover them.
