# Scene format

All MeRM commands consume **scenes**: a `scene.json` describing calibrated views of a single object,
in the object's own coordinate frame. Paths are relative to the `scene.json` file.

```json
{
  "schema": "merm.scene.v1",
  "coordinates": "object-opencv",
  "id": "my_object",
  "frames": [
    {
      "image_path": "images/00000.png",
      "fxfycxcy": [555.43, 555.43, 259.0, 259.0],
      "w2c": [[-0.1951, 0.9808, 0.0, 0.0], [0.3269, 0.065, -0.9428, 0.0], [-0.9247, -0.1839, -0.3333, 1.7896], [0, 0, 0, 1]]
    }
  ],
  "mesh": "mesh.ply",
  "slat": "../latents/slat/my_object/slat.npz",
  "vecset": "../latents/vecset/my_object/vecset.npz"
}
```

| Field | Required for | Meaning |
| --- | --- | --- |
| `schema`, `coordinates` | always | must be exactly `merm.scene.v1` and `object-opencv` |
| `id` | always | unique name matching `[A-Za-z0-9_.-]+`; used for output file names |
| `frames[].image_path` | always | RGB or RGBA image (PNG/JPEG) |
| `frames[].fxfycxcy` | always | pinhole intrinsics `fx, fy, cx, cy` **in pixels** of that image |
| `frames[].w2c` | always | 4×4 world-to-camera matrix, OpenCV convention (x right, y down, z forward) |
| `mesh` | evaluation, training, latent preparation | ground-truth mesh (PLY/OBJ) in the same frame |
| `slat` / `vecset` | SLAT / VecSet training | latent produced by `merm data prepare` |

`merm data validate --scene scene.json` checks a scene and prints the number of frames and which
optional entries are present.

## Coordinate frame

MeRM does not estimate or normalize anything at test time: cameras and output mesh share the frame
given in `scene.json`. The models were trained on objects normalized so that the longest side of the
bounding box spans `[-0.5, 0.5]`, centered at the origin, with cameras looking at the origin from the
upper hemisphere (+z up) under randomized distance and field of view. The released GSO renders follow
the same convention (camera distance 1.1–2.2, 50° field of view). Real captures such as Stanford-ORB,
whose cameras are much further away with a narrow field of view, also work as long as the object is
centered and scaled into that cube; quality degrades when the object occupies a very different part of
the volume.

To reconstruct your own captures you need calibrated cameras (from COLMAP, a turntable, etc.)
expressed in such an object-centric frame — MeRM does not do pose estimation or scale recovery.

## Image preprocessing

For each selected frame MeRM:

1. composites RGBA images onto a white (or `--background gray`) background using the alpha channel —
   provide a foreground mask as alpha for best results; RGB images are used as is;
2. resizes to height 518 (width rounded to a multiple of 14) with Lanczos filtering;
3. center-crops to 518×518 and adjusts `fx, fy, cx, cy` accordingly.

Portrait images (height > width) are rejected; pad or crop them first.

## Building a scene from your own metadata

If your images and cameras are already in the right frame but use a different layout,
`merm data images` copies the images into a self-contained package:

```bash
merm data images --scene my_capture/metadata.json --output runs/my_object
merm data validate --scene runs/my_object/scene.json
```

`metadata.json` needs a `frames` list with `image_path`, `fxfycxcy` and `w2c` per frame (same meaning
as above) and optionally an `id` (or `scene_name`).

## Manifests

Evaluation and training read **manifests**: JSON lists of `scene.json` paths, relative to the manifest
file. `merm data unpack` writes one for each released dataset, and `tools/make_split.py` writes train
and validation manifests for training.
