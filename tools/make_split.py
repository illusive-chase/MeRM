"""Attach prepared latents to scenes and write train / validation manifests.

Typical use, after `merm data unpack` and `merm data prepare --stage slat|vecset` for each scene:

    python tools/make_split.py --scenes local/data/gso/manifest.json \
        --latents local/latents --output local --validation 16

For every scene listed in --scenes this writes `<output>/scenes/<id>/scene.json` (a copy of the
original scene whose image and mesh paths point back to the unpacked data, plus `slat` / `vecset`
entries for any `<latents>/<stage>/<id>/<stage>.npz` that exists) and two manifests,
`<output>/train.json` and `<output>/validation.json`, split at the object level.
"""
import argparse
import json
import os
from pathlib import Path
import random


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--scenes', type=Path, required=True, help='manifest of unpacked scenes (merm data unpack)')
    parser.add_argument('--latents', type=Path, help='directory with <stage>/<id>/<stage>.npz from merm data prepare')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--validation', type=int, required=True, help='number of objects held out for validation')
    parser.add_argument('--limit', type=int, help='only use the first N scenes (after shuffling)')
    parser.add_argument('--require', choices=['slat', 'vecset'], nargs='*', default=[],
                        help='drop scenes without these latents')
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    entries = json.loads(args.scenes.read_text())
    random.Random(args.seed).shuffle(entries)
    out_scenes = args.output / 'scenes'
    written = []
    for entry in entries:
        source = (args.scenes.parent / entry).resolve()
        scene = json.loads(source.read_text())
        target_dir = out_scenes / scene['id']
        relative = lambda p: os.path.relpath((source.parent / p).resolve(), target_dir.resolve())
        for frame in scene['frames']:
            frame['image_path'] = relative(frame['image_path'])
        if 'mesh' in scene:
            scene['mesh'] = relative(scene['mesh'])
        for stage in ['slat', 'vecset']:
            latent = args.latents / stage / scene['id'] / f'{stage}.npz' if args.latents else None
            if latent is not None and latent.is_file():
                scene[stage] = os.path.relpath(latent.resolve(), target_dir.resolve())
        if any(stage not in scene for stage in args.require):
            continue
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / 'scene.json').write_text(json.dumps(scene, indent=2) + '\n')
        written.append(str((target_dir / 'scene.json').relative_to(args.output)))
        if args.limit and len(written) == args.limit:
            break
    if len(written) <= args.validation:
        raise SystemExit(f'only {len(written)} usable scenes, cannot hold out {args.validation} for validation')
    (args.output / 'validation.json').write_text(json.dumps(written[:args.validation], indent=2) + '\n')
    (args.output / 'train.json').write_text(json.dumps(written[args.validation:], indent=2) + '\n')
    print(f'{len(written) - args.validation} train / {args.validation} validation scenes -> {args.output}')


if __name__ == '__main__':
    main()
