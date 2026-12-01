"""Command-line entry point. `merm --help` does not import PyTorch or any CUDA extension."""
import argparse
import json


def main():
    parser = argparse.ArgumentParser(prog='merm', description='MeRM: feed-forward mesh reconstruction from calibrated multi-view images.')
    commands = parser.add_subparsers(dest='command', required=True, metavar='command')

    resources = commands.add_parser('resources', help='download pinned weights or data packs from Hugging Face')
    resources.add_argument('--catalog', default='resources/catalog.json')
    resources.add_argument('--name', required=True, help='entry in the catalog, e.g. slat, vecset, geometry, gso_full, orb_eval')
    resources.add_argument('--destination', required=True)
    resources.add_argument('--offline', action='store_true', help='only reuse local files or the HF cache')

    infer = commands.add_parser('infer', help='reconstruct a mesh from one calibrated scene (no ground truth needed)')
    infer.add_argument('--scene', required=True, help='path to a merm.scene.v1 scene.json')
    infer.add_argument('--indices', required=True, type=int, nargs='+', help='frame indices to use as input views')
    infer.add_argument('--background', choices=['white', 'gray'], default='white')
    infer.add_argument('--postprocess', choices=['none', 'lightweight', 'full'], default='lightweight',
                       help='SLAT only: hole filling applied to the decoded mesh')
    evaluate = commands.add_parser('evaluate', help='reconstruct and score every scene in an evaluation config')
    evaluate.add_argument('--config', required=True, help='e.g. configs/eval/gso-4v.json')
    for command in [infer, evaluate]:
        command.add_argument('--checkpoint', required=True, help='model directory, e.g. local/weights/slat')
        command.add_argument('--backend-root', required=True,
                             help='frozen decoder snapshot: TRELLIS.2 root for slat, Hunyuan3D-2.1 root for vecset')
        command.add_argument('--output', required=True, help='new output directory (must not exist)')
        command.add_argument('--device', default='cuda:0')

    train = commands.add_parser('train', help='train the geometry, slat or vecset stage')
    train.add_argument('--config', required=True, help='e.g. configs/train/slat.json')
    train.add_argument('--output', required=True, help='new run directory (must not exist)')
    train.add_argument('--resume', help='training checkpoint (step-*.pt) to continue from')
    train.add_argument('--stop-after', type=int, help='stop after this global step (for short runs)')
    train.add_argument('--device', default='cuda:0')
    train.add_argument('--wandb', choices=['disabled', 'offline', 'online'], default='disabled',
                       help='Weights & Biases logging mode (default: disabled)')
    train.add_argument('--wandb-project', default='merm')
    export = commands.add_parser('export-model', help='export model weights from a training checkpoint for inference')
    export.add_argument('--checkpoint', required=True)
    export.add_argument('--output', required=True)

    data = commands.add_parser('data', help='validate scenes, unpack data packs, or prepare training targets')
    data.add_argument('action', choices=['validate', 'images', 'prepare', 'unpack'])
    data.add_argument('--scene', help='scene.json (validate / images / prepare)')
    data.add_argument('--source', help='pack directory (unpack)')
    data.add_argument('--stage', choices=['geometry', 'slat', 'vecset'], help='target to prepare')
    data.add_argument('--output')
    data.add_argument('--backend-root', help='frozen encoder snapshot (prepare --stage slat/vecset)')
    data.add_argument('--device', default='cuda:0')

    args = vars(parser.parse_args())
    command = args.pop('command')
    if command == 'export-model':
        from .weights import export_training
        export_training(**args)
    elif command == 'infer':
        from .inference import infer
        args['scene_path'] = args.pop('scene')
        infer(**args)
    elif command == 'evaluate':
        from .evaluation import evaluate
        args['config_path'] = args.pop('config')
        result = evaluate(**args)
        if result['failed']:
            parser.exit(1, f'{result["failed"]} scene(s) failed; see summary.json in the output directory\n')
    elif command == 'train':
        from .training.loop import train
        args['config_path'] = args.pop('config')
        train(**args)
    elif command == 'resources':
        from .resources import fetch
        fetch(**args)
    else:
        from .data import load_scene, prepare, prepare_images
        action = args.pop('action')
        source = args.pop('source')
        if action == 'unpack':
            if not source or not args['output']:
                parser.error('data unpack needs --source and --output')
            from .packed import unpack
            unpack(source, args['output'])
            return
        if not args['scene']:
            parser.error(f'data {action} needs --scene')
        args['scene_path'] = args.pop('scene')
        if action == 'validate':
            scene = load_scene(args['scene_path'])
            print(json.dumps({'id': scene['id'], 'frames': len(scene['frames']),
                              **{k: k in scene for k in ['mesh', 'slat', 'vecset']}}))
        elif action == 'images':
            if not args['output']:
                parser.error('data images needs --output')
            prepare_images(args['scene_path'], args['output'])
        else:
            if not args['stage'] or not args['output'] or (args['stage'] != 'geometry' and not args['backend_root']):
                parser.error('data prepare needs --stage and --output, and --backend-root for slat/vecset')
            prepare(**args)


if __name__ == '__main__':
    main()
