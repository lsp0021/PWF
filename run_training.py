"""Train CIEN, MobileNet, APN independently or in dependency order."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from common.loader_options import validate_loader_options
from common.paths import (
    APN_DIR,
    CIEN_DIR,
    FOLDS,
    MOBILENET_DIR,
    RESULT_ROOT,
    ROOT,
    dataset_for_fold,
    run_output,
)
from training.options import add_training_options, resolve_hyperparameters

STAGES = {'CIEN': CIEN_DIR, 'mobileNet': MOBILENET_DIR, 'APN': APN_DIR}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=[*STAGES, 'all'], required=True)
    p.add_argument('--fold', type=int, choices=FOLDS, help='Fold to train; defaults to 2')
    p.add_argument(
        '--dataset_path',
        '--dataset-path',
        type=Path,
        help='Dataset root, 5fold directory or selected fold (default: DATASET_PATH or ./dataset)',
    )
    p.add_argument(
        '--image_root',
        '--image-root',
        type=Path,
        help='Optional image directory shared across splits, or containing train/val/test',
    )
    p.add_argument(
        '--output_path',
        '--output-path',
        type=Path,
        help='Training output root (default: OUTPUT_PATH or ./output/<fold>)',
    )
    p.add_argument(
        '--prediction-root',
        type=Path,
        help=f'MobileNet exports for train/val/test (default: {MOBILENET_DIR}/result in the output fold)',
    )
    add_training_options(p)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--cien-init', type=Path)
    p.add_argument('--mobilenet-init', type=Path)
    p.add_argument('--apn-init', type=Path)
    p.add_argument('--model-preset', choices=['default', 'small'], default='default', help='APN model size')
    p.add_argument('--train-samples-per-epoch', type=int, default=0, help='0 visits every training sample')
    p.add_argument('--audit-only', action='store_true')
    p.add_argument(
        '--check',
        action='store_true',
        help='Validate split identities and print commands without writing files or importing models',
    )
    return p


def build_commands(args):
    from training.data import SPLITS, resolve_predictions, split_image_root, split_records

    if args.resume and (args.stage == 'all' or args.audit_only):
        raise ValueError('--resume requires one training stage: CIEN, mobileNet or APN')
    if args.resume and any((args.cien_init, args.mobilenet_init, args.apn_init)):
        raise ValueError('Use either --resume or an initial weights file')
    stages = list(STAGES) if args.stage == 'all' else [args.stage]
    parameters = {stage: resolve_hyperparameters(args, stage) for stage in stages}
    fold_requested = args.fold is not None
    args.dataset_path, args.fold = dataset_for_fold(args.dataset_path, args.fold)
    args.output_path = run_output(args.output_path, RESULT_ROOT, args.fold, fold_requested=fold_requested)
    if args.output_path.is_relative_to(args.dataset_path):
        raise ValueError('Training output must be outside the dataset directory')
    if args.image_root is not None:
        args.image_root = args.image_root.expanduser().resolve()
    if not args.audit_only and args.stage in ('CIEN', 'mobileNet', 'all'):
        for split in SPLITS:
            split_image_root(args.dataset_path, split, args.image_root)
    audit = split_records(args.dataset_path)[2]
    validate_loader_options(args)
    if args.threads < 1 or args.train_samples_per_epoch < 0:
        raise ValueError('Invalid training arguments')
    predictions = (
        args.prediction_root.expanduser().resolve()
        if args.prediction_root
        else args.output_path / MOBILENET_DIR / 'result'
    )
    if args.stage == 'APN':
        for split in SPLITS:
            resolve_predictions(predictions, split)
    commands = []
    for stage in stages:
        params = parameters[stage]
        output = args.output_path / STAGES[stage]
        if args.resume:
            for name in ('model/last.pth', 'record/history.jsonl', 'record/training_run.json'):
                if not (output / name).is_file():
                    raise FileNotFoundError(f'Cannot resume without {output / name}')
        elif output.exists() and any(p.is_file() for p in output.rglob('*')):
            raise FileExistsError(f'Selected stage output must be empty: {output}')
        command = [
            sys.executable,
            '-m',
            'training.train',
            '--stage',
            stage,
            '--dataset_path',
            str(args.dataset_path),
            '--output_path',
            str(output),
            '--epochs',
            str(params.epochs),
            '--log-interval',
            str(args.log_interval),
            '--device',
            args.device,
            '--fold',
            str(args.fold),
            f'--{stage.lower()}-batch-size',
            str(getattr(args, f'{stage.lower()}_batch_size')),
            '--num-workers',
            str(args.num_workers),
            '--threads',
            str(args.threads),
            '--seed',
            str(args.seed),
            '--lr',
            str(params.lr),
            '--weight-decay',
            str(params.weight_decay),
            '--train-samples-per-epoch',
            str(args.train_samples_per_epoch),
        ]
        if args.image_root is not None and stage in ('CIEN', 'mobileNet'):
            command.extend(['--image-root', str(args.image_root)])
        initial = getattr(
            args, {'CIEN': 'cien_init', 'mobileNet': 'mobilenet_init', 'APN': 'apn_init'}[stage]
        )
        if initial:
            if not initial.is_file():
                raise FileNotFoundError(initial)
            command.extend(['--init-checkpoint', str(initial.resolve())])
        if stage == 'APN':
            command.extend(['--prediction-root', str(predictions), '--model-preset', args.model_preset])
        if args.audit_only:
            command.append('--audit-only')
        if args.resume:
            command.append('--resume')
        commands.append(command)
    return commands, audit


def main():
    args = parser().parse_args()
    if args.stage == 'all' and args.audit_only:
        raise ValueError('Audit stages separately; APN audit requires actual MobileNet exports')
    commands, audit = build_commands(args)
    print(
        json.dumps(dict(stage=args.stage, fold=args.fold, split_audit=audit, commands=commands), indent=2),
        flush=True,
    )
    if args.check:
        return
    for command in commands:
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
