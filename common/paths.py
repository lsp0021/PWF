"""Resolve dataset, checkpoint and output paths for each fold."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDS = (1, 2, 3, 4, 5)
DEFAULT_FOLD = 2
DATA_ROOT = ROOT / 'dataset'
RESULT_ROOT = ROOT / 'output'
CIEN_DIR = 'CIEN'
MOBILENET_DIR = 'MobileNetV3_Large'
APN_DIR = 'APN'
CHECKPOINT_STAGES = {
    'cien_checkpoint': CIEN_DIR,
    'rgb_checkpoint': MOBILENET_DIR,
    'apn_checkpoint': APN_DIR,
}


def dataset_for_fold(path, fold):
    """Accept the dataset root, its 5fold subdirectory or one selected split."""
    root = Path(path or os.environ.get('DATASET_PATH') or DATA_ROOT).expanduser().resolve()
    if (root / '5fold').is_dir():
        root = root / '5fold'

    name = root.name.lower().removeprefix('fold')
    if name in {str(value) for value in FOLDS}:
        named_fold = int(name)
        if fold is not None and fold != named_fold:
            raise ValueError(f'--fold {fold} does not match the dataset directory: {root}')
        return root, named_fold

    fold = fold or DEFAULT_FOLD
    if (root / 'pig_data.csv').is_file():
        return root, fold
    return root / str(fold), fold


def run_output(path, default_root, fold, *, fold_requested):
    path = path or os.environ.get('OUTPUT_PATH')
    if not path:
        return (default_root / str(fold)).resolve()
    root = Path(path).expanduser().resolve()
    if not fold_requested:
        return root
    if root.name in {str(value) for value in FOLDS}:
        if root.name != str(fold):
            raise ValueError(f'--fold {fold} does not match the output directory: {root}')
        return root
    return root / str(fold)


def resolve_checkpoint_root(root=None):
    return Path(root or os.environ.get('CHECKPOINT_ROOT') or RESULT_ROOT).expanduser().resolve()


def checkpoint_for_fold(stage, fold, root=None):
    if fold not in FOLDS:
        raise ValueError(f'Invalid fold {fold}. Choose a fold from 1 to 5.')
    return resolve_checkpoint_root(root) / str(fold) / stage / 'model' / 'best.pth'


def checkpoints_for_fold(fold, root=None):
    return {name: checkpoint_for_fold(stage, fold, root) for name, stage in CHECKPOINT_STAGES.items()}


def add_checkpoint_root_argument(parser):
    parser.add_argument(
        '--checkpoint-root',
        '--checkpoint_root',
        type=Path,
        help='Weights by fold (default: CHECKPOINT_ROOT or ./output)',
    )


def add_checkpoint_arguments(parser):
    add_checkpoint_root_argument(parser)
    parser.add_argument('--cien-checkpoint', type=Path)
    parser.add_argument('--rgb-checkpoint', type=Path)
    parser.add_argument('--apn-checkpoint', type=Path)


def resolve_checkpoints(args):
    defaults = checkpoints_for_fold(args.fold, args.checkpoint_root)
    return {name: (getattr(args, name) or path).expanduser().resolve() for name, path in defaults.items()}
