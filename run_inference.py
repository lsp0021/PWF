"""Inference-only CIEN -> ordered contours -> RGB weight -> APN pipeline."""

import argparse
import json
from pathlib import Path
from uuid import uuid4

from common.loader_options import add_loader_options, validate_loader_options
from common.paths import (
    FOLDS,
    RESULT_ROOT,
    add_checkpoint_arguments,
    dataset_for_fold,
    resolve_checkpoints,
    run_output,
)
from inference.pipeline import STAGES, execute


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--start', choices=['images', 'ordered'], default='images')
    p.add_argument('--fold', type=int, choices=FOLDS, help='Fold to evaluate; defaults to 2')
    p.add_argument(
        '--dataset_path',
        '--dataset-path',
        dest='dataset_path',
        type=Path,
        help='Dataset root, 5fold directory or selected fold (default: DATASET_PATH or ./dataset)',
    )
    p.add_argument(
        '--images',
        '--image_root',
        '--image-root',
        dest='images',
        type=Path,
        help='Override test image directory or root containing test/; defaults to dataset_path/test',
    )
    p.add_argument('--contours', type=Path, help='COCO JSON; default depends on --start')
    p.add_argument('--metadata-csv', type=Path, help='CSV for image/pig/date identity and true weight labels')
    p.add_argument(
        '--output',
        '--output_path',
        '--output-path',
        dest='output',
        type=Path,
        help='Inference output root (default: OUTPUT_PATH or ./output/inference_runs/<fold>)',
    )
    add_checkpoint_arguments(p)
    p.add_argument('--device', default='cuda:0', help='cpu or cuda:N; CIEN images entry requires CUDA')
    add_loader_options(p)
    p.add_argument(
        '--cien-prefetch-threads',
        type=int,
        default=0,
        help='CIEN image loading threads when --num-workers is 0 (default: %(default)s)',
    )
    p.add_argument('--horizons', type=int, nargs='+', default=list(range(1, 29)))
    p.add_argument(
        '--history-end',
        help='Evaluate windows ending on YYYY-MM-DD (default: all eligible test windows)',
    )
    p.add_argument(
        '--check', action='store_true', help='Validate input paths and print plan without importing models'
    )
    return p


def main():
    args = parser().parse_args()
    fold_requested = args.fold is not None
    args.dataset_path, args.fold = dataset_for_fold(args.dataset_path, args.fold)
    if not args.dataset_path.is_dir():
        raise FileNotFoundError(f'Dataset root does not exist: {args.dataset_path}')
    args.images = (args.images or args.dataset_path / 'test').expanduser().resolve()
    # Accept the test directory itself or its parent.
    if (args.images / 'test').is_dir():
        args.images = args.images / 'test'
    args.metadata_csv = args.metadata_csv or args.dataset_path / 'pig_data.csv'
    args.output = run_output(
        args.output, RESULT_ROOT / 'inference_runs', args.fold, fold_requested=fold_requested
    )
    args.metadata_csv = args.metadata_csv.expanduser().resolve()
    for name, checkpoint in resolve_checkpoints(args).items():
        setattr(args, name, checkpoint)
    if args.start == 'images':
        if args.contours is not None:
            raise ValueError('--contours is only supported with --start ordered')
        contours = None
    else:
        contours = (args.contours or args.dataset_path / 'test_annotations.json').expanduser().resolve()
    validate_loader_options(args)
    if args.cien_prefetch_threads < 0:
        raise ValueError('--cien-prefetch-threads must be nonnegative')
    if args.num_workers and args.cien_prefetch_threads:
        raise ValueError('Use --num-workers 0 with --cien-prefetch-threads')
    if any(h < 1 or h > 28 for h in args.horizons):
        raise ValueError('Horizons must be within 1..28')
    if args.history_end:
        from datetime import date

        date.fromisoformat(args.history_end)
    if not args.images.is_dir():
        raise FileNotFoundError(args.images)
    required = [args.rgb_checkpoint, args.apn_checkpoint]
    required.append(args.dataset_path / 'test_annotations.json')
    required.append(args.cien_checkpoint if args.start == 'images' else contours)
    if args.metadata_csv:
        required.append(args.metadata_csv)
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    if args.start == 'images' and not args.device.startswith('cuda'):
        raise ValueError(
            'Existing CIEN entry requires CUDA; use --start ordered for CPU inference downstream'
        )
    plan = dict(
        run_id=uuid4().hex,
        start=args.start,
        fold=args.fold,
        window=7,
        dataset_path=str(args.dataset_path),
        images=str(args.images),
        input_contours=None if args.start == 'images' else str(contours.resolve()),
        rgb_checkpoint=str(args.rgb_checkpoint.resolve()),
        apn_checkpoint=str(args.apn_checkpoint.resolve()),
        output=str(args.output),
        device=args.device,
        num_workers=args.num_workers,
        cien_batch_size=args.cien_batch_size,
        mobilenet_batch_size=args.mobilenet_batch_size,
        apn_batch_size=args.apn_batch_size,
        cien_prefetch_threads=args.cien_prefetch_threads,
        horizons=args.horizons,
        history_end=args.history_end,
        forecast_protocol='Rolling forecast from estimated weights to measured targets',
        metadata_csv=str(args.metadata_csv.resolve()),
        cien_checkpoint=str(args.cien_checkpoint),
        stage_paths={
            name: {part: str(args.output / name / part) for part in ('record', 'result')} for name in STAGES
        },
    )
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if args.check:
        return
    execute(args, contours, plan)


if __name__ == '__main__':
    main()
