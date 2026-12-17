"""Run CIEN and its bounded, concurrent contour-order correction pipeline."""

import json
import os
import sys
from pathlib import Path

from common.artifacts import (
    artifact,
    run_logged,
    stage_paths,
    write_record,
)
from common.loader_options import CIEN_BATCH_SIZE, NUM_WORKERS
from common.paths import CIEN_DIR, ROOT


def run(
    image_root,
    checkpoint,
    output_dir,
    device='cuda:0',
    metadata_csv=None,
    run_id=None,
    *,
    num_workers=NUM_WORKERS,
    prefetch_threads=0,
    batch_size=CIEN_BATCH_SIZE,
):
    from uuid import uuid4

    if batch_size < 1 or num_workers < 0:
        raise ValueError('batch_size must be positive and num_workers must be nonnegative')
    if not device.startswith('cuda'):
        raise ValueError('CIEN image inference requires CUDA')
    output = stage_paths(output_dir)
    checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
    ordered = output.result / 'ordered_contours.json'
    timing_path = output.record / 'extraction_throughput.json'
    device_id = device.split(':', 1)[1] if ':' in device else '0'
    command = [
        sys.executable,
        '-m',
        'CIEN.extract_contours',
        '--image_dir',
        str(image_root),
        '--checkpoint',
        str(checkpoint),
        '--output_dir',
        str(output.result),
        '--device',
        device_id,
        '--num-workers',
        str(num_workers),
        '--prefetch-threads',
        str(prefetch_threads),
        '--cien-batch-size',
        str(batch_size),
        '--timing-output',
        str(timing_path),
    ]
    environment = os.environ.copy()
    # Each worker gets one CPU compute thread; avoid eight nested BLAS thread pools.
    for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        environment[name] = '1'
    log_path = output.record / 'inference.log'
    print(f'Running CIEN batch_size={batch_size} num_workers={num_workers} log={log_path}', flush=True)
    run_logged(command, cwd=ROOT, env=environment, log_path=log_path)
    if not ordered.is_file():
        raise FileNotFoundError(f'CIEN did not produce corrected contours: {ordered}')
    write_record(
        output.record / 'inference_run.json',
        {
            'run_id': run_id or uuid4().hex,
            'stage': CIEN_DIR,
            'status': 'complete',
            'start': 'images',
            'network_status': 'complete',
            'order_fix_status': 'complete',
            'postprocessing': 'bounded process pool; unordered network polygons -> corrected 128-point contours',
            'num_workers': num_workers,
            'prefetch_threads': prefetch_threads,
            'batch_size': batch_size,
            'throughput': json.loads(timing_path.read_text(encoding='utf-8')),
            'image_root': str(image_root),
            'metadata_csv': artifact(metadata_csv) if metadata_csv else None,
            'model': artifact(checkpoint),
            'output_ordered_contours': artifact(ordered),
            'device': device,
        },
    )
    return ordered
