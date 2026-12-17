"""Run real CIEN -> RGB -> APN inference for one uploaded window; no training."""

import argparse
import csv
import time
import traceback
from pathlib import Path

from common.paths import CIEN_DIR, MOBILENET_DIR
from web_app.config import Settings, atomic_json, read_json


def update(job, stage, percent, message):
    atomic_json(
        job / 'status.json',
        dict(id=job.name, status='running', stage=stage, progress=percent, message=message),
    )


def execute(job):
    job = Path(job).resolve()
    settings = Settings(**read_json(job / 'config.json'))
    checkpoints = settings.require_checkpoints()
    manifest = read_json(job / 'request.json')
    started = time.perf_counter()
    import torch

    torch.set_num_threads(4)
    device = settings.device
    if not torch.cuda.is_available():
        raise RuntimeError(
            'CUDA is unavailable. Check the PyTorch build, NVIDIA driver and DCNv2 installation.'
        )
    from APN.forecast import predict_future
    from CIEN.infer import run as cien

    result = dict(
        fold=settings.fold,
        pig_id=manifest['pig_id'],
        window_end=manifest['window_end'],
        days=manifest['days'],
        forecasts=[],
        observed_days=0,
        uploaded_days=sum(day['uploaded'] for day in manifest['days']),
        notes=[],
    )

    def save():
        atomic_json(job / 'result.json', result)

    save()
    update(job, 'contours', 12, 'Extracting and ordering contours…')
    ordered = cien(
        job / 'input',
        checkpoints['cien_checkpoint'],
        job / 'stages' / CIEN_DIR,
        device,
    )
    document = read_json(ordered)
    by_image = {image['id']: image for image in document['images']}
    annotations = {}
    for annotation in document['annotations']:
        key = annotation['image_id']
        if key not in annotations or annotation.get('score', 1) > annotations[key].get('score', 1):
            annotations[key] = annotation
    import cv2
    import numpy as np

    (job / 'overlays').mkdir(exist_ok=True)
    for image_id, image in by_image.items():
        index = int(Path(image['file_name']).stem.split('_')[1])
        row = result['days'][index]
        annotation = annotations.get(image_id)
        if annotation is None:
            row['note'] = 'No valid contour detected. This day has no estimate.'
            continue
        path = job / 'input' / f'day_{index}.png'
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise ValueError('Could not read the processed image.')
        painted = bgr.copy()
        for component in annotation['segmentation']:
            points = np.asarray(component, dtype=np.float64).reshape(-1, 2)
            points[:, 0] = np.clip(points[:, 0], 0, bgr.shape[1] - 1)
            points[:, 1] = np.clip(points[:, 1], 0, bgr.shape[0] - 1)
            polygon = np.rint(points).astype(np.int32)
            cv2.fillPoly(painted, [polygon], (151, 199, 36))
        painted = cv2.addWeighted(painted, 0.18, bgr, 0.82, 0)
        for component in annotation['segmentation']:
            polygon = np.rint(np.asarray(component).reshape(-1, 2)).astype(np.int32)
            cv2.polylines(
                painted, [polygon], True, (103, 219, 28), max(1, round(bgr.shape[1] / 240)), cv2.LINE_AA
            )
        ok, encoded = cv2.imencode('.png', painted)
        if not ok:
            raise ValueError('Could not save the contour overlay.')
        encoded.tofile(str(job / 'overlays' / f'day_{index}.png'))
        row['overlay_url'] = f'/api/jobs/{job.name}/files/overlay_day_{index}.png'
        row['contour_points'] = sum(len(p) // 2 for p in annotation['segmentation'])
    save()
    if not annotations:
        raise ValueError('No valid contour was found. Try a clearer overhead image of one pig.')
    update(job, 'weights', 48, 'Estimating daily weights…')
    metadata = job / 'metadata.csv'
    with metadata.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['id', 'date', 'file path', 'weight(kg)'])
        writer.writeheader()
        for day in result['days']:
            if day['uploaded']:
                writer.writerow(
                    dict(
                        id=manifest['pig_id'],
                        date=day['date'],
                        **{'file path': f'day_{day["index"]}.png', 'weight(kg)': ''},
                    )
                )
    from MobileNetV3_Large import infer as rgb

    predictions = rgb.run(
        ordered,
        job / 'input',
        checkpoints['rgb_checkpoint'],
        job / 'stages' / MOBILENET_DIR,
        device,
        metadata_csv=metadata,
    )
    with Path(predictions).open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            index = int(Path(row['file_name']).stem.split('_')[1])
            result['days'][index]['weight_kg'] = float(row['predicted_weight_kg'])
    weights = [day.get('weight_kg') for day in result['days']]
    result['observed_days'] = sum(value is not None for value in weights)
    result['model_missing_days'] = 7 - result['observed_days']
    save()
    update(job, 'forecast', 82, 'Forecasting weight for the next 28 days…')
    result['forecasts'] = predict_future(
        weights, manifest['window_end'], checkpoints['apn_checkpoint'], device
    )
    result['elapsed_seconds'] = round(time.perf_counter() - started, 3)
    result['notes'] = [
        'Each window covers seven calendar days for one pig. Missing days remain blank.',
        'The model estimates weights without scale measurements. MAE and MAPE are unavailable.',
    ]
    save()
    with (job / 'forecast.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['horizon_days', 'target_date', 'predicted_weight_kg'])
        writer.writeheader()
        writer.writerows(result['forecasts'])
    atomic_json(
        job / 'status.json',
        dict(
            id=job.name,
            status='complete',
            stage='complete',
            progress=100,
            message='Your 28-day weight forecast is ready.',
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--job-dir', type=Path, required=True)
    args = parser.parse_args()
    try:
        execute(args.job_dir)
    except Exception as error:
        traceback.print_exc()
        atomic_json(
            args.job_dir / 'status.json',
            dict(
                id=args.job_dir.name,
                status='failed',
                stage='failed',
                progress=0,
                message=str(error) or type(error).__name__,
            ),
        )
        raise SystemExit(1)


if __name__ == '__main__':
    main()
