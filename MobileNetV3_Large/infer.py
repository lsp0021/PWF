"""RGB inference with MobileNetV3-Large and a foreground mask."""

import csv
import json
from collections import defaultdict
from pathlib import Path

from common.loader_options import MOBILENET_BATCH_SIZE, NUM_WORKERS
from common.paths import MOBILENET_DIR


class MaskedImages:
    """Decode and mask images in DataLoader workers, keeping metadata in the caller."""

    def __init__(self, root, samples):
        self.root = root
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        import cv2

        from common.metadata import resolve_image_path

        from .preprocessing import polygon_mask, prepare_image, read_image, validate_polygon

        image, annotation = self.samples[index]
        filename = image['file_name']
        path = resolve_image_path(self.root, filename)
        bgr = read_image(path)
        if bgr is None:
            raise ValueError(f'Cannot decode image: {path}')
        polygons = []
        components = annotation['segmentation']
        if components and isinstance(components[0], (int, float)):
            components = [components]
        for component in components:
            polygon, reason = validate_polygon(component)
            if polygon is None:
                raise ValueError(f'Invalid contour for {filename}: {reason}')
            polygons.append(polygon)
        if not polygons:
            raise ValueError(f'Empty contour: {filename}')
        mask = polygon_mask(polygons, int(image['height']), int(image['width']))
        if mask.shape != bgr.shape[:2]:
            mask = cv2.resize(mask, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
        if not mask.any():
            raise ValueError(f'Empty foreground mask: {filename}')
        return prepare_image(bgr, mask), index


def run(
    contours,
    image_root,
    checkpoint,
    output_dir,
    device='cpu',
    batch_size=MOBILENET_BATCH_SIZE,
    metadata_csv=None,
    run_id=None,
    *,
    num_workers=NUM_WORKERS,
):
    from time import perf_counter
    from uuid import uuid4

    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from common.artifacts import artifact, stage_paths, write_record
    from common.metadata import DEFAULT_CSV, Metadata, normalized_name
    from inference.reporting import progress, regression_metrics, summary

    from .model import CSNet

    started = perf_counter()

    run_id = run_id or uuid4().hex
    output = stage_paths(output_dir)
    checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
    if batch_size < 1 or num_workers < 0:
        raise ValueError('batch_size must be positive and num_workers must be nonnegative')
    metadata = Metadata(metadata_csv or DEFAULT_CSV)
    document = json.loads(Path(contours).read_text(encoding='utf-8-sig'))
    # Resolve every image before model execution; never guess identities from a filename.
    identities = {image['id']: metadata.for_image(image['file_name']) for image in document['images']}
    checkpoint_data = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = checkpoint_data.get('model_config', {})
    if config.get('input_mode', 'rgb') != 'rgb':
        raise ValueError('Checkpoint must use RGB input')
    model = CSNet().to(device).eval()
    model.load_state_dict(checkpoint_data['net'], strict=True)
    by_image = defaultdict(list)
    for annotation in document['annotations']:
        by_image[annotation['image_id']].append(annotation)
    root = Path(image_root).resolve()
    rows, exclusions, samples = [], [], []
    processing_started = perf_counter()
    for image in document['images']:
        annotations = by_image.get(image['id'], [])
        if not annotations:
            exclusions.append({'file_name': image['file_name'], 'reason': 'no_detection'})
            continue
        if len(annotations) > 1 and any('score' not in a for a in annotations):
            raise ValueError(f'Multiple unscored detections: {image["file_name"]}')
        # Each frame contains one pig. Keep the highest-confidence detection.
        samples.append((image, max(annotations, key=lambda a: a.get('score', 1.0))))

    loader = DataLoader(MaskedImages(root, samples), batch_size=batch_size, num_workers=num_workers)
    with progress(len(document['images']), 'MobileNet', 'image') as bar, torch.inference_mode():
        if exclusions:
            bar.set_postfix(skipped=len(exclusions), refresh=False)
            bar.update(len(exclusions))
        for inputs, indices in loader:
            predictions = model(inputs.to(device)).flatten().cpu().tolist()
            for index, prediction in zip(indices.tolist(), predictions):
                image, annotation = samples[index]
                filename = normalized_name(image['file_name'])
                if not np.isfinite(prediction) or prediction <= 0:
                    raise ValueError(f'Invalid model weight for {filename}: {prediction}')
                identity = identities[image['id']]
                truth = identity['true_weight_kg']
                rows.append(
                    {
                        'run_id': run_id,
                        **identity,
                        'image_id': image['id'],
                        'annotation_id': annotation['id'],
                        'file_name': filename,
                        'predicted_weight_kg': prediction,
                        'absolute_error_kg': abs(prediction - truth) if truth is not None else None,
                    }
                )
            bar.update(len(indices))
    processing_seconds = perf_counter() - processing_started
    (output.record / 'exclusions.json').write_text(
        json.dumps(exclusions, ensure_ascii=False, indent=2), encoding='utf-8'
    )
    if not rows:
        raise ValueError('No valid single-image predictions')
    destination = output.result / 'predictions.csv'
    with destination.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = regression_metrics(rows)
    elapsed = perf_counter() - started
    report.update(
        prediction_count=len(rows),
        excluded_count=len(exclusions),
        elapsed_seconds=elapsed,
        images_per_second=len(document['images']) / elapsed,
        metric_units={'MAE': 'kg', 'RMSE': 'kg', 'MAPE': '%', 'R2': 'unitless'},
    )
    throughput = dict(
        count=len(document['images']),
        seconds=processing_seconds,
        unit='image/s',
        per_second=len(document['images']) / processing_seconds,
        prediction_count=len(rows),
        predictions_per_second=len(rows) / processing_seconds,
        scope='image reading, mask preparation and batched MobileNet prediction; excludes model setup and output writing',
    )
    report['throughput'] = throughput
    write_record(output.result / 'metrics.json', report)
    write_record(
        output.record / 'inference_run.json',
        {
            'run_id': run_id,
            'stage': MOBILENET_DIR,
            'status': 'complete',
            'model': artifact(checkpoint),
            'input_contours': artifact(contours),
            'metadata_csv': artifact(metadata_csv or DEFAULT_CSV),
            'image_root': str(root),
            'output_predictions': artifact(destination),
            'prediction_count': len(rows),
            'excluded_count': len(exclusions),
            'device': device,
            'batch_size': batch_size,
            'num_workers': num_workers,
            'metrics': artifact(output.result / 'metrics.json'),
            'throughput': throughput,
        },
    )
    summary(
        'MobileNet',
        len(document['images']),
        elapsed,
        'image',
        metrics=report,
        predictions=len(rows),
        excluded=len(exclusions),
    )
    print(f'Single image predictions: {destination}', flush=True)
    return destination
