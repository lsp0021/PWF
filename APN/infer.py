"""Evaluate rolling APN forecasts against measured weights using image-based weight histories."""

import csv
import json
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

from common.loader_options import APN_BATCH_SIZE, NUM_WORKERS
from common.paths import APN_DIR
from inference.reporting import progress, summary
from inference.reporting import regression_metrics as metrics


def build_dataset(predictions, metadata_csv, annotations, horizons=range(1, 29), run_id=None):
    import numpy as np

    from common.metadata import Metadata, normalized_name

    from .data import ForecastDataset, PredictedHistoryDataset

    metadata = Metadata(metadata_csv)
    document = json.loads(Path(annotations).read_text(encoding='utf-8-sig'))
    allowed = {normalized_name(image['file_name']) for image in document['images']}
    truth, origins = {}, {}
    for name in sorted(allowed):
        record = metadata.for_image(name)
        pig, day, weight = record['pig_id'], record['date'], record['true_weight_kg']
        if (pig, day) not in metadata.age_by_day:
            raise ValueError(f'Rolling evaluation requires an age in the metadata CSV for {name}')
        age = metadata.age_by_day[pig, day]
        origin = date.fromisoformat(day) - timedelta(days=age)
        if pig in origins and origins[pig] != origin:
            raise ValueError(f'CSV age/date disagreement for {pig}')
        origins[pig] = origin
        days = truth.setdefault(pig, {})
        if weight is not None:
            if weight <= 0:
                raise ValueError(f'True target weight must be positive: {name}')
            if age in days and abs(days[age] - weight) > 1e-6:
                raise ValueError(f'Conflicting true weights for {pig} at age {age}')
            days[age] = weight

    images, seen, input_run_ids = {}, set(), set()
    with Path(predictions).open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            if row.get('run_id'):
                input_run_ids.add(row['run_id'])
            if run_id is not None and row.get('run_id') != run_id:
                raise ValueError('Single-image predictions do not belong to this pipeline run')
            name = normalized_name(row['file_name'])
            if name not in allowed:
                raise ValueError(f'Visual image outside evaluation split: {name}')
            if name in seen:
                raise ValueError(f'Duplicate single-image prediction: {name}')
            seen.add(name)
            raw = metadata.for_image(name)
            if raw['pig_id'] != row['pig_id'] or raw['date'] != row['date']:
                raise ValueError(f'Visual identity disagrees with CSV: {name}')
            weight = float(row['predicted_weight_kg'])
            if not np.isfinite(weight) or weight <= 0:
                raise ValueError(f'Predicted history weights must be positive and finite: {name}')
            images[name] = (raw, weight)
    if len(input_run_ids) > 1:
        raise ValueError('Cannot combine single-image predictions from multiple runs')
    grouped = defaultdict(list)
    for raw, weight in images.values():
        grouped[raw['pig_id'], raw['date']].append(weight)
    visual = {}
    daily_rows = []
    for (pig, day), values in sorted(grouped.items()):
        weight = float(np.mean(values))
        visual.setdefault(pig, {})[metadata.age_by_day[pig, day]] = weight
        daily_rows.append(
            dict(
                pig_id=pig,
                date=day,
                predicted_weight_kg=weight,
                true_weight_kg=metadata.true_weight(pig, day),
                image_count=len(values),
            )
        )
    reference = ForecastDataset(truth, horizons=horizons, window_size=7)
    dataset = PredictedHistoryDataset(reference, visual)
    return dataset, origins, daily_rows, next(iter(input_run_ids), None)


def run(
    predictions,
    checkpoint,
    output_dir,
    device='cpu',
    horizons=range(1, 29),
    cutoff=None,
    metadata_csv=None,
    run_id=None,
    annotations=None,
    batch_size=APN_BATCH_SIZE,
    *,
    num_workers=NUM_WORKERS,
    compact=False,
):
    from time import perf_counter
    from uuid import uuid4

    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    from common.artifacts import artifact, stage_paths, write_record
    from common.metadata import DEFAULT_CSV

    from .model import FutureWeightAPN, model_config_from_checkpoint

    started = perf_counter()
    metadata_csv = Path(metadata_csv or DEFAULT_CSV)
    annotations = Path(annotations or metadata_csv.parent / 'test_annotations.json')
    horizons = list(horizons)
    if num_workers < 0:
        raise ValueError('num_workers must be nonnegative')
    if (
        batch_size < 1
        or not horizons
        or any(isinstance(h, bool) or not isinstance(h, int) or not 1 <= h <= 28 for h in horizons)
    ):
        raise ValueError('batch_size must be positive; horizons must be integers within 1..28')
    dataset, origins, daily_rows, source_run_id = build_dataset(
        predictions, metadata_csv, annotations, horizons, run_id
    )
    run_id = run_id or source_run_id or uuid4().hex
    selected = list(range(len(dataset)))
    if cutoff:
        cutoff_day = date.fromisoformat(cutoff)
        selected = [
            i
            for i in selected
            if origins[dataset.metadata(i)['pig_id']] + timedelta(days=dataset.metadata(i)['window_end'])
            == cutoff_day
        ]
    if not selected:
        raise ValueError('No labeled rolling forecast samples; check test labels and history coverage')
    output = stage_paths(output_dir)
    checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
    data = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = model_config_from_checkpoint(data)
    if config['window_size'] != 7:
        raise ValueError('The APN checkpoint must use a seven-day history window')
    model = FutureWeightAPN(**config).to(device).eval()
    model.load_state_dict(data['model_state'], strict=True)
    loader = DataLoader(dataset, batch_size=batch_size, sampler=selected, num_workers=num_workers)
    rows = []
    processing_started = perf_counter()
    with (
        progress(len(selected), 'APN rolling forecast', 'sample', compact=compact) as bar,
        torch.inference_mode(),
    ):
        for histories, _, indices in loader:
            values = model(histories.to(device)).cpu().tolist()
            for index, value in zip(indices.tolist(), values):
                if not np.isfinite(value):
                    raise ValueError('Nonfinite APN output')
                meta = dataset.metadata(index)
                pig = meta['pig_id']
                end = origins[pig] + timedelta(days=meta['window_end'])
                target = origins[pig] + timedelta(days=meta['target_age'])
                truth = meta['target_weight']
                rows.append(
                    dict(
                        run_id=run_id,
                        pig_id=pig,
                        history_end=end.isoformat(),
                        target_date=target.isoformat(),
                        horizon_days=meta['horizon'],
                        window_days=7,
                        observed_days=meta['valid_days'],
                        window_start_age=meta['window_start'],
                        history_end_age=meta['window_end'],
                        target_age=meta['target_age'],
                        predicted_weight_kg=value,
                        true_weight_kg=truth,
                        absolute_error_kg=abs(value - truth),
                        missing_days=meta['missing_days'],
                        longest_missing_run=meta['longest_missing_run'],
                        days_since_last_observation=meta['days_since_last_observation'],
                    )
                )
            bar.update(len(indices))
    processing_seconds = perf_counter() - processing_started
    for name, records in [
        ('daily_history.csv', [dict(run_id=run_id, **r) for r in daily_rows]),
        ('predictions.csv', rows),
    ]:
        with (output.result / name).open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    report = metrics(rows)
    report.update(
        protocol='APN rolling forecast from estimated weights to measured targets',
        history_days=7,
        history_end_filter=cutoff,
        coverage=dataset.coverage(),
        metric_units={'MAE': 'kg', 'RMSE': 'kg', 'MAPE': '%', 'R2': 'unitless'},
        by_horizon={str(h): metrics([r for r in rows if r['horizon_days'] == h]) for h in dataset.horizons},
        by_horizon_band={
            f'{lo}-{lo + 6}': metrics([r for r in rows if lo <= r['horizon_days'] <= lo + 6])
            for lo in (1, 8, 15, 22)
        },
    )
    elapsed = perf_counter() - started
    report.update(elapsed_seconds=elapsed, samples_per_second=len(rows) / elapsed)
    throughput = dict(
        count=len(rows),
        seconds=processing_seconds,
        unit='forecast/s',
        per_second=len(rows) / processing_seconds,
        scope='rolling-query batch preparation, APN prediction and result assembly; '
        'excludes dataset/model setup, scoring and output writing',
    )
    report['throughput'] = throughput
    write_record(output.result / 'metrics.json', report)
    retained_pigs = {r['pig_id'] for r in rows}
    excluded = [
        dict(pig_id=pig, reason='no_labeled_rolling_samples')
        for pig in dataset.pig_ids
        if pig not in retained_pigs
    ]
    (output.record / 'exclusions.json').write_text(json.dumps(excluded, indent=2), encoding='utf-8')
    destination = output.result / 'predictions.csv'
    write_record(
        output.record / 'inference_run.json',
        {
            'run_id': run_id,
            'stage': APN_DIR,
            'status': 'complete',
            'protocol': report['protocol'],
            'model': artifact(checkpoint),
            'input_predictions': artifact(predictions),
            'metadata_csv': artifact(metadata_csv),
            'test_annotations': artifact(annotations),
            'output_predictions': artifact(destination),
            'daily_history': artifact(output.result / 'daily_history.csv'),
            'metrics': artifact(output.result / 'metrics.json'),
            'window_days': 7,
            'horizons': list(dataset.horizons),
            'history_end': cutoff,
            'prediction_count': len(rows),
            'labeled_prediction_count': len(rows),
            'excluded_pig_count': len(excluded),
            'device': device,
            'batch_size': batch_size,
            'num_workers': num_workers,
            'throughput': throughput,
        },
    )
    summary('APN', len(rows), elapsed, 'sample', metrics=report, pigs=len(retained_pigs), compact=compact)
    print(f'Rolling test results: {destination}', flush=True)
    return destination
