"""Consistent item totals, ETA and items/second for every inference stage."""

import sys

from tqdm import tqdm


def progress(total, description, unit, position=0, *, compact=False):
    timing = '[{elapsed}<{remaining}]' if compact else '[{elapsed}<{remaining}, {rate_noinv_fmt}]'
    return tqdm(
        total=total,
        desc=description,
        unit=unit,
        position=position,
        file=sys.stderr,
        ascii=True,
        dynamic_ncols=True,
        mininterval=0.2,
        miniters=1,
        bar_format='{desc}: {percentage:3.0f}%|{bar:20}| {n_fmt}/{total_fmt} {unit} ' + timing + '{postfix}',
        leave=True,
    )


def weight_errors(prediction, target):
    """Compute percentage error only for positive reference weights."""
    import numpy as np

    absolute = np.abs(prediction - target)
    positive = target > 0
    return dict(
        MAE=float(absolute.mean()),
        MAPE=float((absolute[positive] / target[positive]).mean() * 100) if positive.any() else None,
        RMSE=float(np.sqrt((absolute**2).mean())),
    )


def regression_metrics(rows):
    """Score available true weights; never include missing labels in averages."""
    import numpy as np

    labeled = [r for r in rows if r.get('true_weight_kg') is not None and np.isfinite(r['true_weight_kg'])]
    if not labeled:
        return dict(n_samples=0, MAE=None, RMSE=None, MAPE=None, R2=None)
    target = np.array([r['true_weight_kg'] for r in labeled], dtype=np.float64)
    pred = np.array([r['predicted_weight_kg'] for r in labeled], dtype=np.float64)
    error = pred - target
    denominator = ((target - target.mean()) ** 2).sum()
    return dict(
        n_samples=len(labeled),
        n_pigs=len({r['pig_id'] for r in labeled}),
        n_windows=len({(r['pig_id'], r.get('history_end', r.get('date'))) for r in labeled}),
        **weight_errors(pred, target),
        R2=float(1 - (error**2).sum() / denominator) if denominator else None,
        bias=float(error.mean()),
        absolute_error_p95=float(np.quantile(np.abs(error), 0.95)),
    )


def summary(stage, total, elapsed, unit, metrics=None, *, compact=False, **details):
    fields = [f'[{stage} summary] completed={total}/{total} {unit}', f'elapsed={elapsed:.2f}s']
    if not compact:
        speed = total / elapsed if elapsed > 0 else 0.0
        fields.append(f'speed={speed:.2f} {unit}/s')
    fields.extend(f'{key}={value}' for key, value in details.items())
    print('\n' + ' | '.join(fields), flush=True)
    if metrics is not None:

        def value(key, precision):
            number = metrics.get(key)
            return f'{number:.{precision}f}' if number is not None else 'N/A'

        print(
            f'labeled={metrics["n_samples"]} | MAE={value("MAE", 3)} | '
            f'MAPE={value("MAPE", 3)} | RMSE={value("RMSE", 3)} | '
            f'R2={value("R2", 5)}',
            flush=True,
        )
