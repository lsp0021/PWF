"""Unlabeled 7-calendar-day window -> future 1..28 day APN forecasts."""

import math
from datetime import date, timedelta


def build_future_histories(weights):
    import numpy as np

    if len(weights) != 7:
        raise ValueError('Exactly seven daily slots are required')
    values = [0.0 if value is None else float(value) for value in weights]
    if any(not math.isfinite(value) or value < 0 for value in values):
        raise ValueError('Daily predicted weights must be positive finite values or missing')
    if any(value is not None and float(value) <= 0 for value in weights):
        raise ValueError('Observed weights must be positive')
    if not any(value > 0 for value in values):
        raise ValueError('The seven-day history cannot be entirely missing')
    histories = np.zeros((28, 7, 3), dtype=np.float32)
    histories[:, :, 0] = values
    histories[:, :, 1] = np.arange(1, 29)[:, None] + np.arange(6, -1, -1)[None, :]
    histories[:, :, 2] = np.asarray(values) > 0
    return histories


def predict_future(weights, window_end, checkpoint, device='cpu'):
    import torch

    from .model import FutureWeightAPN, model_config_from_checkpoint

    end = date.fromisoformat(window_end)
    histories = build_future_histories(weights)
    data = torch.load(checkpoint, map_location='cpu', weights_only=False)
    config = model_config_from_checkpoint(data)
    if config['window_size'] != 7:
        raise ValueError('The application requires the W7 APN checkpoint')
    model = FutureWeightAPN(**config).to(device).eval()
    model.load_state_dict(data['model_state'], strict=True)
    with torch.inference_mode():
        values = model(torch.from_numpy(histories).to(device)).cpu().tolist()
    if any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError('APN produced invalid future weights')
    return [
        dict(
            horizon_days=h,
            target_date=(end + timedelta(days=h)).isoformat(),
            predicted_weight_kg=float(value),
        )
        for h, value in enumerate(values, 1)
    ]
