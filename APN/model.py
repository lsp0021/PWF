"""APN-inspired adaptive patch forecasting of one future day's weight.

The external input is W daily ``[weight, target_gap, mask]`` rows.
Weight is the single modeled variate; relative time and target gap condition decoding, while
the mask excludes missing measurements from historical aggregation.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

MODEL_TYPE = 'apn'
MODEL_CONFIG = {
    'architecture': 'apn_single_target_no_age_v2',
    'input_dim': 3,
    'window_size': 7,
    'd_model': 128,
    'num_patches': 6,
    'time_embed_dim': 16,
    'dropout': 0.1,
    'head_hidden': 256,
    'initial_temperature': 0.05,
    'gap_scale': 30.0,
    'weight_level_scale': 100.0,
    'min_weight_scale': 1.0,
}
MODEL_PROFILES = {
    'default': dict(MODEL_CONFIG),
    'small': {**MODEL_CONFIG, **{'d_model': 32, 'time_embed_dim': 8, 'head_hidden': 64}},
}


def _validate_model_config(config: Mapping) -> None:
    if config['architecture'] != MODEL_CONFIG['architecture']:
        raise ValueError('Unsupported model architecture; retrain with the no-age APN model.')
    if (
        not isinstance(config['input_dim'], int)
        or isinstance(config['input_dim'], bool)
        or config['input_dim'] != 3
    ):
        raise ValueError('Model input_dim must be 3.')
    for key in ('window_size', 'd_model', 'num_patches', 'time_embed_dim', 'head_hidden'):
        value = config[key]
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f'Model {key} must be a positive integer.')
    if config['time_embed_dim'] < 2:
        raise ValueError('time_embed_dim must include both linear and periodic components.')
    dropout = config['dropout']
    if isinstance(dropout, bool) or not isinstance(dropout, (int, float)) or (not 0 <= dropout < 1):
        raise ValueError('Model dropout must be in [0, 1).')
    for key in ('initial_temperature', 'gap_scale', 'weight_level_scale', 'min_weight_scale'):
        value = config[key]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or (not math.isfinite(value))
            or (value <= 0)
        ):
            raise ValueError(f'Model {key} must be a positive finite number.')
    if not 0.0001 <= config['initial_temperature'] <= 1.0:
        raise ValueError('initial_temperature must be between 1e-4 and 1.0.')


def model_config_from_checkpoint(checkpoint: Mapping) -> dict:
    """Require the APN architecture metadata before reading its weights."""
    if not isinstance(checkpoint, Mapping):
        raise ValueError('Checkpoint must contain config.model architecture metadata.')
    config = checkpoint.get('config')
    if not isinstance(config, Mapping) or not isinstance(config.get('model'), Mapping):
        raise ValueError('Checkpoint must contain config.model architecture metadata.')
    if config.get('model_type', MODEL_TYPE) != MODEL_TYPE:
        raise ValueError("Checkpoint config.model_type must be 'apn'.")
    if config.get('model_profile', 'default') not in MODEL_PROFILES:
        raise ValueError('Unsupported checkpoint model_profile.')
    values = dict(config['model'])
    if values.get('architecture') != MODEL_CONFIG['architecture']:
        raise ValueError('Checkpoint is not the no-age APN architecture; retrain the future-weight model.')
    unknown = set(values) - set(MODEL_CONFIG)
    if unknown:
        raise ValueError(f'Unknown checkpoint model fields: {sorted(unknown)}')
    required = set(MODEL_CONFIG)
    missing = required - set(values)
    if missing:
        raise ValueError(f'Missing checkpoint model fields: {sorted(missing)}')
    history_days = config.get('history_days')
    if (
        not isinstance(history_days, int)
        or isinstance(history_days, bool)
        or history_days != values['window_size']
    ):
        raise ValueError('Checkpoint history_days and window_size disagree.')
    _validate_model_config(values)
    return values


class LearnableTimeEncoding(nn.Module):
    """APN's shared linear-plus-sinusoidal encoding of continuous time."""

    def __init__(self, dimension: int) -> None:
        super().__init__()
        self.linear = nn.Linear(1, 1)
        self.periodic = nn.Linear(1, dimension - 1)

    def forward(self, time: Tensor) -> Tensor:
        time = time.unsqueeze(-1)
        return torch.cat((self.linear(time), torch.sin(self.periodic(time))), dim=-1)


class AdaptivePatchAggregation(nn.Module):
    """Learn soft patch boundaries and aggregate only observed measurements.

    Patch affinities are two sigmoid boundary gates. Log-space normalization is
    mathematically equivalent to dividing their product by its observed sum,
    and keeps patches finite even when learned boundaries move far from data.
    The caller guarantees at least one observation in every history.
    """

    def __init__(
        self, num_patches: int, time_embed_dim: int, d_model: int, dropout: float, initial_temperature: float
    ) -> None:
        super().__init__()
        self.register_buffer('base_left', torch.arange(num_patches, dtype=torch.float32) / num_patches)
        self.delta_left = nn.Parameter(torch.zeros(num_patches))
        self.log_width = nn.Parameter(torch.full((num_patches,), math.log(1.0 / num_patches)))
        self.raw_temperature = nn.Parameter(torch.tensor(math.log(math.expm1(initial_temperature))))
        self.input_projection = nn.Linear(1 + time_embed_dim, d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d_model, d_model)
        )
        self.norm = nn.LayerNorm(d_model)

    def patch_weights(self, time: Tensor, observed: Tensor) -> Tensor:
        """Return normalized observed-only weights with shape ``[B,P,W]``."""
        with torch.autocast(device_type=time.device.type, enabled=False):
            time = time.to(self.delta_left.dtype).unsqueeze(1)
            left = (self.base_left + self.delta_left).view(1, -1, 1)
            width = (self.log_width.clamp(-12.0, 4.0).exp() + 1e-06).view(1, -1, 1)
            right = left + width
            temperature = F.softplus(self.raw_temperature).clamp_min(0.0001)
            log_affinity = F.logsigmoid((right - time) / temperature) + F.logsigmoid(
                (time - left) / temperature
            )
            log_affinity = log_affinity.masked_fill(observed.unsqueeze(1) == 0, float('-inf'))
            return torch.softmax(log_affinity, dim=-1)

    def forward(self, features: Tensor, time: Tensor, observed: Tensor) -> Tensor:
        weights = self.patch_weights(time, observed)
        with torch.autocast(device_type=features.device.type, enabled=False):
            features = features.to(weights.dtype).masked_fill(observed.unsqueeze(-1) == 0, 0.0)
            pooled = torch.bmm(weights, features)
        projected = self.input_projection(pooled)
        return self.norm(projected + self.ffn(projected))


def _sinusoidal_patch_positions(num_patches: int, d_model: int) -> Tensor:
    positions = torch.arange(num_patches, dtype=torch.float32).unsqueeze(1)
    frequency = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    encoding = torch.zeros(num_patches, d_model)
    encoding[:, 0::2] = torch.sin(positions * frequency)
    encoding[:, 1::2] = torch.cos(positions * frequency[: encoding[:, 1::2].shape[1]])
    return encoding.unsqueeze(0)


class FutureWeightAPN(nn.Module):
    """Adaptive patches -> learned query pooling -> target-time scalar decoder.

    The decoder predicts a normalized weight increment, restored as
    ``last_observed_weight + observed_history_scale * delta``. There is no
    Transformer encoder or future-window output in this APN variant.
    """

    def __init__(
        self,
        window_size: int = 7,
        d_model: int = 128,
        num_patches: int = 6,
        time_embed_dim: int = 16,
        dropout: float = 0.1,
        head_hidden: int = 256,
        input_dim: int = 3,
        initial_temperature: float = 0.05,
        gap_scale: float = 30.0,
        weight_level_scale: float = 100.0,
        min_weight_scale: float = 1.0,
        architecture: str = 'apn_single_target_no_age_v2',
    ) -> None:
        super().__init__()
        _validate_model_config(
            {
                'architecture': architecture,
                'input_dim': input_dim,
                'window_size': window_size,
                'd_model': d_model,
                'num_patches': num_patches,
                'time_embed_dim': time_embed_dim,
                'dropout': dropout,
                'head_hidden': head_hidden,
                'initial_temperature': initial_temperature,
                'gap_scale': gap_scale,
                'weight_level_scale': weight_level_scale,
                'min_weight_scale': min_weight_scale,
            }
        )
        self.window_size = window_size
        self.input_dim = input_dim
        self.gap_scale = gap_scale
        self.weight_level_scale = weight_level_scale
        self.min_weight_scale = min_weight_scale
        self.time_encoding = LearnableTimeEncoding(time_embed_dim)
        self.patching = AdaptivePatchAggregation(
            num_patches, time_embed_dim, d_model, dropout, initial_temperature
        )
        self.register_buffer('position_embedding', _sinusoidal_patch_positions(num_patches, d_model))
        self.query = nn.Parameter(torch.empty(1, 1, d_model))
        nn.init.normal_(self.query, mean=0.0, std=0.02)
        self.aggregation_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Linear(d_model + time_embed_dim + 6, head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, 1),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, history: Tensor, *, validate_input: bool = True) -> Tensor:
        """Return one target weight in kg with shape ``[B]``.

        A history needs at least one real observation. The mask channel must
        contain only 0/1; a missing day's weight must be zero. Missing days
        keep their calendar positions but contribute zero patch attention mass.
        ``validate_input=False`` is reserved for datasets validated on the CPU;
        it skips value checks that would otherwise synchronize every GPU batch.
        """
        if history.ndim != 3 or tuple(history.shape[1:]) != (self.window_size, self.input_dim):
            raise ValueError(f'history must have shape [B, {self.window_size}, {self.input_dim}].')
        if history.shape[0] == 0:
            raise ValueError('history must contain at least one sample.')
        if not torch.is_floating_point(history):
            raise ValueError('history must use a floating-point dtype.')
        observed = history[..., -1]
        valid_count = observed.sum(dim=1, keepdim=True)
        if validate_input:
            if not torch.isfinite(history).all():
                raise ValueError('history must contain only finite values.')
            if not ((observed == 0) | (observed == 1)).all():
                raise ValueError('history mask must contain only 0 or 1.')
            if (valid_count == 0).any():
                raise ValueError('Every history must contain at least one observed weight.')
            if (history[..., 0][observed == 0] != 0).any():
                raise ValueError('Missing weights (mask=0) must be zero.')
        native_dtype = self.patching.input_projection.weight.dtype
        with torch.autocast(device_type=history.device.type, enabled=False):
            values = history.to(native_dtype)
            observed = values[..., -1]
            valid_count = observed.sum(dim=1)
            weights = values[..., 0].masked_fill(observed == 0, 0.0)
            positions = torch.arange(self.window_size, device=history.device)
            last_index = positions.expand_as(observed).masked_fill(observed == 0, -1).max(dim=1).values
            last_weight = weights.gather(1, last_index.unsqueeze(1)).squeeze(1)
            last_gap = values[..., 1].gather(1, last_index.unsqueeze(1)).squeeze(1)
            mean = weights.sum(dim=1) / valid_count
            variance = ((weights - mean.unsqueeze(1)).square() * observed).sum(dim=1) / valid_count
            scale = variance.clamp_min(self.min_weight_scale**2).sqrt()
            normalized = ((weights - last_weight.unsqueeze(1)) / scale.unsqueeze(1)).masked_fill(
                observed == 0, 0.0
            )
            horizon = values[:, -1, 1]
            time_span = max(self.window_size - 1, 1)
            # Relative time is measured from the first calendar position.
            # Both time and the target query use only target_gap, never age.
            first_gap = values[:, 0, 1]
            time = (first_gap.unsqueeze(1) - values[..., 1]) / time_span
            target_time = first_gap / time_span
            condition = torch.stack((horizon / self.gap_scale, last_gap / self.gap_scale), dim=-1)
            stats = torch.stack(
                (
                    last_weight / self.weight_level_scale,
                    scale / self.weight_level_scale,
                    valid_count / self.window_size,
                    (last_gap - horizon) / self.window_size,
                ),
                dim=-1,
            )
        time_features = self.time_encoding(time)
        features = torch.cat((normalized.unsqueeze(-1), time_features), dim=-1)
        patches = self.patching(features, time, observed) + self.position_embedding
        target_features = self.time_encoding(target_time)
        with torch.autocast(device_type=history.device.type, enabled=False):
            patches = patches.to(native_dtype)
            scores = torch.matmul(self.query, patches.transpose(1, 2)) / math.sqrt(patches.shape[-1])
            attention = torch.softmax(scores, dim=-1)
            pooled = self.aggregation_norm(torch.bmm(attention, patches).squeeze(1))
            head_input = torch.cat((pooled, target_features.to(native_dtype), condition, stats), dim=-1)
            delta = self.head(head_input).squeeze(-1)
            return last_weight + scale * delta
