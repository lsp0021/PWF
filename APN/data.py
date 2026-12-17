"""Rolling APN samples based on individual observation calendars."""

import math
from collections import Counter
from typing import Iterable, Mapping

import numpy as np
import torch
from torch.utils.data import Dataset

WINDOW_SIZE = 7
MAX_HORIZON = 28
SUPPORTED_WINDOWS = (3, 7, 14, 21, 28)
FEATURE_NAMES = ('weight', 'target_gap', 'mask')


def _age(value: object, context: str) -> int:
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Invalid age in {context}: {value!r}') from exc
    if isinstance(value, bool) or not math.isfinite(numeric) or numeric < 0 or (not numeric.is_integer()):
        raise ValueError(f'Age must be a finite nonnegative integer in {context}: {value!r}')
    return int(numeric)


def _weight(value: object, context: str) -> float:
    try:
        weight = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'Invalid weight in {context}: {value!r}') from exc
    if not math.isfinite(weight) or weight <= 0 or weight > float(np.finfo(np.float32).max):
        raise ValueError(
            f'Weight must be finite, positive and representable in float32 in {context}: {value!r}'
        )
    return weight


def _window_size(value) -> int:
    result = _age(value, 'window_size')
    if result not in SUPPORTED_WINDOWS:
        raise ValueError(f'window_size must be one of {SUPPORTED_WINDOWS}')
    return result


def history_missingness(weights):
    observed = np.asarray(weights) > 0
    valid = int(observed.sum())
    longest = run = 0
    for present in observed:
        run = 0 if present else run + 1
        longest = max(longest, run)
    positions = np.flatnonzero(observed)
    return {
        'valid_days': valid,
        'missing_days': len(observed) - valid,
        'longest_missing_run': longest,
        'days_since_last_observation': int(len(observed) - 1 - positions[-1]) if valid else None,
    }


class ForecastDataset(Dataset):
    """Compact index of eligible daily windows and measured future G targets."""

    def __init__(
        self,
        records: Mapping[str, Mapping[int, float]],
        horizons: Iterable[int] = range(1, MAX_HORIZON + 1),
        target_records: Mapping[str, Mapping[int, float]] | None = None,
        window_size=WINDOW_SIZE,
        max_horizon=MAX_HORIZON,
    ):
        self.window_size = _window_size(window_size)
        self.max_horizon = _age(max_horizon, 'max_horizon')
        if not 1 <= self.max_horizon <= MAX_HORIZON:
            raise ValueError(f'max_horizon must be 1-{MAX_HORIZON}')
        if target_records is not None and set(records) - set(target_records):
            raise ValueError('Input records contain pigs without true target records')
        target_records = records if target_records is None else target_records
        self.feature_names = FEATURE_NAMES
        self.horizons = tuple(sorted({_age(value, 'horizon') for value in horizons}))
        if not self.horizons or any((not 1 <= h <= self.max_horizon for h in self.horizons)):
            raise ValueError(f'Forecast horizons must be integers from 1 to {self.max_horizon}')
        self.pig_ids = tuple(sorted(records))
        self._all_missing_windows = self._all_missing_pairs = 0
        window_weights, window_pigs, window_ends = ([], [], [])
        sample_windows, sample_targets, sample_weights = ([], [], [])
        window_offset = 0
        for pig_index, pig in enumerate(self.pig_ids):
            days = {
                _age(age, f'pig {pig}'): _weight(weight, f'pig {pig}, age {age}')
                for age, weight in records[pig].items()
            }
            targets = {
                _age(age, f'target pig {pig}'): _weight(weight, f'target pig {pig}, age {age}')
                for age, weight in target_records[pig].items()
            }
            if not days or not targets:
                continue
            first, last_target = (min(days), max(targets))
            if last_target - first < self.window_size:
                continue
            dense = np.zeros(last_target - first + 1, dtype=np.float32)
            for age, weight in days.items():
                if age <= last_target:
                    dense[age - first] = weight
            candidates = np.lib.stride_tricks.sliding_window_view(dense[:-1], self.window_size)
            valid = (candidates > 0).any(axis=1)
            self._all_missing_windows += int((~valid).sum())
            for target_age in targets:
                for horizon in self.horizons:
                    position = target_age - horizon - first - self.window_size + 1
                    if 0 <= position < len(valid) and (not valid[position]):
                        self._all_missing_pairs += 1
            ends = np.flatnonzero(valid) + first + self.window_size - 1
            lookup = {int(end): window_offset + local for local, end in enumerate(ends)}
            pairs = [
                (lookup[target_age - horizon], target_age, target_weight)
                for target_age, target_weight in sorted(targets.items())
                for horizon in self.horizons
                if target_age - horizon in lookup
            ]
            window_weights.append(candidates[valid].copy())
            window_pigs.append(np.full(len(ends), pig_index, dtype=np.int32))
            window_ends.append(ends.astype(np.int32))
            sample_windows.append(np.array([p[0] for p in pairs], np.int32))
            sample_targets.append(np.array([p[1] for p in pairs], np.int32))
            sample_weights.append(np.array([p[2] for p in pairs], np.float32))
            window_offset += len(ends)
        self._window_weights = (
            np.concatenate(window_weights) if window_weights else np.empty((0, self.window_size), np.float32)
        )
        self._window_pigs = np.concatenate(window_pigs) if window_pigs else np.empty(0, np.int32)
        self._window_ends = np.concatenate(window_ends) if window_ends else np.empty(0, np.int32)
        self._sample_windows = np.concatenate(sample_windows) if sample_windows else np.empty(0, np.int32)
        self._target_ages = np.concatenate(sample_targets) if sample_targets else np.empty(0, np.int32)
        self._target_weights = np.concatenate(sample_weights) if sample_weights else np.empty(0, np.float32)

    def __len__(self):
        return len(self._sample_windows)

    def __getitem__(self, index):
        window = self._sample_windows[index]
        history = np.empty((self.window_size, len(self.feature_names)), np.float32)
        history[:, 0] = self._window_weights[window]
        calendar = np.arange(
            self._window_ends[window] - self.window_size + 1, self._window_ends[window] + 1, dtype=np.float32
        )
        history[:, 1] = self._target_ages[index] - calendar
        history[:, 2] = (history[:, 0] > 0).astype(np.float32)
        return (
            torch.from_numpy(history),
            torch.tensor(self._target_weights[index], dtype=torch.float32),
            int(index),
        )

    def metadata(self, index):
        window = self._sample_windows[index]
        end, target_age = (int(self._window_ends[window]), int(self._target_ages[index]))
        return {
            'pig_id': self.pig_ids[self._window_pigs[window]],
            'window_start': end - self.window_size + 1,
            'window_end': end,
            'target_age': target_age,
            'horizon': target_age - end,
            'target_weight': float(self._target_weights[index]),
            **history_missingness(self._window_weights[window]),
        }

    def summary(self):
        counts = Counter((self._target_ages - self._window_ends[self._sample_windows]).tolist())
        used_windows = np.unique(self._sample_windows)
        valid_days = (self._window_weights[used_windows] > 0).sum(axis=1)
        return {
            'sample_count': len(self),
            'pig_count': len(np.unique(self._window_pigs[used_windows])),
            'window_count': len(used_windows),
            'history_days': self.window_size,
            'feature_names': list(self.feature_names),
            'horizons': list(self.horizons),
            'horizon_sample_counts': {str(h): counts[h] for h in self.horizons},
            'minimum_valid_days': int(valid_days.min()) if valid_days.size else None,
            'maximum_valid_days': int(valid_days.max()) if valid_days.size else None,
            'all_missing_candidate_windows_excluded': self._all_missing_windows,
            'all_missing_labeled_pairs_excluded': self._all_missing_pairs,
            'missing_days_window_counts': {
                str(k): int((self.window_size - valid_days == k).sum()) for k in range(self.window_size + 1)
            },
        }

    def coverage(self):
        candidate = len(self) + self._all_missing_pairs
        return {
            'candidate_sample_count': candidate,
            'retained_sample_count': len(self),
            'dropped_all_missing_ground_truth_history_count': self._all_missing_pairs,
            'all_missing_windows': self._all_missing_windows,
            'sample_coverage': len(self) / candidate if candidate else None,
            'scope': 'labeled targets with a complete calendar span since first observation',
        }


class _AlignedForecastDataset(ForecastDataset):
    def __init__(self, reference, window_weights, selected_samples):
        self.horizons, self.window_size = (reference.horizons, reference.window_size)
        self.max_horizon = reference.max_horizon
        self.feature_names, self.pig_ids = (reference.feature_names, reference.pig_ids)
        self._window_weights, self._window_pigs = (window_weights, reference._window_pigs)
        self._window_ends = reference._window_ends
        self._sample_windows = reference._sample_windows[selected_samples]
        self._target_ages, self._target_weights = (
            reference._target_ages[selected_samples],
            reference._target_weights[selected_samples],
        )
        self._all_missing_windows = getattr(reference, '_all_missing_windows', 0)
        self._all_missing_pairs = getattr(reference, '_all_missing_pairs', 0)


class PredictedHistoryDataset(_AlignedForecastDataset):
    def __init__(self, reference, predicted_records):
        self.reference = reference
        if set(predicted_records) - set(reference.pig_ids):
            raise ValueError('Visual records contain pigs outside the reference split')
        window_weights = np.zeros_like(reference._window_weights)
        for index, (pig_index, end) in enumerate(zip(reference._window_pigs, reference._window_ends)):
            days = predicted_records.get(reference.pig_ids[pig_index], {})
            window_weights[index] = [
                days.get(age, 0.0) for age in range(int(end) - reference.window_size + 1, int(end) + 1)
            ]
        if not np.isfinite(window_weights).all() or (window_weights < 0).any():
            raise ValueError('Invalid predicted history weights')
        valid_windows = (window_weights > 0).any(axis=1)
        self.selected_samples = np.flatnonzero(valid_windows[reference._sample_windows])
        super().__init__(reference, window_weights, self.selected_samples)

    def coverage(self):
        before, after = (self.reference.summary(), self.summary())
        return {
            'candidate_source': 'same split G calendar/target index',
            'candidate_sample_count': len(self.reference),
            'retained_sample_count': len(self),
            'dropped_all_missing_predicted_history_count': len(self.reference) - len(self),
            'sample_coverage': len(self) / len(self.reference) if len(self.reference) else None,
            'candidate': before,
            'retained': after,
            'by_horizon': {
                str(h): {
                    'candidate_samples': before['horizon_sample_counts'][str(h)],
                    'retained_samples': after['horizon_sample_counts'][str(h)],
                    'sample_coverage': after['horizon_sample_counts'][str(h)]
                    / before['horizon_sample_counts'][str(h)]
                    if before['horizon_sample_counts'][str(h)]
                    else None,
                }
                for h in self.horizons
            },
        }
