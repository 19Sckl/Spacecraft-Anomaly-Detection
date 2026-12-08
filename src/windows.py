"""Sliding windows and train-only scaling.

Key rules from the guide's 'common mistakes':

* the prediction target is the NEXT telemetry value, seen from the last
  ``l_s`` steps of ALL columns (telemetry + one-hot commands);
* after windowing, predictions correspond to test steps ``l_s .. N-1``, so any
  flagged index must be shifted by ``+l_s`` before it is compared to labels;
* NEVER scale test data with test statistics -- fit the scaler on train only.
  (The Kaggle release is already min/max scaled per channel using the whole
  test range, which is why the paper's numbers are reproducible with no extra
  scaling. Scaling is nevertheless provided and fitted on train only, so the
  pipeline stays correct on any dataset.)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class Scaler:
    """Per-feature min-max scaler fitted on the TRAIN file only."""

    data_min: np.ndarray
    data_max: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> "Scaler":
        return cls(data_min=x.min(axis=0), data_max=x.max(axis=0))

    def transform(self, x: np.ndarray) -> np.ndarray:
        rng = self.data_max - self.data_min
        rng = np.where(rng == 0, 1.0, rng)
        return (x - self.data_min) / rng

    def inverse_transform_values(self, v: np.ndarray) -> np.ndarray:
        """Undo scaling for the telemetry column (column 0) only."""
        rng = self.data_max[0] - self.data_min[0]
        return v * (rng if rng != 0 else 1.0) + self.data_min[0]


def make_windows(x: np.ndarray, l_s: int) -> Tuple[np.ndarray, np.ndarray]:
    """Build (X, y) windows from an array of shape (T, n_inputs).

    ``X[i] = x[i : i + l_s]``   (all input columns, incl. commands)
    ``y[i] = x[i + l_s, 0]``    (next telemetry value ONLY)

    Returns
    -------
    X : (T - l_s, l_s, n_inputs) float32
    y : (T - l_s,)               float32
    """
    if len(x) <= l_s:
        raise ValueError(f"channel too short ({len(x)} steps) for window length {l_s}")
    n = len(x) - l_s
    X = np.stack([x[i : i + l_s] for i in range(n)]).astype(np.float32)
    y = x[l_s:, 0].astype(np.float32)
    return X, y


def time_ordered_split(
    X: np.ndarray, y: np.ndarray, val_fraction: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Split the LAST ``val_fraction`` of windows off as validation.

    Never shuffle before splitting: telemetry is a time series, and a random
    split would leak future behaviour into validation (that is also how the
    paper trains: last part of the training file held out).
    """
    n = len(X)
    n_val = int(round(n * val_fraction))
    n_val = max(1, min(n_val, n - 1))
    cut = n - n_val
    return X[:cut], y[:cut], X[cut:], y[cut:]


def step_index(win_idx: int, l_s: int) -> int:
    """Map a window index to the corresponding step in the raw file."""
    return int(win_idx) + int(l_s)


def shift_sequences(seqs, l_s: int):
    """Shift window-space sequences into raw-file step numbers."""
    return [[int(a) + int(l_s), int(b) + int(l_s)] for a, b in seqs]
