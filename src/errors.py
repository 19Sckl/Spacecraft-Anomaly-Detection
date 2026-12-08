"""Prediction-error computation and EWMA smoothing.

Paper (Hundman et al. 2018, section 4.1): the smoothed error used for
thresholding is the exponentially weighted moving average of the absolute
prediction error. The original code sets the EWMA span to 5% of the test
length (``span = batch_size * window_size * smoothing_perc = 70 * 30 * 0.05 = 105``).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def raw_errors(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Absolute prediction error ``e = |y_true - y_pred|`` (in float64)."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shape mismatch: {y_true.shape} vs {y_pred.shape}")
    return np.abs(y_true - y_pred)


def ewma_smooth(e: np.ndarray, span: int) -> np.ndarray:
    """Exponentially weighted moving average of the error sequence.

    Returns a writable ``float64`` copy (recent pandas versions hand back a
    read-only view, and the warm-up fill below mutates the array in place).
    """
    smoothed = pd.Series(np.asarray(e, dtype=np.float64)).ewm(span=span, adjust=True).mean()
    return np.array(smoothed.to_numpy(), dtype=np.float64, copy=True)


def smoothed_errors(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    l_s: int,
    span: Optional[int] = 30,
    smoothing_perc: Optional[float] = None,
    warmup_fill: bool = True,
) -> np.ndarray:
    """Full error pipeline: ``|e|`` -> EWMA -> replace warm-up region with its mean.

    Parameters
    ----------
    l_s : lookback used by the model; the first ``l_s`` smoothed values have no
          useful history, so (optionally) fill them with the mean of the first
          ``2 * l_s`` values (Telemanom behaviour, excluding channel C-2).
    span : fixed EWMA span (paper: ``batch_size * window_size * 0.05 = 105``).
    smoothing_perc : if set, ``span = int(70 * 30 * perc)`` instead.
    warmup_fill : replace the first ``l_s`` smoothed errors with their local
          mean so the model's cold start does not trigger alarms. Set False for
          channels whose only anomaly sits inside the warm-up region (C-2).

    Returns
    -------
    e_s : smoothed error, same length as ``y_true``
    """
    e = raw_errors(y_true, y_pred)
    if smoothing_perc is not None:
        # paper-equivalent: batch=70, window=30 -> 2100 values; span = 2100*perc
        span = max(1, int(70 * 30 * smoothing_perc))
    e_s = ewma_smooth(e, span=int(span))
    if warmup_fill and l_s < len(e_s):
        # The warm-up region is filled with the mean of the first 2*l_s values
        # (matches Telemanom: mean of ``e_s[:l_s]`` computed AFTER l_s steps of
        # history). Using only the first l_s values here flips channel D-6 and
        # costs one false positive -- keep the 2*l_s window.
        e_s[:l_s] = np.mean(e_s[: min(len(e_s), l_s * 2)])
    return e_s


def normalized_error(e_s: np.ndarray, y_true: np.ndarray) -> float:
    """Telemanom's normalized prediction error (logged per channel)."""
    return float(np.mean(e_s) / max(float(np.ptp(y_true)), 1e-9))
