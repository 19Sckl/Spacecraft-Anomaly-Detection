"""3-sigma z-score baseline (the 'simple threshold on raw telemetry').

Rules (leak-free):

* ``mu`` and ``sigma`` are computed on the TRAIN file ONLY;
* steps of the TEST file with ``|x - mu| > k*sigma`` are flagged;
* flags are converted to sequences and scored with the same event-level metric
  as the LSTM, so model and baseline are directly comparable.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .evaluate import ChannelScore, score_sequences
from .threshold import flag_to_sequences


def zscore_flags(
    train_values: np.ndarray, test_values: np.ndarray, n_sigma: float = 3.0
) -> np.ndarray:
    """Boolean flag array over the test file, from TRAIN mu/sigma."""
    mu = float(np.mean(train_values))
    sd = float(np.std(train_values))
    if sd == 0:
        return np.zeros(len(test_values), dtype=bool)
    return np.abs(np.asarray(test_values) - mu) > n_sigma * sd


def score_baseline(
    train_values: np.ndarray,
    test_values: np.ndarray,
    true_seqs: Sequence[Sequence[int]],
    true_classes: Sequence[str] | None = None,
    chan_id: str = "",
    spacecraft: str = "",
    n_sigma: float = 3.0,
    min_sequence_len: int = 2,
) -> ChannelScore:
    """Flag, group into sequences, score.

    ``min_sequence_len=2`` mirrors the paper's convention that a single noisy
    step is not an event.
    """
    flags = zscore_flags(train_values, test_values, n_sigma)
    seqs = [s for s in flag_to_sequences(flags) if s[1] - s[0] + 1 >= min_sequence_len]
    return score_sequences(seqs, true_seqs, true_classes, chan_id=chan_id, spacecraft=spacecraft)
