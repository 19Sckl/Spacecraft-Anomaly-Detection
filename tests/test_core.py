"""Unit tests for the detection stack.

Run:  pytest -q

No dataset is needed -- these run in CI and pin the pieces that are easy to get
subtly wrong: windowing, the +l_s offset, EWMA smoothing, threshold search,
pruning, event-level scoring, and the train-only z-score baseline.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baseline import score_baseline, zscore_flags  # noqa: E402
from src.data import overlap, parse_classes, parse_sequences  # noqa: E402
from src.errors import ewma_smooth, raw_errors, smoothed_errors  # noqa: E402
from src.evaluate import aggregate, score_sequences  # noqa: E402
from src.threshold import (  # noqa: E402
    buffer_sequences,
    consecutive_chain,
    detect_sequences_global,
    detect_sequences_windowed,
    flag_to_sequences,
    merge_intervals,
    prune_sequences_simple,
    to_raw_steps,
)
from src.windows import make_windows, shift_sequences, time_ordered_split  # noqa: E402


# ---------------------------------------------------------------------------
# data parsing
# ---------------------------------------------------------------------------
def test_parse_sequences():
    assert parse_sequences("[[2149, 2349], [4536, 4844]]") == [[2149, 2349], [4536, 4844]]
    assert parse_sequences("[[5300, 5747]]") == [[5300, 5747]]
    assert parse_sequences("[]") == []


def test_parse_classes_handles_bare_tokens():
    # the CSV stores lists of unquoted strings - not valid python literals
    assert parse_classes("[contextual, contextual, contextual]") == ["contextual"] * 3
    assert parse_classes("[point]") == ["point"]
    assert parse_classes("point") == ["point"]
    assert parse_classes("") == []


def test_overlap_is_inclusive():
    assert overlap([10, 20], [20, 30])
    assert overlap([10, 20], [5, 10])
    assert not overlap([10, 20], [21, 30])
    assert not overlap([10, 20], [0, 9])


# ---------------------------------------------------------------------------
# windows: the +l_s offset is the #1 mistake in the guide
# ---------------------------------------------------------------------------
def test_make_windows_targets_next_value():
    x = np.arange(20, dtype=np.float32).reshape(-1, 1)
    X, y = make_windows(x, l_s=5)
    assert X.shape == (15, 5, 1)
    assert y[0] == x[5, 0]  # first target is step l_s
    assert y[-1] == x[-1, 0]
    np.testing.assert_array_equal(X[0, :, 0], np.arange(0, 5))
    with pytest.raises(ValueError):
        make_windows(x, l_s=100)


def test_time_ordered_split_keeps_time_order():
    X = np.arange(100).reshape(100, 1)
    y = np.arange(100)
    Xtr, ytr, Xv, yv = time_ordered_split(X, y, 0.2)
    assert len(Xtr) == 80 and len(Xv) == 20
    assert Xv.min() > Xtr.max()  # validation is strictly later in time


def test_offset_helpers_agree():
    seqs = [[10, 20]]
    assert to_raw_steps(seqs, 250) == [[260, 270]]
    assert shift_sequences(seqs, 250) == [[260, 270]]


# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------
def test_raw_errors_and_smoothing():
    e = raw_errors(np.array([1.0, 2.0]), np.array([0.0, 4.0]))
    np.testing.assert_allclose(e, [1.0, 2.0])
    with pytest.raises(ValueError):
        raw_errors(np.zeros(3), np.zeros(4))
    s = ewma_smooth(np.array([0, 0, 10, 0, 0], dtype=float), span=3)
    assert len(s) == 5 and s[2] > 1.0


def test_smoothed_errors_shapes_and_warmup():
    rng = np.random.default_rng(0)
    y_true = rng.normal(size=1000)
    y_pred = y_true + rng.normal(scale=0.01, size=1000)
    e_s = smoothed_errors(y_true, y_pred, l_s=250, span=105, warmup_fill=True)
    assert len(e_s) == 1000
    # warm-up region is a constant (its mean)
    assert np.allclose(e_s[:250], e_s[0])


# ---------------------------------------------------------------------------
# threshold helpers
# ---------------------------------------------------------------------------
def test_flag_to_sequences():
    flags = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1, 1], dtype=bool)
    assert flag_to_sequences(flags) == [[1, 2], [5, 5], [7, 9]]
    assert flag_to_sequences(np.zeros(5, dtype=bool)) == []


def test_merge_and_buffer():
    assert merge_intervals([[1, 3], [5, 7], [3, 4]]) == [[1, 7]]
    assert buffer_sequences([[10, 12]], buffer=2, n=20) == [[8, 14]]
    # clipping at the edges
    assert buffer_sequences([[0, 1]], buffer=5, n=10) == [[0, 6]]
    assert buffer_sequences([[8, 9]], buffer=5, n=10) == [[3, 9]]


def test_consecutive_chain():
    assert consecutive_chain(np.array([1, 2, 3, 7, 9, 10])) == [[1, 3], [7, 7], [9, 10]]


def test_threshold_simple_case():
    """A single big spike on quiet errors must be found."""
    rng = np.random.default_rng(1)
    e_s = rng.normal(loc=0.01, scale=0.002, size=500)
    e_s[200:230] += 0.5
    y = np.zeros(500)
    res = detect_sequences_global(e_s, y, l_s=0)
    flat = [i for s in res.sequences for i in range(s[0], s[1] + 1)]
    assert any(180 <= i <= 260 for i in flat), res.sequences


def test_windowed_mode_returns_sequences():
    """The streaming mode must find a spike in a long test file."""
    rng = np.random.default_rng(2)
    n = 6000
    e_s = rng.normal(loc=0.01, scale=0.002, size=n)
    e_s[3000:3100] += 0.5
    y = rng.normal(size=n)
    res = detect_sequences_windowed(e_s, y, l_s=250)
    flat = [i for s in res.sequences for i in range(s[0], s[1] + 1)]
    assert any(2900 <= i <= 3200 for i in flat), res.sequences


def test_pruning_removes_weak_sequence():
    e_s = np.zeros(100)
    e_s[10:13] = 1.0  # peak 1.0
    e_s[50:53] = 0.95  # peak 0.95 -> only 5% below the big one -> prune
    e_s[80:83] = 0.2
    kept = prune_sequences_simple(
        [[10, 12], [50, 52], [80, 82]], e_s, non_anom_peak=0.0, p=0.13
    )
    assert [10, 12] in kept


# ---------------------------------------------------------------------------
# evaluation: event level, not point level
# ---------------------------------------------------------------------------
def test_event_level_scoring():
    true = [[100, 200], [500, 550]]
    pred = [[150, 160], [700, 710]]
    sc = score_sequences(pred, true, ["point", "contextual"], chan_id="X", spacecraft="SMAP")
    assert (sc.tp, sc.fp, sc.fn) == (1, 1, 1)
    assert sc.by_class["point"]["tp"] == 1
    assert sc.by_class["contextual"]["fn"] == 1


def test_one_prediction_per_anomaly():
    # a true anomaly counts once if ANY prediction overlaps it
    true = [[100, 150], [160, 200]]
    pred = [[120, 130], [170, 180]]
    sc = score_sequences(pred, true)
    assert sc.tp == 2 and sc.fp == 0 and sc.fn == 0


def test_no_predictions():
    sc = score_sequences([], [[1, 5], [10, 20]])
    assert (sc.tp, sc.fp, sc.fn) == (0, 0, 2)


def test_aggregate_by_spacecraft():
    a = score_sequences([[1, 2]], [[1, 2]], chan_id="a", spacecraft="SMAP")
    b = score_sequences([], [[1, 2]], chan_id="b", spacecraft="MSL")
    agg = aggregate([a, b])
    assert agg["overall"]["tp"] == 1 and agg["overall"]["fn"] == 1
    assert agg["SMAP"]["recall"] == 1.0
    assert agg["MSL"]["recall"] == 0.0


# ---------------------------------------------------------------------------
# baseline
# ---------------------------------------------------------------------------
def test_zscore_baseline_uses_train_stats():
    rng = np.random.default_rng(0)
    train = rng.normal(0.0, 0.05, size=1000)  # quiet channel with noise
    test = rng.normal(0.0, 0.05, size=1000)
    test[100:120] = 10.0  # huge spike
    flags = zscore_flags(train, test, n_sigma=3.0)
    assert flags[100:120].all()
    # sigma == 0 -> no flags, never a divide-by-zero
    assert not zscore_flags(np.ones(10), np.ones(10)).any()


def test_baseline_event_scoring():
    rng = np.random.default_rng(0)
    train = rng.normal(0.0, 0.05, size=500)
    test = rng.normal(0.0, 0.05, size=1000)
    test[500:520] = 99.0
    sc = score_baseline(train, test, [[510, 530]], ["point"], chan_id="P-1", spacecraft="SMAP")
    assert sc.tp == 1 and sc.fp == 0
