"""End-to-end anomaly detection for one channel.

Pipeline (the guide's steps 4-7)::

    train LSTM on the (normal-only) training file
    -> predict the test file one step at a time
    -> |error| -> EWMA smoothing
    -> nonparametric dynamic threshold, no labels used
    -> 13% pruning of weak sequences
    -> shift by +l_s (window offset!) -> event-level scoring
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .data import Channel
from .errors import normalized_error, smoothed_errors
from .evaluate import ChannelScore, score_sequences
from .model import TelemetryLSTM, load_model, save_model
from .threshold import ThresholdConfig, detect_sequences, to_raw_steps
from .train import predict_test, train_channel_lstm

logger = logging.getLogger("scad")


@dataclass
class ChannelResult:
    """Everything one channel produced: predictions, errors, alarms, scores."""

    chan_id: str
    spacecraft: str
    y_true: np.ndarray  # test telemetry from step l_s onwards
    y_hat: np.ndarray  # predictions, same index space
    e_s: np.ndarray  # smoothed errors
    pred_seqs: List[List[int]]  # raw-file step numbers (already shifted by +l_s)
    epsilons: List[float]  # per-window thresholds
    z_values: List[float]
    score: Optional[ChannelScore] = None
    norm_error: float = 0.0
    train_history: Dict = field(default_factory=dict)
    best_epoch: int = 0
    elapsed_s: float = 0.0

    def to_dict(self) -> Dict:
        d = {
            "chan_id": self.chan_id,
            "spacecraft": self.spacecraft,
            "z_median": float(np.median(self.z_values)) if self.z_values else None,
            "eps_median": float(np.median(self.epsilons)) if self.epsilons else None,
            "pred_sequences": self.pred_seqs,
            "norm_error": round(self.norm_error, 5),
            "best_epoch": self.best_epoch,
            "elapsed_s": round(self.elapsed_s, 2),
        }
        if self.score:
            d.update(self.score.to_dict())
        return d


def detect_channel(
    ch: Channel,
    cfg: Dict,
    model: Optional[TelemetryLSTM] = None,
    model_path: Optional[str] = None,
    reuse_model: bool = True,
    verbose: bool = True,
) -> ChannelResult:
    """Train (or load) one channel's LSTM, detect anomalies, and score events."""
    t0 = time.time()
    l_s = cfg["windowing"]["l_s"]
    n_pred = cfg["windowing"]["n_predictions"]
    m = cfg["model"]

    # ---- 1. model: load or train ---------------------------------------
    history: Dict = {}
    best_epoch = 0
    if model is None and reuse_model and model_path and Path(model_path).exists():
        model = load_model(
            model_path,
            n_inputs=ch.n_inputs,
            hidden=m["layers"],
            dropout=m["dropout"],
            n_predictions=n_pred,
        )
        if verbose:
            print(f"  [{ch.chan_id}] loaded {model_path}")

    if model is None:
        if verbose:
            print(f"  [{ch.chan_id}] training LSTM on {len(ch.train)} steps...")
        tr = train_channel_lstm(
            ch.train,
            l_s=l_s,
            n_predictions=n_pred,
            hidden=m["layers"],
            dropout=m["dropout"],
            lr=m["lr"],
            batch_size=m["batch_size"],
            epochs=m["epochs"],
            patience=m["patience"],
            min_delta=m["min_delta"],
            validation_split=m["validation_split"],
            grad_clip=m["grad_clip"],
            seed=cfg.get("output", {}).get("seed", 42),
            verbose=False,
        )
        model = tr.model
        history, best_epoch = tr.history, tr.best_epoch
        if model_path:
            save_model(model, model_path)
        if verbose:
            print(
                f"  [{ch.chan_id}] trained ({best_epoch} epochs, val MSE {tr.best_val_loss:.5f})"
            )

    # ---- 2. predict the test file --------------------------------------
    y_hat, y_true = predict_test(model, ch.test, l_s=l_s, n_predictions=n_pred)

    # ---- 3. smoothed errors --------------------------------------------
    ecfg = cfg["errors"]
    skip = set(ecfg.get("warmup_fill_skip", []) or [])
    e_s = smoothed_errors(
        y_true,
        y_hat,
        l_s=l_s,
        span=ecfg.get("smoothing_span", 105),
        smoothing_perc=ecfg.get("smoothing_perc"),
        warmup_fill=bool(ecfg.get("warmup_fill", True)) and ch.chan_id not in skip,
    )

    # ---- 4-5. dynamic threshold + pruning (no labels used) -------------
    tcfg = cfg["threshold"]
    th_cfg = ThresholdConfig(
        mode=tcfg.get("mode", "windowed"),
        z_min=tcfg["z_min"],
        z_max=tcfg["z_max"],
        z_step=tcfg["z_step"],
        max_sequences=tcfg["max_sequences"],
        max_anom_fraction=tcfg["max_anom_fraction"],
        error_buffer=tcfg["error_buffer"],
        inter_range_floor=tcfg.get("inter_range_floor", 0.05),
        pruning_p=cfg["pruning"]["p"],
        exclude_prior_flags=tcfg.get("exclude_prior_flags", True),
    )
    res = detect_sequences(e_s, y_true, l_s, th_cfg, chan_id=ch.chan_id)

    # ---- 6. raw-file step numbers (+l_s offset) ------------------------
    pred_seqs = to_raw_steps(res.sequences, l_s)

    # ---- 7. event-level score -----------------------------------------
    score = score_sequences(
        pred_seqs,
        ch.anomaly_sequences,
        ch.anomaly_classes,
        chan_id=ch.chan_id,
        spacecraft=ch.spacecraft,
    )

    return ChannelResult(
        chan_id=ch.chan_id,
        spacecraft=ch.spacecraft,
        y_true=y_true,
        y_hat=y_hat,
        e_s=e_s,
        pred_seqs=pred_seqs,
        epsilons=list(res.epsilons),
        z_values=list(res.threshold_z),
        score=score,
        norm_error=normalized_error(e_s, y_true),
        train_history=history,
        best_epoch=best_epoch,
        elapsed_s=time.time() - t0,
    )
