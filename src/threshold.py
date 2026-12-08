"""Nonparametric dynamic thresholding + 13% pruning, faithful to Hundman et al. 2018.

Two modes are provided:

1. ``windowed`` (default; reproduces the paper's reported numbers)
   Errors are processed in a streaming fashion: the test file is walked in
   batches of ``batch_size`` values, and inside each window a threshold
   ``epsilon = mean(e_s) + z * std(e_s)`` is chosen from the *window's own*
   smoothed-error statistics by maximising

       score(z) = (mean_perc_decrease + sd_perc_decrease)
                  / (n_sequences(z)**2 + n_flagged(z))

   subject to guardrails (<= ``max_sequences`` sequences, < 50% of points
   flagged). The same search runs on the *inverted* error
   ``e_inv = 2*mean(e_s) - e_s`` so that significant DROPS in the telemetry
   (not just spikes) are caught too -- 43 of the 105 labelled anomalies are
   contextual, and many of those are drops below the predicted value.

2. ``global`` (simple; the version sketched in the project guide)
   One threshold is chosen for the whole test file. Fewer moving parts,
   useful as an ablation -- generally lower recall than ``windowed``.

After thresholding, predicted sequences are widened by ``error_buffer`` steps
and pruned with the 13% rule: sorting sequences by peak error, the lowest run of
sequences whose peak-to-peak drop is below ``p`` is discarded.

No labels are used anywhere in this module -- the threshold is picked purely
from the error distribution (that is the point: it generalises to channels that
have no labelled anomalies).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

Interval = List[int]  # [start, end], inclusive


# ----------------------------------------------------------------------------
# Small pure helpers (unit-tested individually)
# ----------------------------------------------------------------------------
def flag_to_sequences(flags: np.ndarray) -> List[Interval]:
    """Boolean flag array -> inclusive ``[start, end]`` runs."""
    idx = np.flatnonzero(flags)
    if len(idx) == 0:
        return []
    splits = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    return [[int(s[0]), int(s[-1])] for s in splits]


def merge_intervals(seqs: Sequence[Interval]) -> List[Interval]:
    """Sort and merge overlapping or adjacent ``[start, end]`` intervals."""
    if not seqs:
        return []
    seqs = sorted(([int(a), int(b)] for a, b in seqs), key=lambda s: s[0])
    merged = [seqs[0][:]]
    for a, b in seqs[1:]:
        if a <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def buffer_sequences(seqs: Sequence[Interval], buffer: int, n: int) -> List[Interval]:
    """Widen sequences by ``+/- buffer`` steps, clip to ``[0, n-1]``, merge overlaps."""
    widened = [[max(0, a - buffer), min(n - 1, b + buffer)] for a, b in seqs]
    return merge_intervals(widened)


def consec(groups_idx: np.ndarray) -> List[Interval]:
    """Group sorted indices into consecutive runs."""
    groups_idx = np.asarray(groups_idx)
    if len(groups_idx) == 0:
        return []
    splits = np.split(groups_idx, np.flatnonzero(np.diff(groups_idx) > 1) + 1)
    return [[int(g[0]), int(g[-1])] for g in splits]


# ----------------------------------------------------------------------------
# Config / result containers
# ----------------------------------------------------------------------------
@dataclass
class ThresholdConfig:
    """Every knob of the dynamic threshold (defaults = the paper's settings)."""

    mode: str = "windowed"           # "windowed" | "global"
    z_min: float = 2.5               # candidate z range: [z_min, z_max)
    z_max: float = 12.0              # paper default sd_lim = 12
    z_step: float = 0.5
    max_sequences: int = 5           # guardrail: <= 5 anomalous sequences per window
    max_anom_fraction: float = 0.5   # guardrail: < 50% of window points flagged
    error_buffer: int = 100          # widen flagged sequences by +/- this many steps
    batch_size: int = 70
    window_size: int = 30            # window = batch_size * window_size values
    inter_range_floor: float = 0.05  # Eq. 6: anomaly error must exceed 5% of the inter-range
    min_error: float = 0.05
    pruning_p: float = 0.13          # 13% rule
    exclude_prior_flags: bool = True  # don't let earlier detections mask new ones


@dataclass
class DetectResult:
    """Output of :func:`detect_sequences`."""

    sequences: List[Interval]                          # window-space (add l_s for raw steps)
    scores: List[float] = field(default_factory=list)  # relative severity of each sequence
    threshold_z: List[float] = field(default_factory=list)  # per-window chosen z
    epsilons: List[float] = field(default_factory=list)     # per-window threshold on e_s
    n_windows: int = 0


# ----------------------------------------------------------------------------
# One window of errors: threshold search, flagging, pruning
# ----------------------------------------------------------------------------
class ErrorWindow:
    """Threshold + flag + prune logic for one window of smoothed errors."""

    def __init__(
        self,
        e_s: np.ndarray,
        y_true: np.ndarray,
        l_s: int,
        cfg: ThresholdConfig,
        window_num: int,
        n_test_total: Optional[int] = None,
    ):
        self.cfg = cfg
        self.window_num = window_num
        self.e_s = np.asarray(e_s, dtype=np.float64)
        self.mean = float(self.e_s.mean()) if len(e_s) else 0.0
        self.sd = float(self.e_s.std()) if len(e_s) else 0.0
        # inverted errors: a symmetric 'spike' detector for drops in telemetry
        self.e_s_inv = 2.0 * self.mean - self.e_s

        self.y_true = np.asarray(y_true, dtype=np.float64)
        self.sd_values = float(self.y_true.std()) if len(y_true) else 0.0
        if len(y_true):
            p_hi, p_lo = np.percentile(self.y_true, [95, 5])
            self.inter_range = float(p_hi - p_lo)
        else:
            self.inter_range = 0.0

        # Don't flag the first errors: the model has no telemetry history yet.
        # NOTE: the rule is based on the FULL test length of the channel, not on
        # the window length (using the window length leaks 250 extra warm-up
        # steps into every window and produces leading false alarms).
        n_total = n_test_total if n_test_total is not None else len(y_true)
        self.num_to_ignore = l_s * 2
        if n_total < 2500:
            self.num_to_ignore = l_s
        if n_total < 1800:
            self.num_to_ignore = 0

        # start with the most conservative threshold (z_max)
        self.z = cfg.z_max
        self.z_inv = cfg.z_max
        self.epsilon = self.mean + cfg.z_max * self.sd
        self.epsilon_inv = self.mean + cfg.z_max * self.sd

        self.i_anom = np.array([], dtype=int)
        self.i_anom_inv = np.array([], dtype=int)
        self.E_seq: List[Interval] = []
        self.E_seq_inv: List[Interval] = []
        self.non_anom_max = -1e12
        self.non_anom_max_inv = -1e12
        # indices (window coords) already flagged by EARLIER windows; excluded
        # from the pruning reference so earlier detections don't mask new ones
        self.prior_flagged = np.array([], dtype=int)

    # -- threshold selection (paper Eq. 8) --------------------------------
    def find_epsilon(self, inverse: bool = False) -> None:
        """Search z in ``[z_min, z_max)`` for the best-separating threshold."""
        e_s = self.e_s_inv if inverse else self.e_s
        max_score = -1e12
        cfg = self.cfg

        for z in np.arange(cfg.z_min, cfg.z_max, cfg.z_step):
            eps = self.mean + z * self.sd
            pruned = e_s[e_s < eps]
            flagged = np.flatnonzero(e_s >= eps)
            if len(flagged) == 0 or len(pruned) < 2:
                continue

            # widen flags by the error buffer before counting sequences
            buff = np.arange(1, cfg.error_buffer)
            idx = np.unique(
                np.concatenate([flagged + b for b in buff] + [flagged - b for b in buff] + [flagged])
            )
            idx = idx[(idx >= 0) & (idx < len(e_s))]
            seqs = [s for s in consec(idx) if s[1] > s[0]]  # ignore single points

            mean_dec = (self.mean - pruned.mean()) / (self.mean + 1e-12)
            sd_dec = (self.sd - pruned.std()) / (self.sd + 1e-12)
            score = (mean_dec + sd_dec) / (len(seqs) ** 2 + len(idx))

            # guardrails: keep the candidate sane
            if (
                score >= max_score
                and len(seqs) <= cfg.max_sequences
                and len(idx) < cfg.max_anom_fraction * len(e_s)
            ):
                max_score = score
                if inverse:
                    self.z_inv, self.epsilon_inv = float(z), float(eps)
                else:
                    self.z, self.epsilon = float(z), float(eps)

    # -- flagging ----------------------------------------------------------
    def _flag_and_group(self, inverse: bool) -> Tuple[np.ndarray, List[Interval], float]:
        cfg = self.cfg
        e_s = self.e_s_inv if inverse else self.e_s
        eps = self.epsilon_inv if inverse else self.epsilon

        # is this window even informative? (flat channel / tiny errors)
        informative = (self.sd > cfg.inter_range_floor * self.sd_values) or (
            len(e_s) and e_s.max() > cfg.inter_range_floor * self.inter_range
        )
        if not informative or not len(e_s) or e_s.max() <= cfg.min_error:
            return np.array([], dtype=int), [], -1e12

        flagged = np.flatnonzero((e_s >= eps) & (e_s > cfg.inter_range_floor * self.inter_range))
        if len(flagged) == 0:
            return np.array([], dtype=int), [], -1e12

        buff = np.arange(1, cfg.error_buffer + 1)
        idx = np.unique(
            np.concatenate([flagged + b for b in buff] + [flagged - b for b in buff] + [flagged])
        )
        idx = idx[(idx >= 0) & (idx < len(e_s))]

        # only report NEW points: everything after the warm-up for the first
        # window, and only the newest batch for the others
        if self.window_num == 0:
            idx = idx[idx >= self.num_to_ignore]
        else:
            idx = idx[idx >= len(e_s) - cfg.batch_size]
        idx = np.sort(np.unique(idx))

        if len(idx) == 0:
            return np.array([], dtype=int), [], -1e12

        # highest error outside every flagged sequence -> pruning reference
        outside = np.ones(len(e_s), dtype=bool)
        outside[idx] = False
        if cfg.exclude_prior_flags and len(self.prior_flagged):
            pf = self.prior_flagged
            pf = pf[(pf >= 0) & (pf < len(e_s))]
            outside[pf] = False
        non_anom_max = float(e_s[outside].max()) if outside.any() else 0.0

        seqs = [s for s in consec(idx) if s[1] > s[0]]
        return idx, seqs, non_anom_max

    # -- 13% pruning ---------------------------------------------------------
    def prune(self, seqs: List[Interval], e_s: np.ndarray, non_anom_max: float) -> List[Interval]:
        """Drop the lowest consecutive run of sequences whose peak-to-peak
        relative drop is below ``p`` (paper: sequences that are not clearly
        separable from the next lower peak are noise)."""
        if not seqs:
            return []
        peaks = np.array([e_s[a : b + 1].max() for a, b in seqs])
        order = np.argsort(peaks)[::-1]
        padded = np.append(peaks[order], non_anom_max)

        to_remove: List[int] = []
        for i in range(len(padded) - 1):
            hi, lo = padded[i], padded[i + 1]
            if hi <= 0:
                continue
            if (hi - lo) / hi < self.cfg.pruning_p:
                to_remove.append(int(order[i]))  # small drop -> not significant
            else:
                to_remove = []  # significant gap -> reset
        keep_set = set(to_remove)
        return [s for j, s in enumerate(seqs) if j not in keep_set]

    # -- public entry point ---------------------------------------------
    def run(self) -> Tuple[np.ndarray, np.ndarray, float, float]:
        """Returns ``(i_anom, i_anom_inv, epsilon, epsilon_inv)`` in window coords."""
        self.find_epsilon(inverse=False)
        self.find_epsilon(inverse=True)

        i_anom, E_seq, non_anom_max = self._flag_and_group(inverse=False)
        i_anom_inv, E_seq_inv, non_anom_max_inv = self._flag_and_group(inverse=True)

        if len(i_anom) == 0 and len(i_anom_inv) == 0:
            return i_anom, i_anom_inv, self.epsilon, self.epsilon_inv

        E_seq = self.prune(E_seq, self.e_s, non_anom_max) if E_seq else []
        E_seq_inv = self.prune(E_seq_inv, self.e_s_inv, non_anom_max_inv) if E_seq_inv else []

        keep = np.array([], dtype=int)
        for a, b in list(E_seq) + list(E_seq_inv):
            keep = np.concatenate([keep, np.arange(a, b + 1)])
        keep = np.unique(keep)

        i_anom = np.intersect1d(i_anom, keep)
        i_anom_inv = np.intersect1d(i_anom_inv, keep)
        self.i_anom, self.i_anom_inv = i_anom, i_anom_inv
        return i_anom, i_anom_inv, self.epsilon, self.epsilon_inv


# ----------------------------------------------------------------------------
# Whole-channel driver
# ----------------------------------------------------------------------------
def detect_sequences_windowed(
    e_s: np.ndarray,
    y_true: np.ndarray,
    l_s: int,
    cfg: Optional[ThresholdConfig] = None,
    chan_id: str = "",
) -> DetectResult:
    """Streaming thresholding across the whole test file (paper-faithful)."""
    cfg = cfg or ThresholdConfig()
    e_s = np.asarray(e_s, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)
    n = len(y_true)
    if n == 0:
        return DetectResult(sequences=[], n_windows=0)

    # number of full windows that fit after the initial history
    window_size = cfg.window_size
    n_windows = int((n - cfg.batch_size * window_size) / cfg.batch_size)
    while n_windows < 0 and window_size > 1:
        window_size -= 1
        n_windows = int((n - cfg.batch_size * window_size) / cfg.batch_size)
    if n_windows < 0:
        # test file shorter than one batch-window: fall back to a single window
        n_windows = max(0, int((n - cfg.batch_size) / cfg.batch_size))

    all_idx: List[int] = []
    prior_flagged = np.array([], dtype=int)  # raw-file coords
    scores: List[float] = []
    z_list: List[float] = []
    eps_list: List[float] = []

    for w in range(n_windows + 1):
        prior = w * cfg.batch_size
        end = cfg.batch_size * window_size + w * cfg.batch_size
        if w == n_windows:
            end = n
        e_w = e_s[prior:end]
        y_w = y_true[prior:end]

        win = ErrorWindow(e_w, y_w, l_s, cfg, window_num=w, n_test_total=n)
        win.prior_flagged = prior_flagged - prior  # -> window coords
        i_anom, i_anom_inv, eps, _eps_inv = win.run()
        z_list.append(win.z)
        eps_list.append(float(eps))

        merged = np.union1d(i_anom, i_anom_inv)
        if len(merged) == 0:
            continue
        prior_flagged = np.concatenate([prior_flagged, merged + prior])

        # score = max normalised distance from epsilon, for ranking sequences
        for a, b in consec(merged):
            if a == b:
                continue
            dev = max(abs(win.e_s[i] - win.epsilon) for i in range(a, b + 1))
            dev_inv = max(abs(win.e_s_inv[i] - win.epsilon_inv) for i in range(a, b + 1))
            scores.append(float(max(dev, dev_inv) / (win.mean + win.sd + 1e-12)))

        all_idx.extend((merged + prior).tolist())

    if not all_idx:
        return DetectResult(
            sequences=[],
            scores=[],
            threshold_z=z_list,
            epsilons=eps_list,
            n_windows=n_windows + 1,
        )

    seqs = [s for s in consec(np.array(sorted(all_idx))) if s[1] > s[0]]
    return DetectResult(
        sequences=merge_intervals(seqs),
        scores=scores,
        threshold_z=z_list,
        epsilons=eps_list,
        n_windows=n_windows + 1,
    )


# ----------------------------------------------------------------------------
# Simple global mode (the guide's version)
# ----------------------------------------------------------------------------
def detect_sequences_global(
    e_s: np.ndarray,
    y_true: np.ndarray,
    l_s: int,
    cfg: Optional[ThresholdConfig] = None,
) -> DetectResult:
    """One threshold for the whole file; no inverted errors, no streaming."""
    cfg = cfg or ThresholdConfig()
    e_s = np.asarray(e_s, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.float64)
    if len(e_s) == 0:
        return DetectResult(sequences=[], n_windows=1)
    mu, sd = float(e_s.mean()), float(e_s.std())

    best_eps, best_z, best_score = mu + cfg.z_max * sd, cfg.z_max, -np.inf
    best_flags = np.zeros(len(e_s), dtype=bool)
    for z in np.arange(cfg.z_min, cfg.z_max, cfg.z_step):
        eps = mu + z * sd
        flags = e_s >= eps
        if flags.sum() == 0 or flags.sum() >= cfg.max_anom_fraction * len(e_s):
            continue
        seqs = buffer_sequences(flag_to_sequences(flags), cfg.error_buffer, len(e_s))
        if len(seqs) > cfg.max_sequences:
            continue
        pruned = e_s[~flags]
        mean_dec = (mu - pruned.mean()) / (mu + 1e-12)
        sd_dec = (sd - pruned.std()) / (sd + 1e-12)
        score = (mean_dec + sd_dec) / (len(seqs) ** 2 + int(flags.sum()))
        if score > best_score:
            best_eps, best_z, best_score, best_flags = float(eps), float(z), float(score), flags

    if len(y_true):
        p_hi, p_lo = np.percentile(y_true, [95, 5])
        floor = cfg.inter_range_floor * (p_hi - p_lo)
    else:
        floor = 0.0
    best_flags = best_flags & (e_s > max(floor, cfg.min_error))

    seqs = [
        s
        for s in buffer_sequences(flag_to_sequences(best_flags), cfg.error_buffer, len(e_s))
        if s[1] > s[0]
    ]
    return DetectResult(
        sequences=merge_intervals(seqs),
        scores=[],
        threshold_z=[best_z],
        epsilons=[best_eps],
        n_windows=1,
    )


def detect_sequences(
    e_s: np.ndarray,
    y_true: np.ndarray,
    l_s: int,
    cfg: Optional[ThresholdConfig] = None,
    chan_id: str = "",
) -> DetectResult:
    """Dispatch on ``cfg.mode`` (``"windowed"`` or ``"global"``)."""
    cfg = cfg or ThresholdConfig()
    if cfg.mode == "windowed":
        return detect_sequences_windowed(e_s, y_true, l_s, cfg, chan_id=chan_id)
    if cfg.mode == "global":
        return detect_sequences_global(e_s, y_true, l_s, cfg)
    raise ValueError(f"unknown threshold mode: {cfg.mode}")


# public aliases used by tests / external callers
consecutive_chain = consec


def prune_sequences_simple(
    seqs: Sequence[Interval],
    e_s: np.ndarray,
    non_anom_peak: float,
    p: float = 0.13,
) -> List[Interval]:
    """The 13% pruning rule as a standalone function on a flat error array."""
    seqs = list(seqs)
    if not seqs:
        return []
    peaks = np.array([e_s[a : b + 1].max() for a, b in seqs])
    order = np.argsort(peaks)[::-1]
    padded = np.append(peaks[order], non_anom_peak)
    to_remove: List[int] = []
    for i in range(len(padded) - 1):
        hi, lo = padded[i], padded[i + 1]
        if hi <= 0:
            continue
        if (hi - lo) / hi < p:
            to_remove.append(int(order[i]))
        else:
            to_remove = []
    keep_set = set(to_remove)
    return [s for j, s in enumerate(seqs) if j not in keep_set]


def to_raw_steps(seqs: Sequence[Interval], l_s: int) -> List[Interval]:
    """Shift window-space sequences into raw-file step numbers (``+l_s``)."""
    return [[int(a) + int(l_s), int(b) + int(l_s)] for a, b in seqs]
