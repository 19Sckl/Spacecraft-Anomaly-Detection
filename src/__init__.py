"""Spacecraft Anomaly Detection package.

Public modules:

    data       -- loading SMAP/MSL channels and anomaly labels
    windows    -- sliding-window construction and train-scaler logic
    model      -- per-channel LSTM predictor (PyTorch)
    train      -- training loop with time-ordered validation + early stopping
    errors     -- EWMA error smoothing
    threshold  -- nonparametric dynamic thresholding + 13% pruning
    evaluate   -- event-level TP/FP/FN scoring (paper definition)
    baseline   -- 3-sigma z-score baseline
    detect     -- per-channel end-to-end pipeline
    pipeline   -- run over channels, write results
    plots      -- figures for reports and the README
    utils      -- config parsing, seeding, IO helpers
"""

__version__ = "1.0.0"
