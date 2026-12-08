"""Per-channel LSTM telemetry predictor (PyTorch).

Architecture from the paper (and the project guide)::

    LSTM(80, return_sequences=True) -> Dropout(0.3)
    LSTM(80)                        -> Dropout(0.3)
    Dense(n_predictions)            -> linear

The model is trained to predict the next ``n_predictions`` telemetry values from
the last ``l_s`` steps. At inference the predictions for each timestep are read
off the anti-diagonal (a prediction made k steps earlier for time t) and only
the oldest available forecast is kept, matching Telemanom's
``aggregate_predictions`` with ``method="first"``.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn


class TelemetryLSTM(nn.Module):
    """Two stacked LSTM layers with dropout and a linear multi-step head."""

    def __init__(
        self,
        n_inputs: int,
        hidden: Optional[List[int]] = None,
        dropout: float = 0.3,
        n_predictions: int = 10,
    ):
        super().__init__()
        hidden = hidden or [80, 80]
        self.n_predictions = n_predictions
        self.lstm1 = nn.LSTM(n_inputs, hidden[0], batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(hidden[0], hidden[1], batch_first=True)
        self.drop2 = nn.Dropout(dropout)
        self.head = nn.Linear(hidden[1], n_predictions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, l_s, n_inputs)
        out, _ = self.lstm1(x)
        out = self.drop1(out)
        out, _ = self.lstm2(out)
        out = self.drop2(out[:, -1, :])  # last timestep only
        return self.head(out)  # (batch, n_predictions)


# ----------------------------------------------------------------------------
# Prediction helpers
# ----------------------------------------------------------------------------
@torch.no_grad()
def predict_batches(model: nn.Module, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    """Return ``model(X)`` for all windows, shape ``(n_windows, n_predictions)``."""
    model.eval()
    device = next(model.parameters()).device
    outs = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(np.asarray(X[i : i + batch_size], dtype=np.float32)).to(device)
        outs.append(model(xb).cpu().numpy())
    return np.concatenate(outs, axis=0)


def aggregate_predictions(
    y_hat_raw: np.ndarray, n_predictions: int, method: str = "first"
) -> np.ndarray:
    """Collapse multi-step forecasts to one prediction per timestep.

    ``y_hat_raw[i, k]`` is window i's forecast for step ``i + l_s + k`` of the
    raw file. Every anti-diagonal of this matrix holds forecasts for the SAME
    target step made with different horizons::

        y_hat_raw[t - j, j]  ->  step (t - j) + l_s + j = t + l_s   (j <= t)

    ``method="first"``  (Telemanom default): take ``j=0``, the 1-step-ahead
                        forecast, i.e. column 0 of the matrix.
    ``method="oldest"`` : take the longest-horizon forecast available (``j`` as
                        large as possible), smoothing the prediction at the
                        cost of lag.
    """
    if method == "first":
        return y_hat_raw[:, 0].astype(np.float64)
    if method == "oldest":
        n_windows = y_hat_raw.shape[0]
        y_hat = np.empty(n_windows, dtype=np.float64)
        for t in range(n_windows):
            j = min(t, n_predictions - 1)
            y_hat[t] = y_hat_raw[t - j, j]
        return y_hat
    raise ValueError(f"unknown aggregation method: {method}")


# ----------------------------------------------------------------------------
# Persistence
# ----------------------------------------------------------------------------
def save_model(model: nn.Module, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_model(
    path: str | Path,
    n_inputs: int,
    hidden: List[int],
    dropout: float,
    n_predictions: int,
) -> nn.Module:
    model = TelemetryLSTM(
        n_inputs=n_inputs, hidden=hidden, dropout=dropout, n_predictions=n_predictions
    )
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model
