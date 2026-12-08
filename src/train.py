"""Training loop for one channel's LSTM predictor.

Memory note: telemetry channels have up to 55 input columns, and a 250-step
window tensor for a full test file would be several GB. Windows are therefore
built lazily from the raw ``(T, n_inputs)`` array by a Dataset that only slices
what a batch needs -- the same approach lets a laptop train all 82 channels.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .model import TelemetryLSTM, aggregate_predictions


def default_device() -> torch.device:
    """CUDA on Colab / any GPU box, MPS on Apple Silicon, CPU everywhere else.

    The same code path runs unchanged on a laptop and on a Colab T4.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class WindowDataset(Dataset):
    """Lazily slices windows out of a raw ``(T, n_inputs)`` array."""

    def __init__(
        self,
        x: np.ndarray,
        l_s: int,
        n_predictions: int,
        start: int = 0,
        stop: Optional[int] = None,
        target: bool = True,
    ):
        self.x = x
        self.l_s = l_s
        self.n_predictions = n_predictions
        n_windows = len(x) - l_s - n_predictions
        self.start = start
        self.stop = n_windows if stop is None else stop
        self.target = target

    def __len__(self) -> int:
        return max(0, self.stop - self.start)

    def __getitem__(self, idx: int):
        i = self.start + idx
        window = torch.from_numpy(self.x[i : i + self.l_s])
        if not self.target:
            return window
        y = self.x[i + self.l_s : i + self.l_s + self.n_predictions, 0]
        return window, torch.from_numpy(y)


@dataclass
class TrainResult:
    """Output of :func:`train_channel_lstm`."""

    model: TelemetryLSTM
    history: Dict[str, List[float]] = field(default_factory=dict)
    best_epoch: int = 0
    best_val_loss: float = float("inf")


def train_channel_lstm(
    train_array: np.ndarray,
    l_s: int = 250,
    n_predictions: int = 10,
    hidden: Optional[List[int]] = None,
    dropout: float = 0.3,
    lr: float = 1e-3,
    batch_size: int = 64,
    epochs: int = 35,
    patience: int = 10,
    min_delta: float = 3e-4,
    validation_split: float = 0.2,
    grad_clip: float = 1.0,
    seed: int = 42,
    verbose: bool = False,
    device: Optional[torch.device] = None,
) -> TrainResult:
    """Fit one LSTM on the (normal-only) training file of a channel.

    Targets are the next ``n_predictions`` telemetry values after each window,
    matching Telemanom. Validation is the LAST ``validation_split`` of the
    windows (time-ordered) -- never a random split.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    x = np.asarray(train_array, dtype=np.float32)
    n_windows = len(x) - l_s - n_predictions
    if n_windows < 10:
        raise ValueError(f"training file too short ({len(x)} steps) for l_s={l_s}")

    n_val = max(1, min(int(round(n_windows * validation_split)), n_windows - 1))
    cut = n_windows - n_val

    train_ds = WindowDataset(x, l_s, n_predictions, start=0, stop=cut)
    val_ds = WindowDataset(x, l_s, n_predictions, start=cut, stop=n_windows)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    device = device or default_device()
    model = TelemetryLSTM(
        n_inputs=x.shape[1], hidden=hidden or [80, 80], dropout=dropout, n_predictions=n_predictions
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": []}
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_val, best_epoch, bad_epochs = float("inf"), 0, 0

    for epoch in range(1, epochs + 1):
        model.train()
        running, seen = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            if grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            running += loss.item() * len(xb)
            seen += len(xb)
        train_loss = running / max(seen, 1)

        model.eval()
        val_running, val_seen = 0.0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                val_running += loss_fn(model(xb), yb).item() * len(xb)
                val_seen += len(xb)
        val_loss = val_running / max(val_seen, 1)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        if verbose:
            print(f"    epoch {epoch:3d}  train {train_loss:.6f}  val {val_loss:.6f}")

        if val_loss < best_val - min_delta:
            best_val, best_epoch, bad_epochs = val_loss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return TrainResult(model=model, history=history, best_epoch=best_epoch, best_val_loss=best_val)


@torch.no_grad()
def predict_test(
    model: TelemetryLSTM,
    test_array: np.ndarray,
    l_s: int,
    n_predictions: int,
    batch_size: int = 256,
    method: str = "first",
) -> Tuple[np.ndarray, np.ndarray]:
    """Predict one telemetry value per test step, without materialising all windows.

    Window ``i`` covers test steps ``[i, i + l_s)`` and forecasts the next
    ``n_predictions`` values; :func:`~src.model.aggregate_predictions` collapses
    the horizons (``"first"`` = the 1-step-ahead forecast, like the paper).

    Returns
    -------
    y_hat  : aligned to raw test steps -- index ``i`` is file step ``i + l_s``
             (length ``n_steps - l_s``).
    y_true : true telemetry for the same steps.
    """
    x = np.asarray(test_array, dtype=np.float32)
    n_windows = len(x) - l_s - n_predictions
    if n_windows < 1:
        raise ValueError(f"test file too short ({len(x)} steps) for l_s={l_s}")

    model.eval()
    device = next(model.parameters()).device
    outs = []
    for start in range(0, n_windows, batch_size):
        stop = min(start + batch_size, n_windows)
        idx = np.arange(start, stop)
        # (batch, l_s, n_inputs) gathered from the raw array
        xb = np.stack([x[i : i + l_s] for i in idx])
        outs.append(model(torch.from_numpy(xb).to(device)).cpu().numpy())
    y_hat_raw = np.concatenate(outs, axis=0)

    y_hat = aggregate_predictions(y_hat_raw, n_predictions, method=method)
    y_true = x[l_s : l_s + len(y_hat), 0].astype(np.float64)
    return y_hat, y_true
