"""Forecast hourly departures with a temporal convolutional network (TCN).

Each example describes one grid cell at one target hour. The network reads
the preceding hours from oldest to newest, then combines that history with
calendar and grid features to predict one departure count.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any
import time
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from ..common import SAMPLE_KEYS, positive_int


class WindowDataset(Dataset):
    """Read one grid cell's history, extra features, and optional target at a time."""

    def __init__(
        self,
        inputs: dict[str, Any],
        targets: np.ndarray | pd.Series | None = None,
    ) -> None:
        """Keep the history windows on demand and check that the inputs line up.

        The sample table gives each example a grid cell and target hour. For
        training or validation, the supplied counts must match that row order.
        """
        super().__init__()
        self.inputs = inputs
        self.sample_index = inputs["sample_index"].reset_index(drop=True).copy()
        n = len(self.sample_index)
        if not n or self.sample_index.duplicated(SAMPLE_KEYS).any():
            raise ValueError("Dataset needs nonempty unique sample keys")
        if inputs["history"].shape != inputs["history_valid"].shape or inputs["history"].shape[0] != n:
            raise ValueError("History and validity arrays must align with samples")
        if np.asarray(inputs["auxiliary"]).ndim != 2 or len(inputs["auxiliary"]) != n:
            raise ValueError("Auxiliary inputs must align with samples")
        self.targets = None if targets is None else np.asarray(targets, dtype=np.float32)
        if self.targets is not None and (self.targets.shape != (n,) or not np.isfinite(self.targets).all() or (self.targets < 0).any()):
            raise ValueError("Targets must be finite nonnegative counts aligned to samples")
        if self.targets is not None and not np.array_equal(self.targets, self.sample_index.y_true.to_numpy()):
            raise ValueError("Dataset targets differ from the aligned sample labels")

    def __len__(self) -> int:
        """Return the number of grid-hour examples."""
        return len(self.sample_index)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return the inputs for one forecast, plus its row number.

        Each history channel has a matching mask that marks observed hours.
        The row number lets us put predictions back in order after batching.
        """
        history = np.asarray(self.inputs["history"][index], dtype=np.float32)
        valid = np.asarray(self.inputs["history_valid"][index], dtype=np.float32)
        auxiliary = np.asarray(self.inputs["auxiliary"][index], dtype=np.float32)
        if not np.isfinite(history).all() or not np.isfinite(auxiliary).all():
            raise ValueError("Dataset features must be finite; missing history requires a mask")
        result = {"history": torch.from_numpy(np.concatenate([history, valid], axis=0)),
                  "auxiliary": torch.from_numpy(auxiliary.copy()), "sample_position": int(index)}
        if self.targets is not None:
            result["target"] = torch.tensor(self.targets[index], dtype=torch.float32)
        return result


class TemporalBlock(nn.Module):
    """Learn patterns across past hours with two dilated convolutions and a skip connection."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
        dropout: float,
    ) -> None:
        """Set the spacing between the hours used by each convolution.

        When the output has a different number of channels, a 1-by-1 convolution
        adjusts the skip connection so the two paths can be added.
        """
        super().__init__()
        for name, value in (("in_channels", in_channels), ("out_channels", out_channels),
                            ("kernel_size", kernel_size), ("dilation", dilation)):
            positive_int(value, name)
        if not 0 <= dropout < 1:
            raise ValueError("dropout must lie in [0,1)")
        self.left_padding = (kernel_size-1)*dilation
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, dilation=dilation)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.residual = nn.Identity() if in_channels == out_channels else nn.Conv1d(in_channels, out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pad on the left so each output can use only the current and earlier hours.

        Both convolutions keep the time axis the same length, so their result
        can be added to the input at the matching hour.
        """
        if x.ndim != 3:
            raise ValueError("TCN block expects (batch, channels, time)")
        result = self.dropout(self.activation(self.conv1(nn.functional.pad(x, (self.left_padding, 0)))))
        result = self.dropout(self.activation(self.conv2(nn.functional.pad(result, (self.left_padding, 0)))))
        return self.activation(result + self.residual(x))


class TCNRegressor(nn.Module):
    """Use the same network for every grid cell to forecast its next hourly count."""

    def __init__(
        self,
        input_channels: int,
        hidden_channels: Sequence[int],
        kernel_size: int,
        dropout: float,
        auxiliary_features: int,
        output_constraint: str,
    ) -> None:
        """Double the spacing between sampled hours with each successive block.

        The receptive field is the number of hours that can influence the last
        output. Each block has two convolutions, so both count toward that span.
        """
        super().__init__()
        if not hidden_channels or type(auxiliary_features) is not int or auxiliary_features < 0:
            raise ValueError("Register nonempty hidden_channels and nonnegative auxiliary_features")
        if output_constraint not in ("softplus", "relu"):
            raise ValueError("TCN output_constraint must be softplus or relu")
        layers, previous = [], input_channels
        for i, channels in enumerate(hidden_channels):
            layers.append(TemporalBlock(previous, channels, kernel_size, 2**i, dropout))
            previous = channels
        self.blocks = nn.Sequential(*layers)
        self.head = nn.Linear(previous + auxiliary_features, 1)
        self.output = nn.Softplus() if output_constraint == "softplus" else nn.ReLU()
        self.receptive_field = 1 + 2*(kernel_size-1)*(2**len(hidden_channels)-1)
        self.architecture = {"input_channels": input_channels, "hidden_channels": list(hidden_channels),
                             "kernel_size": kernel_size, "dropout": dropout,
                             "auxiliary_features": auxiliary_features, "output_constraint": output_constraint}

    def forward(
        self, history: torch.Tensor, auxiliary: torch.Tensor
    ) -> torch.Tensor:
        """Return one nonnegative count per example.

        The last time step summarizes the history. The output layer combines
        that summary with features known at forecast time, such as the weekday.
        """
        if history.ndim != 3 or auxiliary.ndim != 2 or len(history) != len(auxiliary):
            raise ValueError("History and auxiliary batch dimensions must align")
        encoded = self.blocks(history)[:, :, -1]
        return self.output(self.head(torch.cat([encoded, auxiliary], dim=1))).squeeze(-1)


def train_one_epoch(
    model: TCNRegressor,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> dict[str, float | int]:
    """Update the model once on each training batch and report mean loss per sample.

    Weight each batch loss by its sample count so a short final batch has
    the same influence per example as a full batch.
    """
    model.train()
    device = next(model.parameters()).device
    total, n = 0., 0
    for batch in loader:
        if "target" not in batch:
            raise ValueError("Training loader must supply targets")
        optimizer.zero_grad(set_to_none=True)
        output = model(batch["history"].to(device), batch["auxiliary"].to(device))
        loss = loss_fn(output, batch["target"].to(device))
        if loss.ndim != 0 or not torch.isfinite(loss):
            raise ValueError("Training loss must be a finite scalar mean")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=getattr(model, "gradient_clip", float("inf")), error_if_nonfinite=True)
        optimizer.step()
        count = len(output)
        total += float(loss.detach().cpu())*count
        n += count
    if not n:
        raise ValueError("Training loader is empty")
    return {"loss": total/n, "n_samples": n}


def evaluate_validation(model: nn.Module, loader: DataLoader, loss_fn: Callable) -> dict[str, float]:
    """Measure loss and mean absolute error on the development set with the weights fixed."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    total, absolute_error, n = 0., 0., 0
    try:
        with torch.inference_mode():
            for batch in loader:
                output = model(batch["history"].to(device), batch["auxiliary"].to(device))
                target = batch["target"].to(device)
                loss = loss_fn(output, target)
                if loss.ndim != 0 or not torch.isfinite(loss):
                    raise ValueError("Validation loss must be a finite scalar mean")
                total += float(loss.cpu())*len(output)
                absolute_error += float((output.double()-target.double()).abs().sum().cpu())
                n += len(output)
    finally:
        model.train(was_training)
    if not n:
        raise ValueError("Validation loader is empty")
    return {"loss": total/n, "mae": absolute_error/n}


def train_tcn(
    train_data: dict[str, Any], params: dict[str, Any], seed: int,
    validation_data: dict[str, Any] | None = None,
) -> tuple[TCNRegressor, dict[str, Any]]:
    """Fit the network for the configured number of epochs and return its training history.

    Each feature configuration uses the same settings and seed. The optional
    development set tracks loss and mean absolute error after each epoch.
    """
    if not train_data["sample_index"].split.eq("train").all():
        raise ValueError("Training must only use training samples")
    if validation_data is not None and not validation_data["sample_index"].split.eq("development").all():
        raise ValueError("Validation loss must only use development samples, never test samples")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(params["deterministic"])
    torch.set_num_threads(positive_int(params["num_threads"], "num_threads"))
    dataset = WindowDataset(train_data, train_data["y"])
    loader = DataLoader(dataset, batch_size=positive_int(params["batch_size"], "batch_size"), shuffle=True,
                        num_workers=0, generator=torch.Generator().manual_seed(seed))
    validation_loader = None
    if validation_data is not None:
        validation_loader = DataLoader(WindowDataset(validation_data, validation_data["y"]),
                                      batch_size=params["batch_size"], shuffle=False, num_workers=0,
                                      generator=torch.Generator().manual_seed(seed))
        # Use a separate random generator so validation leaves the training random sequence intact.
    model = TCNRegressor(train_data["history"].shape[1]*2, params["hidden_channels"], params["kernel_size"],
                         params["dropout"], train_data["auxiliary"].shape[1], params["output_constraint"])
    if model.receptive_field < train_data["history"].shape[2]:
        raise ValueError("TCN receptive field does not cover the registered history length")
    device = torch.device(params["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Registered CUDA device is unavailable")
    model.to(device)
    model.gradient_clip = float(params["gradient_clip"])
    if not np.isfinite(model.gradient_clip) or model.gradient_clip <= 0 or params["learning_rate"] <= 0:
        raise ValueError("Gradient clip and learning rate must be positive")
    model.divvy_auxiliary_names = list(train_data["auxiliary_names"])
    model.divvy_history_length = train_data["history"].shape[2]
    losses = {"mse": nn.MSELoss(), "mae": nn.L1Loss()}
    if params["loss"] not in losses:
        raise ValueError("Registered TCN loss must be mse or mae")
    optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"])
    records, started = [], time.perf_counter()
    for epoch in range(positive_int(params["epochs"], "epochs")):
        epoch_start = time.perf_counter()
        row = train_one_epoch(model, loader, optimizer, losses[params["loss"]])
        validation = (evaluate_validation(model, validation_loader, losses[params["loss"]])
                      if validation_loader is not None else None)
        validation_loss = validation["loss"] if validation is not None else None
        validation_mae = validation["mae"] if validation is not None else None
        records.append({"epoch": epoch+1, **row, "validation_loss": validation_loss,
                        "validation_mae": validation_mae,
                        "elapsed_seconds": time.perf_counter()-epoch_start})
        message = f"  epoch {epoch+1}/{params['epochs']}，loss={row['loss']:.4f}"
        if validation_loss is not None:
            message += f"，val_loss={validation_loss:.4f}，val_mae={validation_mae:.4f}"
        print(message, flush=True)
    return model, {"epochs": records, "elapsed_seconds": time.perf_counter()-started, "seed": seed,
                   "parameters": dict(params), "receptive_field": model.receptive_field}


def predict_tcn(model: TCNRegressor, loader: DataLoader) -> pd.DataFrame:
    """Predict departures and return them in the original sample order.

    The loader may visit rows in any order. Each row number identifies the
    grid cell and target hour that should receive that prediction.
    """
    if not isinstance(loader.dataset, WindowDataset):
        raise TypeError("Prediction loader must use WindowDataset")
    dataset = loader.dataset
    if dataset.inputs["auxiliary_names"] != model.divvy_auxiliary_names or dataset.inputs["history"].shape[2] != model.divvy_history_length:
        raise ValueError("Prediction feature names/history length differ from fitted TCN")
    output = np.full(len(dataset), np.nan)
    seen = np.zeros(len(dataset), dtype=bool)
    model.eval()
    device = next(model.parameters()).device
    with torch.inference_mode():
        for batch in loader:
            positions = batch["sample_position"].numpy()
            if (positions < 0).any() or (positions >= len(dataset)).any() or len(set(positions)) != len(positions) or seen[positions].any():
                raise ValueError("Prediction sample positions are repeated or out of range")
            values = model(batch["history"].to(device), batch["auxiliary"].to(device)).cpu().numpy()
            output[positions], seen[positions] = values, True
    if not seen.all() or not np.isfinite(output).all() or (output < 0).any():
        raise ValueError("Prediction loader omitted samples or model produced invalid counts")
    result = dataset.sample_index[SAMPLE_KEYS].copy()
    result["y_pred"] = output
    return result

