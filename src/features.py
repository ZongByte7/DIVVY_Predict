"""Build the shared sample table and the history used for each forecast.

Each sample has a grid cell, target hour, dataset split, and observed count.
History is arranged as (samples, channels, hours), from oldest to newest.
The observed count is kept separately as the training target.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
import pandas as pd

from .common import PANEL_KEYS, SAMPLE_KEYS, local_interval, positive_int, require_columns


class HistoryArray:
    """Read past hours from a shared grid-by-time array when a sample or batch is requested."""

    def __init__(self, values, grid_positions, time_positions, length, enabled=None):
        self.values = values
        self.grid_positions = np.asarray(grid_positions, dtype=np.int64)
        self.time_positions = np.asarray(time_positions, dtype=np.int64)
        self.length = length
        self.enabled = np.ones(values.shape[2], dtype=bool) if enabled is None else np.asarray(enabled, dtype=bool)
        self.shape = (len(self.grid_positions), values.shape[2], length)

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, index):
        g, t = self.grid_positions[index], self.time_positions[index]
        offsets = np.arange(-self.length, 0)
        if np.ndim(g) == 0:
            result = self.values[g, t + offsets].T.copy()
            result[~self.enabled] = 0
        else:
            result = self.values[g[:, None], t[:, None] + offsets].transpose(0, 2, 1).copy()
            result[:, ~self.enabled] = 0
        return result

    def subset(self, index):
        return HistoryArray(self.values, self.grid_positions[index], self.time_positions[index], self.length, self.enabled)

    def select_channels(self, enabled):
        return HistoryArray(self.values, self.grid_positions, self.time_positions, self.length, enabled)


class ScaledHistory:
    def __init__(self, history, valid, mean, scale):
        self.history, self.valid, self.mean, self.scale = history, valid, mean, scale
        self.shape = history.shape

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, index):
        raw, valid = self.history[index], self.valid[index]
        return np.where(valid, (raw - self.mean[:, None]) / self.scale[:, None], 0).astype(np.float32)

    def subset(self, index):
        return ScaledHistory(take_rows(self.history, index), take_rows(self.valid, index), self.mean, self.scale)


def take_rows(value, index):
    return value.subset(index) if hasattr(value, "subset") else value[index]


def subset_inputs(inputs: dict, index) -> dict:
    """Select the same rows from every input and keep history windows available on demand."""
    result = dict(inputs)
    for key in ("history", "history_valid", "neighbor_count", "no_neighbors", "auxiliary", "y", "X"):
        if key in inputs:
            value = inputs[key]
            result[key] = value.iloc[index].reset_index(drop=True) if isinstance(value, (pd.DataFrame, pd.Series)) else take_rows(value, index)
    result["sample_index"] = inputs["sample_index"].iloc[index].reset_index(drop=True)
    return result


def _panel_axes(panel):
    require_columns(panel, PANEL_KEYS + ["departures", "target_valid"])
    if panel.empty or panel.duplicated(PANEL_KEYS).any():
        raise ValueError("Panel must be nonempty with unique keys")
    if not isinstance(panel.hour_utc.dtype, pd.DatetimeTZDtype) or str(panel.hour_utc.dt.tz) != "UTC":
        raise ValueError("Panel hours must be timezone-aware UTC")
    if not panel.hour_utc.eq(panel.hour_utc.dt.floor("h")).all():
        raise ValueError("Panel timestamps must be whole hours")
    grids = pd.Index(sorted(panel.grid_id.unique()))
    hours = pd.date_range(panel.hour_utc.min(), panel.hour_utc.max(), freq="h")
    index = pd.MultiIndex.from_product([grids, hours], names=PANEL_KEYS)
    aligned = panel.set_index(PANEL_KEYS).reindex(index)
    if aligned.target_valid.isna().any():
        raise ValueError("Each grid must have a common continuous hour axis")
    values = aligned.departures.to_numpy(dtype=float).reshape(len(grids), len(hours))
    valid = aligned.target_valid.to_numpy(dtype=bool).reshape(values.shape)
    if not np.isfinite(values[valid]).all() or (values[valid] < 0).any():
        raise ValueError("Valid departures must be finite and nonnegative")
    return grids, hours, index, values, valid


def build_sample_index(
    panel: pd.DataFrame,
    split_rules: dict[str, Any],
    history_length: int,
    validity_rules: dict[str, Any],
) -> pd.DataFrame:
    """Choose the grid cells and hours used by every model and feature configuration.

    Each target counts departures during the hour starting at its timestamp.
    Keep rows with a known target, a usable baseline, and enough earlier hours
    on the time axis. The history policy determines how missing counts are handled.
    A window can use past hours from the preceding split.
    """
    length = positive_int(history_length, "history_length")
    grids, hours, _, values, valid = _panel_axes(panel)
    policy = validity_rules["history_missing_policy"]
    if policy not in ("mask", "complete"):
        raise ValueError("history_missing_policy must be mask or complete")
    lag = positive_int(validity_rules.get("baseline_lag_hours", length), "baseline_lag_hours")
    eligible = valid.copy()
    eligible[:, :max(length, lag)] = False
    if policy == "complete":
        cumulative = np.pad(np.cumsum(valid, axis=1), ((0, 0), (1, 0)))
        for t in range(length, len(hours)):
            eligible[:, t] &= cumulative[:, t] - cumulative[:, t-length] == length
    if lag < len(hours):
        eligible[:, lag:] &= valid[:, :-lag]
    timezone = split_rules["timezone"]
    split_names = np.full(len(hours), "", dtype=object)
    for name in ("train", "development", "test"):
        if name not in split_rules:
            continue
        start, end = local_interval(split_rules[name], timezone)
        mask = (hours >= start) & (hours < end)
        if np.any(split_names[mask] != ""):
            raise ValueError("Split intervals overlap")
        split_names[mask] = name
    eligible &= split_names[None, :] != ""
    g, t = np.nonzero(eligible)
    result = pd.DataFrame({"grid_id": grids.take(g), "target_hour_utc": hours.take(t),
                           "split": split_names[t], "y_true": values[g, t]})
    result.attrs["sample_selection"] = {"panel_rows": int(values.size), "selected": len(result),
                                        "history_missing_policy": policy, "baseline_lag_hours": lag}
    return result


def make_calendar_features(sample_index: pd.DataFrame, timezone: str) -> pd.DataFrame:
    """Encode the local hour, weekday, and month as cycles and add a weekend flag.

    UTC timestamps keep the two occurrences of a repeated local hour distinct.
    """
    require_columns(sample_index, SAMPLE_KEYS)
    times = pd.to_datetime(sample_index.target_hour_utc, utc=True).dt.tz_convert(timezone)
    result = sample_index[SAMPLE_KEYS].copy()
    for name, values, period in (("hour", times.dt.hour, 24), ("weekday", times.dt.dayofweek, 7),
                                 ("month", times.dt.month - 1, 12)):
        result[name + "_sin"] = np.sin(2 * np.pi * values / period)
        result[name + "_cos"] = np.cos(2 * np.pi * values / period)
    result["weekend"] = (times.dt.dayofweek >= 5).astype(float)
    return result


def build_history_windows(
    panel: pd.DataFrame,
    spatial_history: Mapping[str, pd.DataFrame] | None,
    sample_index: pd.DataFrame,
    history_length: int,
) -> dict[str, Any]:
    """Collect the hours directly before each forecast, from oldest to newest.

    The three channels hold departures for the cell itself, its geographic
    neighbors, and its trip-flow neighbors. Each has a matching validity mask.
    The target hour is excluded from every window.
    """
    length = positive_int(history_length, "history_length")
    grids, hours, index, own, own_valid = _panel_axes(panel)
    require_columns(sample_index, SAMPLE_KEYS)
    if sample_index.duplicated(SAMPLE_KEYS).any():
        raise ValueError("Sample keys must be unique")
    g = grids.get_indexer(sample_index.grid_id)
    t = hours.get_indexer(sample_index.target_hour_utc)
    if (g < 0).any() or (t < length).any():
        raise ValueError("Samples must exist in panel and have a complete preceding time axis")
    values = np.zeros((*own.shape, 3), dtype=np.float32)
    validity = np.zeros(values.shape, dtype=bool)
    values[:, :, 0], validity[:, :, 0] = np.where(own_valid, own, 0), own_valid
    counts = np.zeros((len(sample_index), 3), dtype=np.float32)
    absent = np.zeros((len(sample_index), 3), dtype=bool)
    for channel, name in enumerate(("geo", "od"), 1):
        if not spatial_history or name not in spatial_history:
            absent[:, channel] = True
            continue
        frame = spatial_history[name]
        require_columns(frame, PANEL_KEYS + ["neighbor_departures", "history_valid", "neighbor_count", "no_neighbors"])
        if frame.duplicated(PANEL_KEYS).any():
            raise ValueError("Spatial history contains duplicate keys")
        aligned = frame.set_index(PANEL_KEYS).reindex(index)
        if aligned.history_valid.isna().any():
            raise ValueError("Spatial histories must cover the same grid-hour panel")
        good = aligned.history_valid.to_numpy(dtype=bool).reshape(own.shape)
        raw = aligned.neighbor_departures.to_numpy(dtype=float).reshape(own.shape)
        if not np.isfinite(raw[good]).all():
            raise ValueError("Valid spatial history must be finite")
        values[:, :, channel], validity[:, :, channel] = np.where(good, raw, 0), good
        # Read the fixed neighbor counts and flags at the last hour before the forecast.
        counts[:, channel] = aligned.neighbor_count.to_numpy().reshape(own.shape)[g, t-1]
        absent[:, channel] = aligned.no_neighbors.to_numpy().reshape(own.shape)[g, t-1]
    return {"sample_index": sample_index.reset_index(drop=True).copy(),
            "history": HistoryArray(values, g, t, length), "history_valid": HistoryArray(validity, g, t, length),
            "channel_names": ["own", "geo", "od"], "neighbor_count": counts, "no_neighbors": absent}


def select_feature_config(
    inputs: dict[str, Any], config_name: Literal["A", "B", "C", "D"]
) -> dict[str, Any]:
    """Choose which histories the TCN can use while keeping the input shape fixed.

    A uses the cell's own history. B adds geographic neighbors, C adds
    trip-flow neighbors, and D adds both. Switching a channel off also zeros
    its validity mask, neighbor count, and missing-neighbor flag.
    """
    configurations = {"A": [True, False, False], "B": [True, True, False],
                      "C": [True, False, True], "D": [True, True, True]}
    if config_name not in configurations or inputs["channel_names"] != ["own", "geo", "od"]:
        raise ValueError("Expected config A/B/C/D and channels own,geo,od")
    enabled = np.asarray(configurations[config_name], dtype=bool)
    result = dict(inputs)
    for key in ("history", "history_valid"):
        value = inputs[key]
        if hasattr(value, "select_channels"):
            result[key] = value.select_channels(enabled)
        else:
            result[key] = np.asarray(value).copy()
            result[key][:, ~enabled] = 0
    for key in ("neighbor_count", "no_neighbors"):
        result[key] = np.asarray(inputs[key]).copy()
        result[key][:, ~enabled] = 0
    result.update(config_name=config_name, enabled_channels=enabled.tolist())
    # Rebuild the extra features after channel selection so their flags match this configuration.
    result.pop("auxiliary", None)
    return result


def attach_auxiliary(windows, calendar, region_info):
    keys = windows["sample_index"][SAMPLE_KEYS]
    if calendar.duplicated(SAMPLE_KEYS).any() or region_info.duplicated(["grid_id"]).any():
        raise ValueError("Calendar/region keys must be unique")
    aligned = keys.merge(calendar, on=SAMPLE_KEYS, how="left", validate="one_to_one", sort=False)
    columns = [c for c in calendar if c not in SAMPLE_KEYS]
    region_columns = [c for c in ("center_x", "center_y", "train_mean") if c in region_info]
    aligned = aligned.merge(region_info[["grid_id"] + region_columns], on="grid_id", how="left", validate="many_to_one", sort=False)
    columns += region_columns
    auxiliary = aligned[columns].to_numpy(dtype=np.float32)
    if not np.isfinite(auxiliary).all():
        raise ValueError("Calendar/region inputs must be aligned, numeric and finite")
    # Keep the same four neighbor fields for all configurations. Disabled fields contain zeros.
    flags = np.column_stack([windows["neighbor_count"][:, 1:], windows["no_neighbors"][:, 1:]]).astype(np.float32)
    result = dict(windows)
    result["auxiliary"] = np.column_stack([auxiliary, flags])
    result["auxiliary_names"] = columns + ["geo_neighbors", "od_neighbors", "geo_absent", "od_absent"]
    result["y"] = windows["sample_index"].y_true.to_numpy(dtype=np.float32)
    return result


class FeatureTransformer:
    """Scale inputs with training statistics and keep a mask alongside missing history values."""

    def transform(self, inputs):
        result = dict(inputs)
        if inputs["auxiliary_names"] != self.names:
            raise ValueError("Feature order differs from fitted transformer")
        values = np.asarray(inputs["auxiliary"], dtype=np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Feature values must be finite")
        result["auxiliary"] = ((values - self.mean) / self.scale).astype(np.float32)
        result["history"] = ScaledHistory(inputs["history"], inputs["history_valid"], self.history_mean, self.history_scale)
        return result


def fit_feature_transformer(train_inputs: dict[str, Any]) -> Any:
    """Estimate means and standard deviations from training features and observed training history."""
    samples = train_inputs["sample_index"]
    if samples.empty or not samples["split"].eq("train").all():
        raise ValueError("Transformer must be fitted on nonempty training samples only")
    transformer = FeatureTransformer()
    transformer.names = list(train_inputs["auxiliary_names"])
    values = np.asarray(train_inputs["auxiliary"], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Training features must be finite")
    transformer.mean = values.mean(axis=0).astype(np.float32)
    transformer.scale = values.std(axis=0).astype(np.float32)
    transformer.scale[transformer.scale < 1e-8] = 1
    total, squares, count = np.zeros(3), np.zeros(3), np.zeros(3)
    for start in range(0, len(samples), 2048):
        sl = slice(start, start+2048)
        history = train_inputs["history"][sl].astype(np.float64)
        valid = train_inputs["history_valid"][sl]
        total += np.where(valid, history, 0).sum(axis=(0, 2))
        squares += np.where(valid, history**2, 0).sum(axis=(0, 2))
        count += valid.sum(axis=(0, 2))
    transformer.history_mean = total / np.maximum(count, 1)
    transformer.history_scale = np.sqrt(np.maximum(squares / np.maximum(count, 1) - transformer.history_mean**2, 0))
    transformer.history_scale[transformer.history_scale < 1e-8] = 1
    return transformer
