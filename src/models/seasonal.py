"""Forecast departures by reusing a past count from the same grid cell."""

from __future__ import annotations

from typing import Any

import pandas as pd
import numpy as np

from ..common import PANEL_KEYS, SAMPLE_KEYS, positive_int, require_columns


def predict_seasonal(
    panel: pd.DataFrame, sample_index: pd.DataFrame, seasonal_rule: dict[str, Any]
) -> pd.DataFrame:
    """Look up one earlier departure count for each target grid cell and hour.

    The experiment uses 24 elapsed hours. The optional weekly rule looks up
    the same local clock time seven days earlier. Every sample must have a
    valid reference hour so the baseline and TCN can be scored on the same rows.
    """
    require_columns(panel, PANEL_KEYS + ["departures", "target_valid"])
    require_columns(sample_index, SAMPLE_KEYS)
    if panel.duplicated(PANEL_KEYS).any() or sample_index.duplicated(SAMPLE_KEYS).any():
        raise ValueError("Panel and sample keys must be unique")
    targets = pd.DatetimeIndex(sample_index.target_hour_utc)
    mode = seasonal_rule["mode"]
    if mode == "absolute_hours":
        reference_times = targets - pd.Timedelta(hours=positive_int(seasonal_rule["lag_hours"], "lag_hours"))
    elif mode == "local_week":
        timezone = seasonal_rule["timezone"]
        local = targets.tz_convert(timezone).tz_localize(None) - pd.Timedelta(days=7)
        reference_times = local.tz_localize(timezone, ambiguous="NaT", nonexistent="NaT").tz_convert("UTC")
    else:
        raise ValueError("Seasonal mode must be absolute_hours or local_week")
    if reference_times.isna().any() or not (reference_times < targets).all():
        raise ValueError("Seasonal reference is unavailable/ambiguous; common sample rules must exclude it")
    index = pd.MultiIndex.from_arrays([sample_index.grid_id, reference_times], names=PANEL_KEYS)
    reference = panel.set_index(PANEL_KEYS).reindex(index)
    if reference.target_valid.isna().any() or not reference.target_valid.all() or not np.isfinite(reference.departures).all():
        raise ValueError("Seasonal reference missing for common samples; refusing to silently drop rows")
    result = sample_index[SAMPLE_KEYS].copy()
    result["y_pred"] = reference.departures.to_numpy(dtype=float)
    return result
