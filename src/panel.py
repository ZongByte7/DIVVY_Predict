"""Build an hourly departure table with one row per grid cell and UTC hour."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from .common import PANEL_KEYS, local_interval, positive_int, require_columns, utc_timestamp


def coverage_mask(frame: pd.DataFrame, coverage_report: dict[str, Any]) -> pd.Series:
    """Flag hours with known counts. Each reported gap includes its start and excludes its end."""
    valid = pd.Series(True, index=frame.index)
    for issue in coverage_report.get("issues", []):
        mask = frame["hour_utc"].ge(utc_timestamp(issue["start"])) & frame["hour_utc"].lt(utc_timestamp(issue["end_exclusive"]))
        if issue.get("grid_id") is not None:
            mask &= frame["grid_id"].eq(issue["grid_id"])
        valid.loc[mask] = False
    return valid


def aggregate_hourly_departures(clean_chunks: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Sum valid departures across chunks by starting cell and UTC hour."""
    total = pd.Series(dtype="int64", name="departures")
    for chunk in clean_chunks:
        require_columns(chunk, ["departure_valid", "start_grid_id", "hour_utc"])
        eligible = chunk.loc[chunk["departure_valid"], ["start_grid_id", "hour_utc"]]
        if eligible.isna().any().any():
            raise ValueError("An eligible departure has missing grid/time")
        counts = eligible.groupby(["start_grid_id", "hour_utc"], observed=True).size()
        counts.index.names = PANEL_KEYS
        total = counts if total.empty else total.add(counts, fill_value=0)
    if total.empty:
        return pd.DataFrame(columns=PANEL_KEYS + ["departures"])
    return total.astype("int64").rename("departures").reset_index().sort_values(PANEL_KEYS).reset_index(drop=True)


def fit_panel_rules(
    train_counts: pd.DataFrame, audit_report: dict[str, Any], config: dict[str, Any]
) -> dict[str, Any]:
    """Use training counts to choose study cells and assign activity groups.

    Each cell must meet the minimum departure and active-hour thresholds.
    Save its boundaries, center, and mean departures per known training hour
    for use in later periods.
    """
    require_columns(train_counts, PANEL_KEYS + ["departures"])
    start, end = local_interval(config["splits_local"]["train"], config["source_timezone"])
    if not (train_counts["hour_utc"].ge(start) & train_counts["hour_utc"].lt(end)).all():
        raise ValueError("fit_panel_rules received non-training counts")
    rules = config["panel_rules"]
    for key in ["min_total_departures", "min_active_hours"]:
        if rules[key] < 0:
            raise ValueError(f"{key} cannot be negative")
    summary = train_counts.groupby("grid_id", observed=True)["departures"].agg(total="sum", active_hours=lambda values: int(values.gt(0).sum()))
    summary = summary.loc[(summary["total"] >= rules["min_total_departures"]) & (summary["active_hours"] >= rules["min_active_hours"])]
    if summary.empty:
        raise ValueError("No grids satisfy the training-only region rules")
    qs = np.asarray(rules["activity_quantiles"], dtype=float)
    if qs.shape != (2,) or not (0 < qs[0] < qs[1] < 1):
        raise ValueError("activity_quantiles must contain two increasing quantiles in (0,1)")
    thresholds = summary["total"].quantile(qs).to_numpy()
    summary["activity_group"] = np.where(summary["total"] <= thresholds[0], "low", np.where(summary["total"] <= thresholds[1], "medium", "high"))
    hours = pd.date_range(start, end, freq="h", inclusive="left")
    coverage = {"issues": audit_report.get("coverage_issues", [])}
    known_hours = {grid: int(coverage_mask(pd.DataFrame({"grid_id": grid, "hour_utc": hours}), coverage).sum())
                   for grid in summary.index}
    summary["known_training_hours"] = pd.Series(known_hours)
    if summary.known_training_hours.le(0).any():
        raise ValueError("A research grid has no known training hours")
    summary["train_mean"] = summary["total"] / summary["known_training_hours"]
    spec = config["grid"]
    origin, size = spec["origin"], spec["cell_size_m"]
    table = summary.reset_index().sort_values("grid_id").reset_index(drop=True)
    cells = np.asarray([[int(part) for part in str(value).split(":")] for value in table["grid_id"]])
    for dimension, name in enumerate(["x", "y"]):
        table[name + "_min"] = origin[dimension] + cells[:, dimension] * size
        table[name + "_max"] = table[name + "_min"] + size
        table["center_" + name] = table[name + "_min"] + size / 2
    return {"grid_ids": table["grid_id"].tolist(), "grid_table": table,
            "activity_thresholds": thresholds.tolist(), "grid_spec": spec,
            "train_interval": [start.isoformat(), end.isoformat()],
            "max_panel_rows": positive_int(config["resources"]["max_panel_rows"], "max_panel_rows"),
            "audit_rows": audit_report["rows"]}


def build_hourly_panel(
    counts: pd.DataFrame,
    fitted_rules: dict[str, Any],
    coverage_report: dict[str, Any],
) -> pd.DataFrame:
    """Build a continuous UTC time series for every study cell.

    In hours with known coverage, a cell with no rides gets a count of zero.
    Flag uncertain hours and leave their counts missing.
    """
    start, end = utc_timestamp(coverage_report["start"]), utc_timestamp(coverage_report["end_exclusive"])
    hours = pd.date_range(start, end, freq="h", inclusive="left")
    grids = fitted_rules["grid_ids"]
    if not grids or not len(hours):
        raise ValueError("Cannot build an empty panel")
    if len(hours) * len(grids) > fitted_rules["max_panel_rows"]:
        raise MemoryError("Panel exceeds the configured max_panel_rows; review resources before proceeding")
    index = pd.MultiIndex.from_product([grids, hours], names=PANEL_KEYS)
    selected = counts.loc[counts["grid_id"].isin(grids) & counts["hour_utc"].ge(start) & counts["hour_utc"].lt(end)]
    if selected.duplicated(PANEL_KEYS).any():
        raise ValueError("Counts must be aggregated before building the panel")
    panel = selected.set_index(PANEL_KEYS).reindex(index).reset_index()
    panel["departures"] = pd.to_numeric(panel["departures"], errors="raise").fillna(0).astype(float)
    panel["target_valid"] = coverage_mask(panel, coverage_report)
    panel["missing_reason"] = ""
    for issue in coverage_report.get("issues", []):
        mask = panel["hour_utc"].ge(utc_timestamp(issue["start"])) & panel["hour_utc"].lt(utc_timestamp(issue["end_exclusive"]))
        if issue.get("grid_id") is not None:
            mask &= panel["grid_id"].eq(issue["grid_id"])
        panel.loc[mask, "missing_reason"] = panel.loc[mask, "missing_reason"] + str(issue["reason"]) + ";"
    panel.loc[~panel["target_valid"], "departures"] = np.nan
    return panel


def validate_panel(panel: pd.DataFrame, expected_counts: pd.DataFrame) -> None:
    """Check that every grid cell has one row for each hour on the same UTC timeline.

    Known counts must be nonnegative integers and match the aggregated rides
    for that cell and hour. Unknown hours must have a missing count and a reason.
    """
    require_columns(panel, PANEL_KEYS + ["departures", "target_valid", "missing_reason"])
    if panel.empty or panel.duplicated(PANEL_KEYS).any():
        raise ValueError("Panel must be nonempty with unique keys")
    if not isinstance(panel["hour_utc"].dtype, pd.DatetimeTZDtype) or str(panel["hour_utc"].dt.tz) != "UTC":
        raise ValueError("Panel hours must be timezone-aware UTC")
    hours = pd.date_range(panel["hour_utc"].min(), panel["hour_utc"].max(), freq="h")
    for _, group in panel.groupby("grid_id", sort=False):
        if not pd.DatetimeIndex(group["hour_utc"].sort_values()).equals(hours):
            raise ValueError("Panel does not contain a common continuous hour axis")
    valid = panel["target_valid"].astype(bool)
    values = panel.loc[valid, "departures"].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
        raise ValueError("Known departures must be finite nonnegative integers")
    if panel.loc[~valid, "departures"].notna().any() or panel.loc[~valid, "missing_reason"].eq("").any():
        raise ValueError("Unknown hours require missing counts and an explicit reason")
    actual = panel.loc[valid].set_index(PANEL_KEYS)["departures"].sort_index()
    expected = expected_counts.set_index(PANEL_KEYS)["departures"]
    if expected.index.has_duplicates:
        raise ValueError("Expected counts contain duplicate keys")
    extra = expected.index.difference(actual.index)
    if len(extra) and expected.loc[extra].ne(0).any():
        raise ValueError("Expected count scope differs from valid panel scope")
    expected = expected.reindex(actual.index, fill_value=0)
    if not np.array_equal(actual.to_numpy(), expected.to_numpy()):
        raise ValueError("Per-key counts are not conserved")
