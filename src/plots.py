"""Plot the experiment's recorded losses, forecast errors, and running times."""

from __future__ import annotations

from typing import Any

import pandas as pd
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle
from matplotlib.colors import TwoSlopeNorm
from matplotlib import colormaps

from .common import RUN_KEYS, require_columns


def _figure(*, rows=1, columns=1, width=11, height=5):
    figure = Figure(figsize=(width, height), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(rows, columns, squeeze=False)
    return figure, axes


def plot_loss_curves(history: pd.DataFrame) -> Figure:
    """Show each feature set in its own panel, with solid training and dashed validation curves."""
    require_columns(history, ["config", "seed", "epoch", "loss_name", "train_loss", "validation_loss"])
    if set(history.config) != {"A", "B", "C", "D"} or history.duplicated(["config", "seed", "epoch"]).any():
        raise ValueError("Loss curves require one row per A/B/C/D, seed and epoch")
    values = history[["train_loss", "validation_loss"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or history.loss_name.nunique() != 1:
        raise ValueError("Loss curves require finite nonnegative values under the same loss function")
    figure, axes = _figure(rows=2, columns=2, width=12, height=8)
    colors = {seed: colormaps["tab10"](i % 10) for i, seed in enumerate(sorted(history.seed.unique()))}
    upper = float(values.max())*1.08 or 1.
    for ax, config in zip(axes.flat, ("A", "B", "C", "D")):
        frame = history.loc[history.config.eq(config)]
        for seed, curve in frame.groupby("seed", sort=True):
            curve = curve.sort_values("epoch")
            ax.plot(curve.epoch, curve.train_loss, color=colors[seed], marker="o", label=f"Train / seed {seed}")
            ax.plot(curve.epoch, curve.validation_loss, color=colors[seed], marker="o", linestyle="--", label=f"Validation / seed {seed}")
        ax.set(title=f"Configuration {config}", xlabel="Epoch", ylabel=f"{history.loss_name.iloc[0].upper()} loss", ylim=(0, upper))
        ax.set_xticks(sorted(frame.epoch.unique()))
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    figure.suptitle("TCN training and validation loss")
    return figure


def plot_audit_summary(audit_report: dict[str, Any]) -> Figure:
    """Show missing fields and how many rides qualify as departures or as trips between cells."""
    if audit_report["rows"] <= 0:
        raise ValueError("Audit report needs a positive raw-row denominator")
    fig, axes = _figure(columns=2)
    counts = audit_report["missing_counts"]
    axes[0, 0].barh(list(counts), list(counts.values()), color="#527c9c")
    axes[0, 0].set(title="Missing raw fields", xlabel="Rows")
    keys = ["rows", "departure_valid_rows", "od_valid_rows"]
    values = [audit_report[k] for k in keys]
    axes[0, 1].bar(["Raw", "Valid departure", "Valid OD"], values, color=["#8994a1", "#247f8b", "#c48a39"])
    axes[0, 1].set(title="Validity counts (different definitions)", ylabel="Rows")
    fig.suptitle(audit_report.get("title", "Data audit — selected source interval"))
    return fig


def plot_ablation_results(
    metrics: pd.DataFrame, intervals: pd.DataFrame | None
) -> Figure:
    """Plot MAE for each model and the date-block intervals for paired MAE differences."""
    require_columns(metrics, RUN_KEYS + ["mae", "rmse"])
    if metrics.empty:
        raise ValueError("Metrics cannot be empty")
    ci = intervals.loc[intervals.metric.eq("mae_difference")] if intervals is not None and not intervals.empty else None
    fig, axes = _figure(columns=2, width=13, height=max(5, 0.25*len(ci)) if ci is not None else 5)
    grouped = list(metrics.groupby(["model", "config"], sort=True))
    for i, ((model, config), group) in enumerate(grouped):
        axes[0, 0].scatter(group.mae, np.full(len(group), i), alpha=0.65, color="#247f8b", s=25)
        axes[0, 0].scatter(group.mae.mean(), i, marker="|", color="black", s=180)
    axes[0, 0].set_yticks(range(len(grouped)), [f"{m} / {c}" for (m, c), _ in grouped])
    axes[0, 0].set(title="TCN feature ablation; seasonal reference", xlabel="MAE (lower is better)")
    if ci is None:
        axes[0, 1].text(0.5, 0.5, "No uncertainty intervals supplied", ha="center", transform=axes[0, 1].transAxes)
    else:
        for i, row in enumerate(ci.itertuples()):
            axes[0, 1].hlines(i, row.lower, row.upper, color="#527c9c", linewidth=2)
            axes[0, 1].scatter(row.estimate, i, color="#b65e42", s=18)
        axes[0, 1].set_yticks(range(len(ci)), [f"{r.model} {r.candidate}-{r.reference} s{r.seed}" for r in ci.itertuples()])
        axes[0, 1].axvline(0, color="gray", linewidth=1)
        axes[0, 1].set(title="Pointwise date-block intervals", xlabel="Candidate MAE minus reference MAE")
    return fig


def plot_grid_improvement(
    grid_metrics: pd.DataFrame, grid_geometry: pd.DataFrame
) -> Figure:
    """Map the candidate's MAE minus the reference MAE for each grid cell.

    Blue marks smaller errors, red marks larger errors, and gray marks missing values.
    """
    require_columns(grid_metrics, ["grid_id", "mae_difference"])
    require_columns(grid_geometry, ["grid_id", "x_min", "x_max", "y_min", "y_max"])
    if grid_metrics.grid_id.duplicated().any() or grid_geometry.grid_id.duplicated().any():
        raise ValueError("Select one model/comparison/seed before plotting a map")
    merged = grid_geometry.merge(grid_metrics, on="grid_id", how="left", validate="one_to_one")
    values = merged.mae_difference.to_numpy(dtype=float)
    finite = np.isfinite(values)
    limit = max(float(np.abs(values[finite]).max()), 1e-9) if finite.any() else 1
    fig, axes = _figure(width=8, height=6)
    ax = axes[0, 0]
    patches = [Rectangle((r.x_min, r.y_min), r.x_max-r.x_min, r.y_max-r.y_min) for r in merged.itertuples()]
    collection = PatchCollection(patches, cmap="RdBu_r", norm=TwoSlopeNorm(0, vmin=-limit, vmax=limit), edgecolor="white", linewidth=0.5)
    collection.set_array(np.ma.masked_invalid(values))
    collection.cmap = collection.cmap.copy()
    collection.cmap.set_bad("#bdbdbd")
    ax.add_collection(collection)
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set(xlabel="Projected x (m)", ylabel="Projected y (m)", title="Grid MAE change: blue improves, red worsens")
    fig.colorbar(collection, ax=ax, label="Candidate MAE minus reference MAE")
    ax.text(0.01, 0.01, f"Unknown: {int((~finite).sum())} grids", transform=ax.transAxes)
    return fig


def plot_prediction_cases(
    predictions: pd.DataFrame, selected_cases: pd.DataFrame
) -> Figure:
    """Plot observed departures and the A and D forecasts for the selected cells and dates."""
    require_columns(selected_cases, ["grid_id", "start", "end_exclusive", "model", "seed", "reason"])
    if selected_cases.empty:
        raise ValueError("Cases must be selected before plotting")
    fig, axes = _figure(rows=len(selected_cases), width=12, height=3.5*len(selected_cases))
    for ax, case in zip(axes[:, 0], selected_cases.itertuples()):
        start, end = pd.Timestamp(case.start), pd.Timestamp(case.end_exclusive)
        frame = predictions.loc[predictions.grid_id.eq(case.grid_id) & predictions.model.eq(case.model)
                                & predictions.seed.eq(case.seed) & predictions.target_hour_utc.ge(start)
                                & predictions.target_hour_utc.lt(end)]
        frames = {c: frame.loc[frame.config.eq(c)].set_index("target_hour_utc").sort_index() for c in ("A", "D")}
        if frames["A"].empty or not frames["A"].index.equals(frames["D"].index):
            raise ValueError("Selected case must have paired A/D predictions")
        hours = pd.date_range(start, end, freq="h", inclusive="left")
        first, second = frames["A"].reindex(hours), frames["D"].reindex(hours)
        ax.plot(hours, first.y_true, label="Observed", color="black", linewidth=1.5)
        ax.plot(hours, first.y_pred, label="A", color="#527c9c", alpha=0.9)
        ax.plot(hours, second.y_pred, label="D", color="#b65e42", alpha=0.9)
        ax.set(title=f"{case.model} / {case.grid_id} / seed {case.seed} — {case.reason}", ylabel="Departures", xlabel="Time (UTC)")
        ax.legend(loc="upper right", ncols=3)
    return fig


def plot_accuracy_cost(metrics: pd.DataFrame, resource_records: pd.DataFrame) -> Figure:
    """Plot MAE against the recorded training and prediction time for each model run."""
    require_columns(metrics, RUN_KEYS + ["mae"])
    require_columns(resource_records, RUN_KEYS + ["stage", "elapsed_seconds"])
    selected = resource_records.loc[resource_records.stage.isin(["train", "predict"])]
    costs = selected.groupby(RUN_KEYS, dropna=False).elapsed_seconds.sum(min_count=1).reset_index()
    merged = metrics.merge(costs, on=RUN_KEYS, how="left", validate="one_to_one")
    fig, axes = _figure(width=9, height=6)
    ax = axes[0, 0]
    markers = {"A": "o", "B": "^", "C": "s", "D": "D", "baseline": "x"}
    colors = {"seasonal": "#8994a1", "tcn": "#b65e42"}
    for (model, config), group in merged.groupby(["model", "config"], sort=True):
        valid = np.isfinite(group.elapsed_seconds) & group.elapsed_seconds.gt(0)
        ax.scatter(group.loc[valid, "elapsed_seconds"], group.loc[valid, "mae"], label=f"{model}/{config}",
                   marker=markers.get(config, "o"), color=colors.get(model, "black"), alpha=0.8)
    ax.set(xscale="log", xlabel="Recorded training + prediction seconds (log scale)", ylabel="MAE",
           title="Accuracy and model cost — TCN and seasonal reference")
    ax.legend(fontsize=8, ncols=2)
    unknown = int(merged.elapsed_seconds.isna().sum())
    ax.text(0.01, 0.01, f"Missing cost records: {unknown}; excludes shared data preparation and parameter search", fontsize=8, transform=ax.transAxes)
    return fig
