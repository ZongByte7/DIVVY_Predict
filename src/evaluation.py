"""Score forecasts on the same grid-hours and compare errors across feature sets."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from .common import RUN_KEYS, SAMPLE_KEYS, positive_int, require_columns


def validate_predictions(predictions: pd.DataFrame, sample_index: pd.DataFrame) -> None:
    """Check that each model run predicts every reference grid-hour exactly once.

    Match rows by grid cell and target hour, then verify their observed counts
    and check that predictions are finite and nonnegative.
    """
    require_columns(predictions, SAMPLE_KEYS + RUN_KEYS + ["y_true", "y_pred"])
    require_columns(sample_index, SAMPLE_KEYS + ["y_true"])
    if sample_index.empty or sample_index.duplicated(SAMPLE_KEYS).any():
        raise ValueError("Reference samples must be nonempty and unique")
    if predictions.empty or predictions[SAMPLE_KEYS + RUN_KEYS].isna().any().any():
        raise ValueError("Predictions must have complete sample/run identifiers")
    reference = sample_index.set_index(SAMPLE_KEYS).y_true
    for identity, group in predictions.groupby(RUN_KEYS, sort=False, dropna=False):
        if group.duplicated(SAMPLE_KEYS).any() or len(group) != len(reference):
            raise ValueError(f"Missing, extra or duplicate samples for {identity}")
        aligned = group.set_index(SAMPLE_KEYS).reindex(reference.index)
        if not np.array_equal(aligned.y_true.to_numpy(), reference.to_numpy()):
            raise ValueError(f"Sample keys or labels differ for {identity}")
        compute_metrics(aligned.y_true, aligned.y_pred)
        if (aligned.y_pred < 0).any() or (aligned.y_true < 0).any():
            raise ValueError("Counts/predictions must satisfy the nonnegative output constraint")


def compute_metrics(
    y_true: Sequence[float] | np.ndarray | pd.Series,
    y_pred: Sequence[float] | np.ndarray | pd.Series,
) -> dict[str, float | int]:
    """Return the mean absolute error, root mean squared error, and sample count.

    Both errors are measured in departures per grid-hour. Squaring the errors
    before taking the root gives large misses more weight in RMSE.
    """
    truth, prediction = np.asarray(y_true, dtype=np.float64), np.asarray(y_pred, dtype=np.float64)
    if truth.ndim != 1 or prediction.shape != truth.shape or not truth.size:
        raise ValueError("Metrics require equally sized nonempty one-dimensional arrays")
    if not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError("Metrics do not silently drop non-finite values")
    difference = prediction - truth
    return {"mae": float(np.mean(np.abs(difference))),
            "rmse": float(np.sqrt(np.mean(difference**2))), "n_samples": len(truth)}


def _validate_table(predictions):
    require_columns(predictions, SAMPLE_KEYS + RUN_KEYS + ["y_true", "y_pred"])
    first = next(iter(predictions.groupby(RUN_KEYS, sort=False)), None)
    if first is None:
        raise ValueError("Prediction table cannot be empty")
    reference = first[1][SAMPLE_KEYS + ["y_true"]]
    validate_predictions(predictions, reference)


def _pairs(predictions, comparisons):
    _validate_table(predictions)
    for (model, seed), group in predictions.groupby(["model", "seed"], sort=False):
        configs = set(group.config)
        if model == "seasonal" and configs == {"baseline"}:
            continue
        for candidate, reference in comparisons:
            if candidate not in configs or reference not in configs:
                raise ValueError(f"Missing comparison {candidate}/{reference} for {model}, seed={seed}")
            left = group.loc[group.config.eq(candidate)].set_index(SAMPLE_KEYS).sort_index()
            right = group.loc[group.config.eq(reference)].set_index(SAMPLE_KEYS).reindex(left.index)
            paired = left[["y_true"]].copy()
            paired["candidate"] = left.y_pred
            paired["reference"] = right.y_pred
            yield {"model": model, "seed": seed, "candidate": candidate, "reference": reference}, paired.reset_index()


def _difference(frame, epsilon):
    a = compute_metrics(frame.y_true, frame.candidate)
    b = compute_metrics(frame.y_true, frame.reference)
    near_zero = b["mae"] <= epsilon
    return {"candidate_mae": a["mae"], "reference_mae": b["mae"],
            "candidate_rmse": a["rmse"], "reference_rmse": b["rmse"],
            "mae_difference": a["mae"] - b["mae"], "rmse_difference": a["rmse"] - b["rmse"],
            "relative_improvement": np.nan if near_zero else (b["mae"] - a["mae"]) / b["mae"],
            "near_zero_reference": near_zero, "n_samples": a["n_samples"]}


def compare_ablations(
    predictions: pd.DataFrame,
    comparisons: Sequence[tuple[str, str]],
    epsilon: float,
) -> dict[str, pd.DataFrame]:
    """Compare two feature sets on matched grid-hours for each model and seed.

    Error differences are candidate minus reference, so a negative value means
    the candidate did better. Relative improvement uses the reference MAE as
    the denominator and is left undefined when that error is close to zero.
    The results include overall differences, per-cell differences, and the
    number of cells with a defined relative improvement.
    """
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be finite and nonnegative")
    overall, grids, coverage = [], [], []
    for identity, pair in _pairs(predictions, comparisons):
        by_grid = [{**identity, "grid_id": grid, **_difference(frame, epsilon)}
                   for grid, frame in pair.groupby("grid_id", sort=True)]
        grids.extend(by_grid)
        valid_relative = [r["relative_improvement"] for r in by_grid if not r["near_zero_reference"]]
        overall.append({**identity, **_difference(pair, epsilon),
                        "grid_equal_mean_relative_improvement": float(np.mean(valid_relative)) if valid_relative else np.nan})
        coverage.append({**identity, "n_grids": len(by_grid), "n_relative_defined": len(valid_relative),
                         "n_near_zero": len(by_grid)-len(valid_relative),
                         "relative_coverage": len(valid_relative)/len(by_grid)})
    return {"overall": pd.DataFrame(overall), "by_grid": pd.DataFrame(grids), "coverage": pd.DataFrame(coverage)}


def summarize_by_group(
    predictions: pd.DataFrame, group_rules: dict[str, Any]
) -> pd.DataFrame:
    """Report MAE, RMSE, and sample counts by season, peak hours, and cell activity.

    Season and peak hours use local time. Each cell's activity group comes
    from its training-period departure counts.
    """
    _validate_table(predictions)
    frame = predictions.copy()
    local = pd.to_datetime(frame.target_hour_utc, utc=True).dt.tz_convert(group_rules["timezone"])
    season = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
              6: "summer", 7: "summer", 8: "summer", 9: "autumn", 10: "autumn", 11: "autumn"}
    frame["season"] = local.dt.month.map(season)
    peak = local.dt.hour.isin(group_rules["peak_hours"])
    if group_rules.get("peak_weekdays_only", False):
        peak &= local.dt.dayofweek < 5
    frame["peak"] = np.where(peak, "peak", "off_peak")
    frame["activity"] = frame.grid_id.map(group_rules["activity_groups"]).fillna("unknown")
    rows = []
    for kind in ("season", "peak", "activity"):
        for identity, subset in frame.groupby(RUN_KEYS + [kind], sort=True):
            rows.append({**dict(zip(RUN_KEYS, identity[:3])), "group_type": kind,
                         "group_value": identity[3], **compute_metrics(subset.y_true, subset.y_pred)})
    return pd.DataFrame(rows)


def paired_block_bootstrap(
    predictions: pd.DataFrame,
    comparisons: Sequence[tuple[str, str]],
    block_days: int,
    n_boot: int,
    seed: int,
    *,
    timezone: str,
    confidence_level: float,
) -> dict[str, Any]:
    """Estimate uncertainty in error differences by resampling blocks of consecutive local dates.

    Each draw keeps all grid cells on its selected dates. Every comparison uses
    the same draws. The intervals show how the choice of dates affects the
    error difference for the fitted models.
    """
    block_days, n_boot = positive_int(block_days, "block_days"), positive_int(n_boot, "n_boot")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("bootstrap seed must be an integer in [0, 2**32)")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must lie in (0,1)")
    # All comparisons share these dates. Prediction pairs are processed one at a time to limit memory use.
    dates = pd.to_datetime(predictions.target_hour_utc, utc=True).dt.tz_convert(timezone).dt.date
    unique_dates = sorted(dates.unique())
    starts = [i for i in range(len(unique_dates)-block_days+1)
              if (unique_dates[i+block_days-1] - unique_dates[i]).days == block_days-1]
    if not starts:
        raise ValueError("No complete consecutive date blocks are available")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(len(unique_dates)/block_days))
    draws = rng.choice(starts, size=(n_boot, n_blocks), replace=True)
    # Daily error sums let each draw pool all its samples before taking the square root for RMSE.
    replicates, intervals = [], []
    for identity, frame in _pairs(predictions, comparisons):
        local_dates = pd.to_datetime(frame.target_hour_utc, utc=True).dt.tz_convert(timezone).dt.date
        error_a, error_b = frame.candidate-frame.y_true, frame.reference-frame.y_true
        stats = pd.DataFrame({"date": local_dates, "abs_a": error_a.abs(), "abs_b": error_b.abs(),
                              "sq_a": error_a**2, "sq_b": error_b**2, "n": 1}).groupby("date").sum().reindex(unique_dates)
        if stats.isna().any().any():
            raise ValueError("Date samples differ between comparisons")
        values = stats.to_numpy()
        result = []
        for iteration, indices in enumerate(draws):
            selected = (indices[:, None] + np.arange(block_days)[None, :]).ravel()
            a, b, aa, bb, n = values[selected].sum(axis=0)
            row = {**identity, "iteration": iteration, "mae_difference": (a-b)/n,
                   "rmse_difference": np.sqrt(aa/n)-np.sqrt(bb/n), "n_samples": int(n)}
            result.append(row)
        replicates.extend(result)
        actual = _difference(frame, 0)
        alpha = (1-confidence_level)/2
        for metric in ("mae_difference", "rmse_difference"):
            low, high = np.quantile([r[metric] for r in result], [alpha, 1-alpha])
            intervals.append({**identity, "metric": metric, "estimate": actual[metric], "lower": low,
                              "upper": high, "confidence_level": confidence_level})
    return {"intervals": pd.DataFrame(intervals), "replicates": pd.DataFrame(replicates),
            "sampling_info": {"method": "moving_date_blocks_pointwise", "timezone": timezone,
                              "dates": [str(d) for d in unique_dates], "block_days": block_days,
                              "seed": seed, "block_start_indices": draws.tolist(),
                              "sampled_days_per_replicate": n_blocks*block_days}}
