"""Prepare the trip data, build training-period neighbor graphs, and compare four TCN feature sets."""
from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .audit import audit_duplicates
from .common import PANEL_KEYS, RUN_KEYS, SAMPLE_KEYS, atomic_json, atomic_pickle, local_interval
from .configuration import validate_config
from .data_io import REQUIRED_COLUMNS, iter_monthly_chunks
from .evaluation import compute_metrics, compare_ablations, paired_block_bootstrap, summarize_by_group, validate_predictions
from .features import (attach_auxiliary, build_history_windows, build_sample_index, fit_feature_transformer,
                       make_calendar_features, select_feature_config, subset_inputs)
from .models.seasonal import predict_seasonal
from .panel import aggregate_hourly_departures, build_hourly_panel, coverage_mask, fit_panel_rules, validate_panel
from .preprocess import prepare_trip_chunk
from .project import resolve_project_path
from .spatial import accumulate_training_od, aggregate_neighbor_history, build_geo_graph, build_od_graph

COMPARISONS = [("B", "A"), ("C", "A"), ("D", "A"), ("D", "B"), ("D", "C")]
SPLITS = ("train", "development", "test")


def source_paths(config):
    rules = config["splits_local"]
    start = pd.Timestamp(rules["train"]["start"])
    end = pd.Timestamp(rules["test"]["end_exclusive"])-pd.Timedelta(nanoseconds=1)
    raw = resolve_project_path(config["paths"]["raw"])
    paths = [raw / f"{month.strftime('%Y%m')}-divvy-tripdata.zip" for month in pd.period_range(start, end, freq="M")]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("缺少月度文件，不能把缺失月份填成零：" + ", ".join(missing))
    return paths


def iter_split_chunks(config, paths, source_counts=None):
    """Assign rides to splits by departure time across all source files.

    A file must fall before the end of a split to contribute rides to that split.
    This prevents later files from filling in earlier data after the fact.
    """
    rules = {s: tuple(pd.Timestamp(config["splits_local"][s][k]) for k in ("start", "end_exclusive")) for s in SPLITS}
    for path in paths:
        month = pd.Timestamp(f"{path.name[:4]}-{path.name[4:6]}-01")
        month_end = month+pd.offsets.MonthBegin(1)
        stats = Counter(source_rows=0, selected_rows=0, off_month_rows=0, late_published_rows=0, outside_period_rows=0, unparseable_rows=0)
        if source_counts is not None:
            print(f"读取与查重：{path.name}", flush=True)
        for frame in iter_monthly_chunks(path, config["resources"]["chunksize"]):
            times = pd.to_datetime(frame.started_at, format="mixed", errors="coerce")
            if not pd.api.types.is_datetime64_dtype(times.dtype):
                raise ValueError("原始时间应为不带时区的当地时间")
            assigned = pd.Series("", index=frame.index)
            in_period, late = pd.Series(False, index=frame.index), pd.Series(False, index=frame.index)
            for split, (start, end) in rules.items():
                actual = times.ge(start) & times.lt(end)
                in_period |= actual
                if month < end:
                    # Assign an unreadable start time once so preprocessing can flag the source month.
                    unknown = times.isna() & assigned.eq("") & (month_end > start)
                    assigned.loc[actual | unknown] = split
                else:
                    late |= actual
            stats.update(source_rows=len(frame), selected_rows=int(assigned.ne("").sum()),
                         off_month_rows=int((times.notna() & (times.lt(month) | times.ge(month_end))).sum()),
                         late_published_rows=int(late.sum()), unparseable_rows=int(times.isna().sum()),
                         outside_period_rows=int((times.notna() & ~in_period).sum()))
            selected = frame.loc[assigned.ne("")].copy()
            selected["split"] = assigned.loc[selected.index]
            if not selected.empty:
                yield selected.reset_index(drop=True)
        if source_counts is not None:
            source_counts.append({"source_file": path.name, **stats})


def _sum_counts(parts):
    if not parts:
        return pd.DataFrame(columns=PANEL_KEYS + ["departures"])
    return pd.concat(parts, ignore_index=True).groupby(PANEL_KEYS, as_index=False).departures.sum()


def prepare_data(config):
    """Read the monthly archives twice, first to find duplicate rides, then to count departures.

    The second pass also counts trips between cells during training. These counts
    define the trip-flow neighbors used throughout the experiment.
    """
    validate_config(config)
    paths, sources = source_paths(config), []
    duplicates = audit_duplicates(iter_split_chunks(config, paths, sources))
    print(f"查重完成：{duplicates['summary']}；开始聚合小时出发量。", flush=True)
    audits = {s: {"rows": 0, "departure_valid_rows": 0, "od_valid_rows": 0, "missing_counts": Counter()} for s in SPLITS}
    months, issues = [], {}

    def clean_chunks():
        current, parts = None, []
        for raw in iter_split_chunks(config, paths):
            source = raw.source_file.iloc[0]
            if source != current:
                if parts:
                    months.append(_sum_counts(parts))
                current, parts = source, []
                print(f"时间与网格处理：{source}", flush=True)
            clean, report = prepare_trip_chunk(raw, config, duplicates["duplicate_index"])
            parts.append(aggregate_hourly_departures([clean]))
            for issue in report["coverage_issues"]:
                issues[tuple(sorted(issue.items()))] = issue
            for split, group in clean.groupby("split", sort=False):
                audit = audits[split]
                audit["rows"] += len(group)
                audit["departure_valid_rows"] += int(group.departure_valid.sum())
                audit["od_valid_rows"] += int(group.od_valid.sum())
                audit["missing_counts"].update(group[REQUIRED_COLUMNS].isna().sum().to_dict())
            yield clean
        if parts:
            months.append(_sum_counts(parts))

    train_interval = local_interval(config["splits_local"]["train"], config["source_timezone"])
    train_od = accumulate_training_od(clean_chunks(), train_interval)
    counts = _sum_counts(months)
    del months
    coverage = {"start": train_interval[0], "end_exclusive": local_interval(config["splits_local"]["test"], config["source_timezone"])[1],
                "issues": list(issues.values())}
    train_counts = counts.loc[counts.hour_utc.ge(train_interval[0]) & counts.hour_utc.lt(train_interval[1]) & coverage_mask(counts, coverage)]
    audits["train"]["coverage_issues"] = coverage["issues"]
    fitted = fit_panel_rules(train_counts, audits["train"], config)
    graphs = {"geo": build_geo_graph(fitted["grid_table"], config["spatial"]["k"]),
              "od": build_od_graph(train_od, fitted["grid_ids"], config["spatial"]["k"])}
    panel = build_hourly_panel(counts, fitted, coverage)
    selected = counts.loc[counts.grid_id.isin(fitted["grid_ids"]) & coverage_mask(counts, coverage)]
    validate_panel(panel, selected)
    histories = {name: aggregate_neighbor_history(panel, graph, config["spatial"]["missing_policy"]) for name, graph in graphs.items()}
    samples = build_sample_index(panel, {"timezone": config["source_timezone"], **config["splits_local"]}, config["history_hours"],
                                 {"history_missing_policy": config["history_missing_policy"], "baseline_lag_hours": config["models"]["seasonal"]["rule"]["lag_hours"]})
    if set(samples.split) != set(SPLITS):
        raise ValueError("训练、开发、测试阶段都必须有共同有效样本")
    windows = build_history_windows(panel, histories, samples, config["history_hours"])
    summary = {"sources": sources, "duplicates": duplicates["summary"], "splits": audits,
               "coverage_issues": coverage["issues"], "grid_count": len(fitted["grid_ids"]), "panel_rows": len(panel),
               "sample_counts": samples.split.value_counts().to_dict(),
               "training_departures_in_selected_grids": int(fitted["grid_table"].total.sum()),
               "training_departures_in_boundary": int(train_counts.departures.sum())}
    print(f"数据准备完成：{summary['grid_count']} 个网格，{len(panel):,} 行面板，样本 {summary['sample_counts']}", flush=True)
    return {"panel": panel, "sample_index": samples, "windows": windows, "graphs": graphs,
            "calendar": make_calendar_features(samples, config["source_timezone"]), "region_info": fitted["grid_table"], "summary": summary}


def _inputs(prepared, feature_config):
    return attach_auxiliary(select_feature_config(prepared["windows"], feature_config), prepared["calendar"], prepared["region_info"])


def _split(data, name):
    return subset_inputs(data, np.flatnonzero(data["sample_index"].split.eq(name)))


def _label(prediction, samples, model, feature, seed):
    result = samples[SAMPLE_KEYS + ["y_true"]].merge(prediction, on=SAMPLE_KEYS, how="outer", validate="one_to_one")
    result["model"], result["config"], result["seed"] = model, feature, seed
    validate_predictions(result, samples)
    return result


def _predict(model, data, params, seed):
    import torch
    from torch.utils.data import DataLoader
    from .models.tcn_model import WindowDataset, predict_tcn
    return predict_tcn(model, DataLoader(WindowDataset(data), batch_size=params["batch_size"], shuffle=False, num_workers=0,
                                         generator=torch.Generator().manual_seed(seed)))


def _save_results(config, prepared, predictions, split, directory, costs):
    """Save aligned predictions and error summaries for one split, plus figures for the test period."""
    directory.mkdir(parents=True, exist_ok=True)
    samples = prepared["sample_index"].loc[prepared["sample_index"].split.eq(split)]
    validate_predictions(predictions, samples)
    metrics = pd.DataFrame([{**dict(zip(RUN_KEYS, key)), **compute_metrics(frame.y_true, frame.y_pred)} for key, frame in predictions.groupby(RUN_KEYS)])
    comparisons = compare_ablations(predictions, COMPARISONS, config["evaluation"]["relative_improvement_epsilon"])
    rules = {**config["evaluation"]["group_rules"], "timezone": config["evaluation"]["timezone"],
             "activity_groups": dict(zip(prepared["region_info"].grid_id, prepared["region_info"].activity_group))}
    intervals = paired_block_bootstrap(predictions, COMPARISONS, config["evaluation"]["bootstrap_block_days"],
                                      config["evaluation"]["bootstrap_iterations"], config["seed"],
                                      timezone=config["evaluation"]["timezone"], confidence_level=config["evaluation"]["confidence_level"])["intervals"]
    predictions.to_csv(directory / "predictions.csv.gz", index=False, compression="gzip", encoding="utf-8-sig")
    tables = {"metrics": metrics, "ablations": comparisons["overall"], "by_grid": comparisons["by_grid"],
              "grouped_metrics": summarize_by_group(predictions, rules), "intervals": intervals, "timing": pd.DataFrame(costs)}
    for name, table in tables.items():
        table.to_csv(directory / f"{name}.csv", index=False, encoding="utf-8-sig")
    if split == "test":
        _save_figures(config, prepared, predictions, tables, directory)
    return metrics.assign(split=split)


def _save_figures(config, prepared, predictions, tables, directory):
    from .plots import plot_ablation_results, plot_grid_improvement, plot_prediction_cases, plot_accuracy_cost
    rule = config["evaluation"]["case_selection_rules"]
    region = prepared["region_info"].sort_values(["total", "grid_id"])
    positions = sorted(set(round(q*(len(region)-1)) for q in rule["quantiles"]))
    start = predictions.target_hour_utc.min()
    end = min(start+pd.Timedelta(hours=rule["duration_hours"]), predictions.target_hour_utc.max()+pd.Timedelta(hours=1))
    cases = pd.DataFrame([{"grid_id": region.iloc[i].grid_id, "start": start, "end_exclusive": end,
                           "model": "tcn", "seed": config["seed"], "reason": "training activity quantile"} for i in positions])
    cases.to_csv(directory / "selected_cases.csv", index=False, encoding="utf-8-sig")
    by_grid = tables["by_grid"]
    selected = by_grid.loc[by_grid.seed.eq(config["seed"]) & by_grid.candidate.eq("D") & by_grid.reference.eq("A")]
    figures = {"ablation": plot_ablation_results(tables["metrics"], tables["intervals"]),
               "grid_improvement": plot_grid_improvement(selected, region), "cases": plot_prediction_cases(predictions, cases),
               "accuracy_cost": plot_accuracy_cost(tables["metrics"], tables["timing"])}
    for name, figure in figures.items():
        figure.savefig(directory / f"{name}.png", dpi=140)
        figure.clear()


def run_experiment(config, output_dir):
    from .models.tcn_model import train_tcn
    from .plots import plot_loss_curves
    seed = config["seed"]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(output_dir / "config_used.json", config)
    prepared = prepare_data(config)
    atomic_json(output_dir / "data_summary.json", prepared["summary"])
    prepared["region_info"].to_csv(output_dir / "grids.csv", index=False, encoding="utf-8-sig")
    for name, graph in prepared["graphs"].items():
        graph["edges"].to_csv(output_dir / f"{name}_neighbors.csv", index=False, encoding="utf-8-sig")

    params = dict(config["models"]["tcn"]["parameters"])
    atomic_json(output_dir / "fixed_tcn.json", params)
    loss_history = []

    samples = {s: prepared["sample_index"].loc[prepared["sample_index"].split.eq(s)] for s in ("development", "test")}
    predictions, costs = {s: [] for s in samples}, {s: [] for s in samples}
    for split, sample in samples.items():
        started = time.perf_counter()
        baseline = predict_seasonal(prepared["panel"], sample, config["models"]["seasonal"]["rule"])
        predictions[split].append(_label(baseline, sample, "seasonal", "baseline", seed))
        costs[split].append({"model": "seasonal", "config": "baseline", "seed": seed, "stage": "predict", "elapsed_seconds": time.perf_counter()-started})
    model_dir = output_dir / "models"
    model_dir.mkdir(exist_ok=True)
    for feature in config["feature_configs"]:
        data = _inputs(prepared, feature)
        train = _split(data, "train")
        transformer = fit_feature_transformer(train)
        train = transformer.transform(train)
        evaluation = {s: transformer.transform(_split(data, s)) for s in samples}
        del data
        print(f"训练 TCN {feature}，seed={seed}，epochs={params['epochs']}", flush=True)
        model, training = train_tcn(train, params, seed, validation_data=evaluation["development"])
        loss_history.extend({"phase": "ablation", "config": feature, "seed": seed,
                             "epoch": row["epoch"], "loss_name": params["loss"], "train_loss": row["loss"],
                             "validation_loss": row["validation_loss"], "validation_mae": row["validation_mae"],
                             "learning_rate": params["learning_rate"], "planned_epochs": params["epochs"]}
                            for row in training["epochs"])
        pd.DataFrame(loss_history).to_csv(output_dir / "loss_history.csv", index=False, encoding="utf-8-sig")
        atomic_pickle(model_dir / f"tcn_{feature}_{seed}.pkl", {"model": model.cpu(), "transformer": transformer, "parameters": params})
        for split, sample in samples.items():
            started = time.perf_counter()
            prediction = _predict(model, evaluation[split], params, seed)
            seconds = time.perf_counter()-started
            predictions[split].append(_label(prediction, sample, "tcn", feature, seed))
            costs[split].extend([{"model": "tcn", "config": feature, "seed": seed, "stage": stage, "elapsed_seconds": duration}
                                 for stage, duration in (("train", training["elapsed_seconds"]), ("predict", seconds))])
        del train, evaluation, transformer, model
    history = pd.DataFrame(loss_history)
    figure = plot_loss_curves(history.loc[history.phase.eq("ablation")])
    figure.savefig(output_dir / "loss_curves.png", dpi=140)
    figure.clear()
    for split in samples:
        print(f"保存 {split} 评价结果。", flush=True)
        table = pd.concat(predictions.pop(split), ignore_index=True)
        _save_results(config, prepared, table, split, output_dir / split, costs[split])
        del table
