"""Check the experiment settings before opening the monthly trip archives."""
from __future__ import annotations

import json
import math
from datetime import datetime
from zoneinfo import ZoneInfo

from .project import resolve_project_path

# Short codes identify the same runs in the original experiment tables.
MODEL_CONFIGS = {"TCN": "A", "TCN-OD": "C"}


class ConfigError(ValueError):
    pass


def validate_config(config):
    issues = []

    def require(key, check, description):
        value = config
        for part in key.split("."):
            value = value.get(part) if isinstance(value, dict) else None
        try:
            valid = check(value)
        except (TypeError, ValueError, KeyError):
            valid = False
        if not valid:
            issues.append(f"{key}: {description}")
        return value

    positive = lambda v: type(v) is int and v > 0
    number = lambda v: type(v) in (float, int) and math.isfinite(v)
    for key in ("paths.raw", "paths.outputs"):
        require(key, lambda v: isinstance(v, str) and bool(v.strip()), "需要非空路径")
    for key in ("resources.chunksize", "resources.max_panel_rows", "history_hours", "spatial.k",
                "evaluation.bootstrap_block_days", "evaluation.bootstrap_iterations", "evaluation.case_selection_rules.duration_hours"):
        require(key, positive, "需要正整数")
    for key in ("source_timezone", "evaluation.timezone"):
        require(key, lambda v: isinstance(v, str) and bool(ZoneInfo(v)), "需要有效时区")
    for key, expected in {
        "target": "recorded_hourly_departures", "horizon_hours": 1,
        "time_policy.ambiguous": "unknown", "time_policy.nonexistent": "unknown",
        "time_policy.parse_error": "source_month_unknown",
        "duplicate_policy": "first_same_second_exclude_conflicts",
        "source_availability": "by_split_end",
        "spatial.od_direction": "incoming", "spatial.weighting": "uniform", "spatial.exclude_self": True,
        "spatial.missing_policy": {"rule": "all_neighbors_required", "empty_value": 0},
        "feature_configs": list(MODEL_CONFIGS), "evaluation.metrics": ["mae", "rmse"],
        "evaluation.case_selection_rules.strategy": "training_activity_quantiles",
    }.items():
        require(key, lambda v, e=expected: type(v) is type(e) and v == e, f"应为 {expected!r}")
    require("history_missing_policy", lambda v: v in ("mask", "complete"), "应为 mask 或 complete")
    require("vehicle_types", lambda v: isinstance(v, list) and bool(v) and set(v) <= {"classic_bike", "electric_bike", "docked_bike"}, "需要明确的自行车类型列表")
    require("models", lambda v: isinstance(v, dict) and set(v) == {"tcn"}, "Expected shared TCN settings")
    require("required_history_lag_hours", positive, "Expected a positive lag in hours")
    require("grid.crs", lambda v: v == "EPSG:32616", "本实验使用 EPSG:32616 米制坐标")
    require("grid.cell_size_m", lambda v: number(v) and v > 0, "需要正数")
    require("grid.origin", lambda v: isinstance(v, list) and len(v) == 2 and all(number(x) for x in v), "需要两个有限坐标")
    require("grid.study_boundary", lambda v: isinstance(v, list) and len(v) == 4 and all(number(x) for x in v) and v[0] < v[2] and v[1] < v[3], "需要递增的 xmin,ymin,xmax,ymax")
    for key in ("panel_rules.min_total_departures", "panel_rules.min_active_hours"):
        require(key, lambda v: type(v) is int and v >= 0, "需要非负整数")
    require("panel_rules.activity_quantiles", lambda v: isinstance(v, list) and len(v) == 2 and 0 < v[0] < v[1] < 1, "需要两个递增的分位点")
    require("seed", lambda v: type(v) is int and 0 <= v < 2**32, "需要唯一的全实验随机种子")
    require("evaluation.relative_improvement_epsilon", lambda v: number(v) and v > 0, "需要正数")
    require("evaluation.confidence_level", lambda v: number(v) and 0 < v < 1, "应在 0 与 1 之间")
    require("evaluation.group_rules.peak_hours", lambda v: isinstance(v, list) and bool(v) and all(type(h) is int and 0 <= h < 24 for h in v), "需要 0—23 的小时列表")
    require("evaluation.group_rules.peak_weekdays_only", lambda v: type(v) is bool, "需要布尔值")
    require("evaluation.case_selection_rules.quantiles", lambda v: isinstance(v, list) and bool(v) and all(number(q) and 0 <= q <= 1 for q in v), "需要 0—1 的分位点列表")
    try:
        intervals = [tuple(datetime.fromisoformat(config["splits_local"][s][k]) for k in ("start", "end_exclusive")) for s in ("train", "development", "test")]
        assert all(a < b and all(t.tzinfo is None and not (t.minute or t.second or t.microsecond) for t in (a, b)) for a, b in intervals)
        assert intervals[0][1] == intervals[1][0] and intervals[1][1] == intervals[2][0]
    except (TypeError, ValueError, KeyError, AssertionError):
        issues.append("splits_local: 需要连续、不重叠的当地整点时间划分")
    require("models.tcn", lambda v: isinstance(v, dict) and set(v) == {"parameters"}, "只接受固定 parameters")
    p = require("models.tcn.parameters", lambda v: isinstance(v, dict), "需要固定 TCN 参数")
    if isinstance(p, dict):
        try:
            assert all(positive(p[k]) for k in ("epochs", "batch_size", "kernel_size", "num_threads"))
            assert p["hidden_channels"] and all(positive(c) for c in p["hidden_channels"])
            assert 1+2*(p["kernel_size"]-1)*(2**len(p["hidden_channels"])-1) >= config["history_hours"]
            assert all(number(p[k]) and p[k] > 0 for k in ("learning_rate", "gradient_clip"))
            assert number(p["weight_decay"]) and p["weight_decay"] >= 0 and 0 <= p["dropout"] < 1
            assert p["loss"] in ("mae", "mse") and p["output_constraint"] in ("softplus", "relu")
            assert p["device"] == "cpu" and type(p["deterministic"]) is bool
        except (KeyError, TypeError, AssertionError):
            issues.append("TCN 固定参数不完整、范围错误或感受野不足；本配置使用 CPU")
    if issues:
        raise ConfigError("配置有误：\n- " + "\n- ".join(issues))


def load_config(path):
    with resolve_project_path(path).open(encoding="utf-8-sig") as stream:
        config = json.load(stream)
    if not isinstance(config, dict):
        raise ConfigError("配置根节点需要是对象")
    validate_config(config)
    return config
