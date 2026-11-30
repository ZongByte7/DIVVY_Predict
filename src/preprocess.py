"""Convert ride times and coordinates, then flag usable departures and completed trips."""

from __future__ import annotations

from typing import Any
import re

import numpy as np
import pandas as pd

from .common import require_columns


def _unknown_periods(df: pd.DataFrame, naive: pd.Series, timezone: str) -> list[dict]:
    """Find the UTC intervals affected by an uncertain local start time.

    A repeated hour marks both possible UTC hours. A skipped clock time marks
    the local day. An unreadable timestamp marks the month named in the file.
    """
    periods: set[tuple[str, str, str]] = set()
    uncertain = df["started_at_utc"].isna()
    for index in df.index[uncertain]:
        stamp = naive.loc[index]
        if pd.isna(stamp):
            match = re.match(r"^(\d{4})(\d{2})-", str(df.loc[index, "source_file"]))
            if not match:
                raise ValueError("Cannot locate unparseable start time without a YYYYMM source filename")
            start = pd.Timestamp(f"{match[1]}-{match[2]}-01")
            end = start + pd.offsets.MonthBegin(1)
            reason = "unparseable_start_source_month"
        else:
            candidates = [stamp.tz_localize(timezone, ambiguous=flag, nonexistent="NaT") for flag in [True, False]]
            if all(pd.notna(value) for value in candidates):
                for value in candidates:
                    hour = value.tz_convert("UTC").floor("h")
                    periods.add((hour.isoformat(), (hour + pd.Timedelta(hours=1)).isoformat(), "ambiguous_start"))
                continue
            start, end = stamp.normalize(), stamp.normalize() + pd.Timedelta(days=1)
            reason = "nonexistent_start_local_day"
        a = start.tz_localize(timezone, ambiguous="raise", nonexistent="raise").tz_convert("UTC")
        b = end.tz_localize(timezone, ambiguous="raise", nonexistent="raise").tz_convert("UTC")
        periods.add((a.isoformat(), b.isoformat(), reason))
    return [{"start": a, "end_exclusive": b, "reason": reason} for a, b, reason in sorted(periods)]


def parse_trip_times(
    df: pd.DataFrame, timezone: str, policy: dict[str, Any]
) -> pd.DataFrame:
    """Convert local ride times to UTC and group departures by their start hour.

    Keep the original time text. Repeated or skipped local times during a
    daylight saving change stay unknown, and uncertain starts are recorded
    so the hourly counts can be flagged later.
    """
    require_columns(df, ["started_at", "ended_at", "source_file", "source_row"])
    expected = {"ambiguous": "unknown", "nonexistent": "unknown", "parse_error": "source_month_unknown"}
    if any(policy.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Supported explicit time policy: {expected}")
    result = df.copy().reset_index(drop=True)
    parsed = {}
    for column in ["started_at", "ended_at"]:
        naive = pd.to_datetime(result[column], format="mixed", errors="coerce")
        if not pd.api.types.is_datetime64_dtype(naive.dtype):
            raise ValueError("Expected naive local timestamps; review timezone-aware/mixed input explicitly")
        parsed[column] = naive
        localized = naive.dt.tz_localize(timezone, ambiguous="NaT", nonexistent="NaT")
        result[column + "_utc"] = localized.dt.tz_convert("UTC")
        result[column + "_valid"] = result[column + "_utc"].notna()
    result["hour_utc"] = result["started_at_utc"].dt.floor("h")
    result["duration_seconds"] = (result["ended_at_utc"] - result["started_at_utc"]).dt.total_seconds()
    result.attrs["coverage_issues"] = _unknown_periods(result, parsed["started_at"], timezone)
    return result


def assign_grid_ids(df: pd.DataFrame, grid_spec: dict[str, Any]) -> pd.DataFrame:
    """Map each ride's start and end coordinates onto the fixed grid.

    Project longitude and latitude into meters before assigning cell IDs.
    Check each endpoint separately so a missing destination can still leave
    a usable departure.
    """
    from pyproj import CRS, Transformer

    crs = CRS.from_user_input(grid_spec["crs"])
    if not crs.is_projected or any(abs(axis.unit_conversion_factor - 1) > 1e-9 for axis in crs.axis_info[:2]):
        raise ValueError("Grid CRS must be projected with metre units")
    size = float(grid_spec["cell_size_m"])
    origin = np.asarray(grid_spec["origin"], dtype=float)
    bounds = np.asarray(grid_spec["study_boundary"], dtype=float)
    if size <= 0 or origin.shape != (2,) or bounds.shape != (4,) or not np.isfinite(np.r_[size, origin, bounds]).all():
        raise ValueError("Invalid cell size, origin or projected [xmin,ymin,xmax,ymax] bounds")
    if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
        raise ValueError("Study bounds must be increasing")
    transform = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    result = df.copy()
    for end in ["start", "end"]:
        lat = pd.to_numeric(result[end + "_lat"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        lng = pd.to_numeric(result[end + "_lng"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)
        coordinate_valid = np.isfinite(lat) & np.isfinite(lng) & (np.abs(lat) <= 90) & (np.abs(lng) <= 180)
        x, y = np.full(len(result), np.nan), np.full(len(result), np.nan)
        x[coordinate_valid], y[coordinate_valid] = transform.transform(lng[coordinate_valid], lat[coordinate_valid])
        inside = coordinate_valid & np.isfinite(x) & np.isfinite(y) & (x >= bounds[0]) & (x < bounds[2]) & (y >= bounds[1]) & (y < bounds[3])
        ids = pd.Series(pd.NA, index=result.index, dtype="string")
        ix = np.floor((x[inside] - origin[0]) / size).astype(np.int64)
        iy = np.floor((y[inside] - origin[1]) / size).astype(np.int64)
        ids.loc[inside] = [f"{a}:{b}" for a, b in zip(ix, iy)]
        result[end + "_grid_id"] = ids
        result[end + "_coordinate_valid"] = coordinate_valid
        result[end + "_in_boundary"] = inside
    return result


def classify_trip_validity(df: pd.DataFrame, rules: dict[str, Any]) -> pd.DataFrame:
    """Flag which rides count as departures and which can also link two cells.

    A departure needs a usable start, an eligible bike type, and a valid ride ID
    that survives the duplicate check. A trip-flow link also needs a usable
    destination and duration. Record the reasons for exclusions on each row.
    """
    if rules["duplicate_policy"] != "first_same_second_exclude_conflicts":
        raise ValueError("Unsupported duplicate policy")
    vehicles = rules["vehicle_types"]
    if not isinstance(vehicles, list) or not vehicles:
        raise ValueError("vehicle_types must be explicitly selected")
    result = df.copy()
    duplicate = result.get("duplicate_kind", pd.Series("", index=result.index)).fillna("").ne("")
    conditions = {
        "missing_ride_id": result["ride_id"].isna() | result["ride_id"].eq(""),
        "vehicle_excluded": ~result["rideable_type"].isin(vehicles),
        "invalid_start_time": ~result["started_at_valid"],
        "invalid_start_coordinate": ~result["start_coordinate_valid"],
        "outside_start_boundary": result["start_coordinate_valid"] & ~result["start_in_boundary"],
        "duplicate_or_conflict": duplicate,
    }
    result["departure_valid"] = ~pd.DataFrame(conditions).any(axis=1)
    reasons = pd.Series("", index=result.index, dtype="string")
    for name, mask in conditions.items():
        reasons.loc[mask] = reasons.loc[mask] + name + ";"
    result["departure_reason"] = reasons
    result["od_valid"] = (result["departure_valid"] & result["ended_at_valid"]
                          & result["end_in_boundary"] & result["duration_seconds"].gt(0))
    if rules.get("max_duration_hours") is not None:
        maximum = float(rules["max_duration_hours"])
        if not np.isfinite(maximum) or maximum <= 0:
            raise ValueError("max_duration_hours must be finite and positive")
        result["od_valid"] &= result["duration_seconds"].le(maximum * 3600)
    result["od_reason"] = result["departure_reason"].copy()
    for name, mask in {"invalid_end_time": ~result["ended_at_valid"],
                       "invalid_end_grid": ~result["end_in_boundary"],
                       "invalid_duration": result["duration_seconds"].le(0) | result["duration_seconds"].isna()}.items():
        result.loc[mask, "od_reason"] = result.loc[mask, "od_reason"] + name + ";"
    if rules.get("max_duration_hours") is not None:
        excessive = result.duration_seconds.gt(float(rules["max_duration_hours"])*3600)
        result.loc[excessive, "od_reason"] = result.loc[excessive, "od_reason"] + "duration_exceeds_limit;"
    return result


def prepare_trip_chunk(
    df: pd.DataFrame, rules: dict[str, Any], duplicate_index: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Return a chunk of flagged rides and a summary of the checks.

    Join duplicate findings by source file and row. Pass uncertain hours to
    the hourly table so readers can distinguish unknown counts from zero trips.
    """
    parsed = parse_trip_times(df, rules["source_timezone"], rules["time_policy"])
    coverage = list(parsed.attrs.get("coverage_issues", []))
    mapped = assign_grid_ids(parsed, rules["grid"])
    if duplicate_index.duplicated(["source_file", "source_row"]).any():
        raise ValueError("Duplicate index contains repeated provenance keys")
    mapped = mapped.merge(duplicate_index, on=["source_file", "source_row"], how="left", validate="one_to_one", sort=False)
    result = classify_trip_validity(mapped, rules)
    conflicts = result["duplicate_kind"].fillna("").isin(["conflict", "prior_conflict"])
    for hour in result.loc[conflicts, "hour_utc"].dropna().unique():
        stamp = pd.Timestamp(hour)
        coverage.append({"start": stamp.isoformat(), "end_exclusive": (stamp + pd.Timedelta(hours=1)).isoformat(), "reason": "conflicting_ride"})
    return result, {
        "rows": len(result), "departure_valid_rows": int(result["departure_valid"].sum()),
        "od_valid_rows": int(result["od_valid"].sum()),
        "departure_reasons": result.loc[~result["departure_valid"], "departure_reason"].value_counts().to_dict(),
        "od_reasons": result.loc[~result["od_valid"], "od_reason"].value_counts().to_dict(),
        "coverage_issues": coverage,
    }
