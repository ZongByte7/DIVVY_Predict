"""Build two kinds of neighbors for each study grid cell using training data.

One graph links nearby cells. The other links cells by incoming trips.
Both keep every study cell, including those with no neighbors.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import pandas as pd
import numpy as np

from .common import PANEL_KEYS, positive_int, require_columns, utc_timestamp


def _graph(grid_ids, edges, kind, k):
    return {"grid_ids": list(grid_ids), "edges": edges,
            "metadata": {"kind": kind, "k": k, "weighting": "uniform", "exclude_self": True}}


def build_geo_graph(grid_table: pd.DataFrame, k: int) -> dict[str, Any]:
    """Pick up to k other cells with the nearest centers, measured in meters.

    Grid IDs break ties in distance. Each selected neighbor gets equal weight.
    """
    k = positive_int(k, "k")
    require_columns(grid_table, ["grid_id", "center_x", "center_y"])
    table = grid_table.sort_values("grid_id").reset_index(drop=True)
    if table.empty or table.grid_id.duplicated().any():
        raise ValueError("Grid IDs must be nonempty and unique")
    xy = table[["center_x", "center_y"]].to_numpy(dtype=float)
    if not np.isfinite(xy).all():
        raise ValueError("Grid centers must be finite projected coordinates")
    rows = []
    for i, grid in enumerate(table.grid_id):
        distance = np.linalg.norm(xy-xy[i], axis=1)
        distance[i] = np.inf
        selected = np.argsort(distance, kind="stable")[:min(k, len(table)-1)]
        for j in selected:
            rows.append({"target_grid_id": grid, "neighbor_grid_id": table.grid_id.iloc[j],
                         "distance": float(distance[j]), "weight": 1/len(selected)})
    return _graph(table.grid_id, pd.DataFrame(rows, columns=["target_grid_id", "neighbor_grid_id", "distance", "weight"]), "geo", k)


def accumulate_training_od(
    clean_chunks: Iterable[pd.DataFrame],
    train_interval: tuple[pd.Timestamp, pd.Timestamp],
) -> pd.DataFrame:
    """Count trips between origin and destination cells during training.

    Use a trip only if it starts in the training interval and finishes before
    the cutoff, when its destination is known.
    """
    start, end = map(utc_timestamp, train_interval)
    if end <= start:
        raise ValueError("Training interval must be increasing")
    total = pd.Series(dtype="int64")
    for frame in clean_chunks:
        require_columns(frame, ["od_valid", "started_at_utc", "ended_at_utc", "start_grid_id", "end_grid_id"])
        valid = frame.od_valid & frame.started_at_utc.ge(start) & frame.started_at_utc.lt(end) & frame.ended_at_utc.lt(end)
        selected = frame.loc[valid]
        if selected[["start_grid_id", "end_grid_id", "ended_at_utc"]].isna().any().any():
            raise ValueError("Valid OD must have known endpoints and completion time")
        counts = selected.groupby(["start_grid_id", "end_grid_id"], observed=True).size()
        total = counts if total.empty else total.add(counts, fill_value=0)
    if total.empty:
        return pd.DataFrame(columns=["origin_grid_id", "destination_grid_id", "trip_count"])
    total.index.names = ["origin_grid_id", "destination_grid_id"]
    return total.astype("int64").rename("trip_count").reset_index()


def build_od_graph(
    od_counts: pd.DataFrame, grid_ids: Sequence[str], k: int
) -> dict[str, Any]:
    """Pick the origins that sent the most trips into each target cell during training.

    Choose up to k other study cells with at least one incoming trip.
    Trip counts determine the ranking. Selected neighbors receive equal weight.
    """
    k = positive_int(k, "k")
    grids = sorted(grid_ids)
    if not grids or len(set(grids)) != len(grids):
        raise ValueError("Grid IDs must be nonempty and unique")
    require_columns(od_counts, ["origin_grid_id", "destination_grid_id", "trip_count"])
    values = pd.to_numeric(od_counts.trip_count, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values < 0).any() or (values != np.floor(values)).any():
        raise ValueError("OD counts must be finite nonnegative integers")
    counts = od_counts.groupby(["origin_grid_id", "destination_grid_id"], as_index=False).trip_count.sum()
    counts = counts.loc[counts.origin_grid_id.isin(grids) & counts.destination_grid_id.isin(grids)
                        & counts.origin_grid_id.ne(counts.destination_grid_id) & counts.trip_count.gt(0)]
    rows = []
    for target, group in counts.groupby("destination_grid_id", sort=True):
        selected = group.sort_values(["trip_count", "origin_grid_id"], ascending=[False, True]).head(k)
        for row in selected.itertuples():
            rows.append({"target_grid_id": target, "neighbor_grid_id": row.origin_grid_id,
                         "trip_count": int(row.trip_count), "weight": 1/len(selected)})
    return _graph(grids, pd.DataFrame(rows, columns=["target_grid_id", "neighbor_grid_id", "trip_count", "weight"]), "od_incoming", k)


def aggregate_neighbor_history(
    panel: pd.DataFrame, graph: dict[str, Any], missing_policy: dict[str, Any]
) -> pd.DataFrame:
    """Average the neighbors' departures for each cell and hour.

    An average is valid only when every selected neighbor has an observed count.
    A cell with no neighbors gets a separate flag, so it can be distinguished
    from a cell whose neighbors have missing data.
    """
    from .features import _panel_axes
    if missing_policy != {"rule": "all_neighbors_required", "empty_value": 0}:
        raise ValueError("Supported policy is all_neighbors_required with explicit empty_value=0")
    grids, hours, _, values, valid = _panel_axes(panel)
    if set(grids) != set(graph["grid_ids"]):
        raise ValueError("Graph and panel must contain exactly the same grids")
    edges = graph["edges"]
    require_columns(edges, ["target_grid_id", "neighbor_grid_id", "weight"])
    if edges.duplicated(["target_grid_id", "neighbor_grid_id"]).any() or edges.target_grid_id.eq(edges.neighbor_grid_id).any():
        raise ValueError("Graph edges must be unique and exclude self")
    if not set(edges.target_grid_id).union(edges.neighbor_grid_id) <= set(grids):
        raise ValueError("Graph contains unknown grids")
    records = []
    for grid in grids:
        selected = edges.loc[edges.target_grid_id.eq(grid)]
        n = len(selected)
        if n:
            weights = selected.weight.to_numpy(dtype=float)
            if not np.isfinite(weights).all() or (weights <= 0).any() or not np.allclose(weights, 1/n):
                raise ValueError("Expected normalized uniform neighbor weights")
            positions = grids.get_indexer(selected.neighbor_grid_id)
            available = valid[positions].all(axis=0)
            aggregate = np.where(available, np.sum(np.where(valid[positions], values[positions], 0)*weights[:, None], axis=0), np.nan)
        else:
            aggregate, available = np.zeros(len(hours)), np.zeros(len(hours), dtype=bool)
        records.append(pd.DataFrame({"grid_id": grid, "hour_utc": hours, "neighbor_departures": aggregate,
                                     "history_valid": available, "neighbor_count": n, "no_neighbors": n == 0}))
    return pd.concat(records, ignore_index=True)
