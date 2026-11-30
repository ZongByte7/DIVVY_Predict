"""Find duplicate ride IDs across files using a temporary on-disk index."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path
from typing import Any

import pandas as pd

from .common import require_columns
from .data_io import REQUIRED_COLUMNS, SOURCE_COLUMNS


def audit_duplicates(
    chunks: Iterable[pd.DataFrame], reference_chunks: Iterable[pd.DataFrame] | None = None
) -> dict[str, Any]:
    """Keep the first matching ride and flag conflicting records with the same ID.

    Compare timestamps to the nearest lower second. The earliest split containing
    a ride determines how its records are treated, so later copies cannot change
    which training rides are counted.
    """
    missing_ids = 0
    with tempfile.TemporaryDirectory(prefix="divvy-duplicates-") as directory:
        # Close the database before Windows tries to remove the temporary directory.
        with closing(sqlite3.connect(str(Path(directory) / "index.sqlite"))) as connection:
            connection.execute("CREATE TABLE records (seq INTEGER PRIMARY KEY, ride TEXT, sig BLOB, source TEXT, row_number INTEGER, period INTEGER)")
            for stream, reference in [(reference_chunks, 1), (chunks, 0)]:
                if stream is None:
                    continue
                for frame in stream:
                    require_columns(frame, REQUIRED_COLUMNS + SOURCE_COLUMNS)
                    canonical = frame[REQUIRED_COLUMNS].copy()
                    for column in ("started_at", "ended_at"):
                        times = pd.to_datetime(canonical[column], format="mixed", errors="coerce")
                        canonical.loc[times.notna(), column] = times[times.notna()].dt.floor("s").dt.strftime("%Y-%m-%d %H:%M:%S")
                    canonical[SOURCE_COLUMNS] = frame[SOURCE_COLUMNS]
                    canonical["period"] = (-1 if reference else
                        frame["split"].map({"train": 0, "development": 1, "test": 2}) if "split" in frame else 0)
                    if canonical.period.isna().any():
                        raise ValueError("Unknown split in duplicate audit")
                    rows = []
                    for record in canonical.itertuples(index=False, name=None):
                        values = [None if pd.isna(v) else str(v) for v in record[:len(REQUIRED_COLUMNS)]]
                        if not values[0]:
                            missing_ids += int(not reference)
                            continue
                        digest = hashlib.sha256(json.dumps(values, ensure_ascii=False).encode("utf-8")).digest()
                        rows.append((values[0], digest, str(record[-3]), int(record[-2]), int(record[-1])))
                    connection.executemany("INSERT INTO records (ride,sig,source,row_number,period) VALUES (?,?,?,?,?)", rows)
                    connection.commit()
            print("查重：建立 ID 索引并合并重复记录。", flush=True)
            # Index ride and period together so the duplicate query can group IDs without rereading full rows.
            connection.execute("CREATE INDEX records_ride ON records(ride, period)")
            query = """
                WITH repeated AS (
                  SELECT ride, MIN(period) AS first_period FROM records
                  GROUP BY ride HAVING COUNT(*) > 1
                ), stats AS (
                  SELECT r.ride, p.first_period, COUNT(DISTINCT r.sig) AS variants,
                         MIN(r.seq) AS first_seq
                  FROM records r JOIN repeated p ON r.ride=p.ride
                  WHERE r.period=p.first_period GROUP BY r.ride
                )
                SELECT r.source AS source_file, r.row_number AS source_row,
                  CASE WHEN r.period>s.first_period AND (s.variants>1 OR r.sig<>f.sig) THEN 'prior_conflict'
                       WHEN r.period>s.first_period THEN 'prior_duplicate'
                       WHEN s.variants>1 THEN 'conflict' ELSE 'duplicate' END AS duplicate_kind
                FROM records r JOIN stats s ON r.ride=s.ride JOIN records f ON f.seq=s.first_seq
                WHERE r.period>=0 AND (r.period>s.first_period OR s.variants>1 OR r.seq<>s.first_seq)
                ORDER BY r.seq
            """
            duplicate_index = pd.read_sql_query(query, connection)
    if duplicate_index.duplicated(SOURCE_COLUMNS).any():
        raise ValueError("Source provenance keys are not unique")
    return {"summary": {**duplicate_index["duplicate_kind"].value_counts().to_dict(),
                         "missing_ride_id": missing_ids}, "duplicate_index": duplicate_index}
