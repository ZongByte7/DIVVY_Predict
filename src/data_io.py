"""Read monthly trip archives in chunks and track the source of each row."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
import zipfile

import pandas as pd

from .common import positive_int

REQUIRED_COLUMNS = [
    "ride_id", "rideable_type", "started_at", "ended_at", "start_station_name",
    "start_station_id", "end_station_name", "end_station_id", "start_lat",
    "start_lng", "end_lat", "end_lng", "member_casual",
]
SOURCE_COLUMNS = ["source_file", "source_row"]


def find_csv_member(zip_path: Path) -> str:
    """Return the path of the single data CSV inside a monthly ZIP archive.

    Skip directories and macOS metadata. An archive with zero or multiple
    candidate CSVs is ambiguous and raises an error.
    """
    if not isinstance(zip_path, Path):
        raise TypeError("zip_path must be a pathlib.Path object")
    if not zip_path.exists():
        raise FileNotFoundError(zip_path)
    if zip_path.is_dir():
        raise IsADirectoryError(zip_path)
    if not zip_path.is_file():
        raise ValueError(f"Not a regular file: {zip_path}")
    with zipfile.ZipFile(zip_path, "r") as archive:
        candidates = [
            member.filename for member in archive.infolist()
            if not member.is_dir()
            and "__MACOSX" not in member.filename.split("/")
            and not member.filename.rsplit("/", 1)[-1].startswith("._")
            and member.filename.lower().endswith(".csv")
        ]
    if len(candidates) != 1:
        raise ValueError(f"Expected exactly one data CSV; found {len(candidates)}: {zip_path}")
    return candidates[0]


def validate_columns(
    columns: Sequence[str], required_columns: Sequence[str]
) -> list[str]:
    """Check that each required column is present and return extra columns in their original order."""
    actual, required = list(columns), list(required_columns)
    if len(actual) != len(set(actual)):
        raise ValueError("Duplicate column names are not supported")
    missing = [name for name in required if name not in actual]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return [name for name in actual if name not in required]


def iter_monthly_chunks(zip_path: Path, chunksize: int) -> Iterator[pd.DataFrame]:
    """Read at most chunksize rides at a time, keeping raw fields as strings.

    Each row carries its source filename and a row number starting at zero.
    Row numbers continue across chunks so a ride can be traced back to the CSV.
    """
    positive_int(chunksize, "chunksize")
    member = find_csv_member(zip_path)
    offset = 0
    with zipfile.ZipFile(zip_path) as archive, archive.open(member) as stream:
        with pd.read_csv(stream, dtype="string", chunksize=chunksize, on_bad_lines="error") as reader:
            for chunk in reader:
                validate_columns(chunk.columns, REQUIRED_COLUMNS)
                if set(SOURCE_COLUMNS) & set(chunk.columns):
                    raise ValueError("Raw CSV uses reserved provenance column names")
                chunk["source_file"] = zip_path.name
                chunk["source_row"] = range(offset, offset + len(chunk))
                offset += len(chunk)
                yield chunk


