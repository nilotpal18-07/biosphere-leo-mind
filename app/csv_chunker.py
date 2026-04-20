"""Turn Biosphere 2 CSV files into RAG Chunk objects and load them into SQLite."""

from __future__ import annotations

import os
import re
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd

from app.csv_loader import SKIP_FILE_NAMES

CSV_DIR = Path("data/csv")
SQLITE_PATH = Path("data/biosphere2.db")
MAX_EVENT_ROWS = 2000
MAX_ROWS_PER_TEXT_CHUNK = 40

LARGE_FILE_THRESHOLD_BYTES = int(os.getenv("CSV_LARGE_FILE_BYTES", str(100 * 1024 * 1024)))
LARGE_FILE_READ_NROWS = int(os.getenv("CSV_LARGE_FILE_NROWS", "50000"))
SQLITE_CHUNKSIZE_ROWS = int(os.getenv("CSV_SQLITE_CHUNKSIZE", "50000"))


def _sanitize_sql_table(schema: str, stem: str) -> str:
    raw = f"{schema}__{stem}"
    s = re.sub(r"[^0-9a-zA-Z]+", "_", raw).strip("_").lower()
    return (s or "csv_table")[:80]


def row_to_text(row: pd.Series, schema: str, table: str, columns: list[str]) -> str:
    parts = [f"[{schema}.{table}.csv]"]
    for c in columns:
        if c not in row.index:
            continue
        val = row[c]
        if pd.isna(val):
            continue
        parts.append(f"{c}: {val}")
    return ", ".join(parts)


def _metadata_filename_patterns(filename: str) -> bool:
    fn = filename.lower()
    patterns = (
        "calibration",
        "connectionparameter",
        "datatypecv",
        "datalogger",
        "datauser",
        "datarange",
        "daqmethod",
        "sensor_location",
        "sensorlocations",
    )
    return any(p in fn for p in patterns)


def _classify_csv(df: pd.DataFrame, filename: str) -> str:
    if df.empty:
        return "metadata"
    if _metadata_filename_patterns(filename):
        return "metadata"

    col_lower = {str(c).lower() for c in df.columns}
    has_local_dt = "localdatetime" in col_lower
    has_dt = has_local_dt or any(
        kw in col_lower for kw in ("datetime", "timestamp", "date", "time")
    )
    sensorish = any(
        str(c).lower().startswith(p)
        for c in df.columns
        for p in ("5te-", "mps-", "tb-", "lc-", "hfp", "co2", "vwc")
    )
    num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]

    n = len(df)
    dt_cols: list[str] = []
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            dt_cols.append(str(c))
            continue
        if df[c].dtype == object:
            sample = df[c].dropna().head(20)
            if len(sample) == 0:
                continue
            parsed = pd.to_datetime(sample, errors="coerce")
            if parsed.notna().sum() >= max(3, len(sample) // 2):
                dt_cols.append(str(c))

    if (has_dt or dt_cols) and (sensorish or len(num_cols) > 2) and n >= 5:
        return "time_series"
    if has_local_dt or dt_cols:
        return "event"
    if n <= 500 and len(df.columns) <= 30:
        return "event"
    return "metadata"


def _pick_datetime_column(df: pd.DataFrame) -> str | None:
    col_lower = {str(c).lower(): str(c) for c in df.columns}
    for key in ("localdatetime", "datetime", "timestamp", "date"):
        if key in col_lower:
            return col_lower[key]
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            return str(c)
    if df.empty:
        return None
    for c in df.columns:
        if df[c].dtype != object:
            continue
        sample = df[c].dropna().head(20)
        if len(sample) and pd.to_datetime(sample, errors="coerce").notna().mean() > 0.5:
            return str(c)
    return None


def _agg_time_series(df: pd.DataFrame, label: str, dt_col: str, num_cols: list[str]) -> list[str]:
    dfc = df.copy()
    dfc[dt_col] = pd.to_datetime(dfc[dt_col], errors="coerce")
    dfc = dfc.dropna(subset=[dt_col])
    if dfc.empty:
        return []
    dfc = dfc.set_index(dt_col).sort_index()
    lines: list[str] = []
    for gran, rule in (("daily", "1D"), ("weekly", "7D"), ("monthly", "30D")):
        try:
            g = dfc[num_cols].resample(rule).mean().dropna(how="all")
        except Exception:
            continue
        if g.empty:
            continue
        lines.append(f"{label} {gran} aggregates ({rule}):")
        for idx, ser in g.head(120).iterrows():
            vals = ", ".join(
                f"{c}={float(ser[c]):.4g}"
                for c in num_cols
                if c in ser.index and pd.notna(ser[c])
            )
            lines.append(f"  period_start={idx.isoformat()}: {vals}")
    return lines


def _read_csv_for_ingest(path: Path) -> pd.DataFrame | None:
    try:
        size = path.stat().st_size
    except OSError:
        return None
    try:
        if size > LARGE_FILE_THRESHOLD_BYTES:
            return pd.read_csv(path, nrows=LARGE_FILE_READ_NROWS, low_memory=False)
        return pd.read_csv(path, low_memory=False)
    except Exception:
        return None


def _write_sqlite(path: Path, table: str) -> None:
    """Load file into SQLite; large files use chunked read + append."""
    SQLITE_PATH.parent.mkdir(parents=True, exist_ok=True)
    try:
        size = path.stat().st_size
    except OSError:
        size = 0

    conn = sqlite3.connect(str(SQLITE_PATH))
    try:
        if size <= LARGE_FILE_THRESHOLD_BYTES:
            df = pd.read_csv(path, low_memory=False)
            df.to_sql(table, conn, if_exists="replace", index=False)
            return
        first = True
        for chunk in pd.read_csv(path, chunksize=SQLITE_CHUNKSIZE_ROWS, low_memory=False):
            chunk.to_sql(table, conn, if_exists="replace" if first else "append", index=False)
            first = False
    finally:
        conn.close()


def build_csv_chunks(csv_dir: Path | str | None = None) -> list[Any]:
    """Build Chunk list from all *.csv under csv_dir (recursive); refresh SQLite."""
    from app.rag import Chunk

    base = Path(csv_dir) if csv_dir else CSV_DIR
    if not base.exists():
        return []

    chunks: list[Chunk] = []
    chunk_idx = 0

    for csv_path in sorted(base.rglob("*.csv")):
        if csv_path.name in SKIP_FILE_NAMES:
            continue
        try:
            rel_parts = csv_path.relative_to(base).parts
        except ValueError:
            rel_parts = (csv_path.name,)
        schema = rel_parts[0] if len(rel_parts) >= 2 else "ROOT"
        stem = csv_path.stem
        label = f"{schema}.{stem}"

        df = _read_csv_for_ingest(csv_path)
        if df is None or df.empty:
            continue

        sql_table = _sanitize_sql_table(schema, stem)
        _write_sqlite(csv_path, sql_table)

        kind = _classify_csv(df, csv_path.name)
        columns = [str(c) for c in df.columns]
        title = f"Biosphere 2 Oracle CSV: {label}"
        meta_base: dict[str, str] = {
            "title": title,
            "source_type": "csv",
            "schema": schema,
            "table": sql_table,
        }

        if kind == "time_series":
            dt_col = _pick_datetime_column(df)
            num_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
            if dt_col and num_cols:
                agg_lines = _agg_time_series(df, label, dt_col, num_cols[:12])
                text = "\n".join(agg_lines) if agg_lines else row_to_text(df.iloc[0], schema, stem, columns)
                chunks.append(Chunk(id=f"csv:{chunk_idx}", text=text[:12000], metadata=meta_base))
                chunk_idx += 1
            continue

        if kind == "metadata":
            head = df.head(30).to_string(index=False)
            text = f"[{label}.csv] columns: {', '.join(columns)}\nSample:\n{head}"[:12000]
            chunks.append(Chunk(id=f"csv:{chunk_idx}", text=text, metadata=meta_base))
            chunk_idx += 1
            continue

        n = min(len(df), MAX_EVENT_ROWS)
        batch: list[str] = []
        for i in range(n):
            batch.append(row_to_text(df.iloc[i], schema, stem, columns))
            if len(batch) >= MAX_ROWS_PER_TEXT_CHUNK:
                text = "\n".join(batch)
                chunks.append(Chunk(id=f"csv:{chunk_idx}", text=text[:12000], metadata=meta_base))
                chunk_idx += 1
                batch = []
        if batch:
            text = "\n".join(batch)
            chunks.append(Chunk(id=f"csv:{chunk_idx}", text=text[:12000], metadata=meta_base))
            chunk_idx += 1

    return chunks
