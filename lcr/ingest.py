"""Extract -> validate -> clean (Pandas) -> load (SQLite).

    python -m lcr.ingest                 # uses data/raw/survey lung cancer.csv, else the synthetic sample
    python -m lcr.ingest --csv path.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from lcr import config
from lcr.db import connect_rw

log = logging.getLogger("lcr.ingest")

EXPECTED_COLUMNS = ["gender", "age", *config.BINARY_FEATURES, config.TARGET]


def resolve_source(csv: str | Path | None = None) -> Path:
    if csv:
        return Path(csv)
    if config.REAL_CSV.exists():
        return config.REAL_CSV
    if config.SAMPLE_CSV.exists():
        log.warning("Real dataset not found at '%s' -> using SYNTHETIC sample data.", config.REAL_CSV)
        return config.SAMPLE_CSV
    raise FileNotFoundError(
        f"No data. Put the Kaggle file at '{config.REAL_CSV}' or run: python scripts/make_sample_data.py"
    )


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """'FATIGUE ' -> 'fatigue', 'CHRONIC DISEASE' -> 'chronic_disease'."""
    out = df.copy()
    out.columns = [str(c).strip().lower().replace(" ", "_") for c in out.columns]
    return out


def age_band(age: int) -> str:
    for lo, hi, label in config.AGE_BANDS:
        if lo <= age <= hi:
            return label
    raise ValueError(age)


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = normalise_columns(raw)

    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Source is missing columns: {missing}")
    df = df[EXPECTED_COLUMNS].copy()
    report: dict = {"rows_raw": len(df), "null_cells_raw": int(df.isna().sum().sum())}

    # Text fields: trim + upper-case, then map to the canonical values.
    df["gender"] = df["gender"].astype(str).str.strip().str.upper()
    df[config.TARGET] = df[config.TARGET].astype(str).str.strip().str.upper().map({"YES": 1, "NO": 0})

    # Survey coding 1 = NO, 2 = YES  ->  0/1. Anything else becomes NaN and is dropped below.
    for col in config.BINARY_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce").map({1: 0, 2: 1})
    df["age"] = pd.to_numeric(df["age"], errors="coerce")

    invalid = df.isna().any(axis=1) | ~df["gender"].isin(["M", "F"]) | ~df["age"].between(1, 120)
    report["rows_invalid_dropped"] = int(invalid.sum())
    df = df[~invalid]

    # Exact duplicates: the survey has no respondent ID, so identical rows are most
    # likely double entries. Keeping them would also leak rows across train/test.
    dup = df.duplicated(keep="first")
    report["rows_duplicate_dropped"] = int(dup.sum())
    df = df[~dup].reset_index(drop=True)

    df = df.astype({c: "int64" for c in ["age", *config.BINARY_FEATURES, config.TARGET]})
    df.insert(df.columns.get_loc("age") + 1, "age_band", df["age"].map(age_band))
    df.insert(0, "patient_id", np.arange(1, len(df) + 1))

    report["rows_clean"] = len(df)
    report["positives"] = int(df[config.TARGET].sum())
    report["negatives"] = int(len(df) - df[config.TARGET].sum())
    report["prevalence"] = round(float(df[config.TARGET].mean()), 4)
    return df, report


def _py(v):
    return v.item() if isinstance(v, np.generic) else v


def load(df: pd.DataFrame, report: dict, source: Path, db_path: Path | None = None) -> None:
    cols = list(df.columns)
    rows = [tuple(_py(v) for v in r) for r in df.itertuples(index=False, name=None)]
    run_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    digest = sha256(source)

    with connect_rw(db_path) as con:
        con.executescript(config.SCHEMA_SQL.read_text())
        con.executemany(
            f"INSERT INTO patients ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", rows
        )
        con.executemany(
            "INSERT INTO ingest_log (run_at, source_file, source_sha256, metric, value) VALUES (?, ?, ?, ?, ?)",
            [(run_at, source.name, digest, k, str(v)) for k, v in report.items()],
        )
        n = con.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
    if n != len(df):
        raise RuntimeError(f"Row count mismatch after load: {n} != {len(df)}")


def run(csv: str | Path | None = None, db_path: Path | None = None) -> dict:
    source = resolve_source(csv)
    raw = pd.read_csv(source)
    df, report = clean(raw)
    load(df, report, source, db_path)
    report["source"] = source.name
    report["synthetic"] = source.resolve() == config.SAMPLE_CSV.resolve()

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "data_quality.json").write_text(json.dumps(report, indent=2))
    log.info("Loaded %s clean rows into %s", report["rows_clean"], db_path or config.DB_PATH)
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default=None)
    print(json.dumps(run(p.parse_args().csv), indent=2))
