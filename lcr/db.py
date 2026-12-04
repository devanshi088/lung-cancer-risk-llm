"""SQLite connection helpers + a tiny DataFrame -> markdown renderer."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd

from lcr import config


def connect_rw(db_path: Path | None = None) -> sqlite3.Connection:
    path = Path(db_path or config.DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(path)


def connect_ro(db_path: Path | None = None) -> sqlite3.Connection:
    """Read-only at the file-open level: the API and chatbot can never write."""
    path = Path(db_path or config.DB_PATH).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Database not found at {path}. Run: python -m lcr.ingest")
    con = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, check_same_thread=False)
    con.execute("PRAGMA query_only = ON")
    return con


def query_df(sql: str, params: tuple = (), db_path: Path | None = None) -> pd.DataFrame:
    with connect_ro(db_path) as con:
        return pd.read_sql_query(sql, con, params=params)


def records(df: pd.DataFrame) -> list[dict]:
    """JSON-safe rows (numpy ints/floats -> Python, NaN -> None)."""
    return json.loads(df.to_json(orient="records"))


def to_markdown(df: pd.DataFrame, max_rows: int = 30) -> str:
    df = df.head(max_rows)
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |")
    return "\n".join(lines)
