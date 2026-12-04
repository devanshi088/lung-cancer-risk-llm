"""Central configuration. Every path / setting can be overridden with an env var."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ---------- data ----------
RAW_DIR = ROOT / "data" / "raw"
REAL_CSV = RAW_DIR / "survey lung cancer.csv"       # Kaggle file name (drop it here)
SAMPLE_CSV = RAW_DIR / "sample_lung_cancer.csv"     # synthetic fallback, same schema
SCHEMA_SQL = ROOT / "sql" / "schema.sql"

DB_PATH = Path(os.getenv("LCR_DB_PATH", ROOT / "data" / "lung_cancer.db"))
MODEL_DIR = Path(os.getenv("LCR_MODEL_DIR", ROOT / "models"))
MODEL_PATH = MODEL_DIR / "logreg.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
REPORTS_DIR = Path(os.getenv("LCR_REPORTS_DIR", ROOT / "reports"))

SEED = 42

# ---------- schema ----------
# Source survey codes these as 1 = NO, 2 = YES. Cleaned to 0/1.
BINARY_FEATURES = [
    "smoking",
    "yellow_fingers",
    "anxiety",
    "peer_pressure",
    "chronic_disease",
    "fatigue",
    "allergy",
    "wheezing",
    "alcohol_consuming",
    "coughing",
    "shortness_of_breath",
    "swallowing_difficulty",
    "chest_pain",
]
TARGET = "lung_cancer"
MODEL_FEATURES = ["gender_male", "age", *BINARY_FEATURES]

# How the analysis + chatbot talk about factors.
FEATURE_GROUPS = {
    "demographic": ["gender_male", "age"],
    "lifestyle": ["smoking", "alcohol_consuming", "peer_pressure"],
    "clinical_history": ["chronic_disease", "allergy", "anxiety"],
    "symptom": [
        "yellow_fingers",
        "fatigue",
        "wheezing",
        "coughing",
        "shortness_of_breath",
        "swallowing_difficulty",
        "chest_pain",
    ],
}
FEATURE_TO_GROUP = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}

AGE_BANDS = [(0, 39, "<40"), (40, 49, "40-49"), (50, 59, "50-59"), (60, 69, "60-69"), (70, 200, "70+")]

# ---------- LLM ----------
# LLM_PROVIDER: none | anthropic | openai | ollama
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "none").lower()
LLM_MODEL = os.getenv("LLM_MODEL", "")
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "60"))
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

DISCLAIMER = (
    "Educational project on a small public survey dataset. "
    "Not a diagnostic tool and not medical advice."
)
