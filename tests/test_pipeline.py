import pandas as pd
import pytest

from lcr import config
from lcr.db import query_df
from lcr.ingest import clean


def _raw(**over):
    row = {"GENDER": " m ", "AGE": 60, "SMOKING": 2, "YELLOW_FINGERS": 1, "ANXIETY": 1, "PEER_PRESSURE": 1,
           "CHRONIC DISEASE": 2, "FATIGUE ": 2, "ALLERGY ": 1, "WHEEZING": 1, "ALCOHOL CONSUMING": 1,
           "COUGHING": 2, "SHORTNESS OF BREATH": 1, "SWALLOWING DIFFICULTY": 1, "CHEST PAIN": 1,
           "LUNG_CANCER": "yes"}
    row.update(over)
    return row


def test_clean_maps_survey_coding_and_normalises_headers():
    df, report = clean(pd.DataFrame([_raw()]))
    r = df.iloc[0]
    assert r["gender"] == "M" and r["smoking"] == 1 and r["anxiety"] == 0
    assert r["fatigue"] == 1 and r["lung_cancer"] == 1 and r["age_band"] == "60-69"
    assert report["rows_clean"] == 1


def test_clean_drops_duplicates_and_invalid_rows():
    rows = [_raw(), _raw(), _raw(AGE=-5), _raw(SMOKING=3), _raw(GENDER="X")]
    df, report = clean(pd.DataFrame(rows))
    assert report["rows_duplicate_dropped"] == 1
    assert report["rows_invalid_dropped"] == 3
    assert len(df) == 1


def test_clean_rejects_missing_columns():
    with pytest.raises(ValueError, match="missing columns"):
        clean(pd.DataFrame([{"GENDER": "M", "AGE": 50}]))


def test_db_loaded_with_clean_values(built):
    df = query_df("SELECT * FROM patients")
    assert len(df) == built["report"]["rows_clean"]
    for f in config.BINARY_FEATURES + [config.TARGET]:
        assert set(df[f].unique()) <= {0, 1}
    assert not df.duplicated(subset=[c for c in df.columns if c != "patient_id"]).any()


def test_model_beats_chance_and_writes_artifacts(built):
    m = built["metrics"]
    assert m["cv"]["roc_auc_mean"] > 0.6
    assert config.MODEL_PATH.exists() and config.METRICS_PATH.exists()
    assert len(query_df("SELECT * FROM model_coefficients")) == len(config.MODEL_FEATURES)
