-- Rebuilt on every ingest. CHECK constraints are the last line of defence:
-- if Pandas cleaning ever lets a bad value through, the INSERT fails loudly.

DROP TABLE IF EXISTS patients;

CREATE TABLE patients (
    patient_id             INTEGER PRIMARY KEY,
    gender                 TEXT    NOT NULL CHECK (gender IN ('M', 'F')),
    age                    INTEGER NOT NULL CHECK (age BETWEEN 1 AND 120),
    age_band               TEXT    NOT NULL,
    smoking                INTEGER NOT NULL CHECK (smoking IN (0, 1)),
    yellow_fingers         INTEGER NOT NULL CHECK (yellow_fingers IN (0, 1)),
    anxiety                INTEGER NOT NULL CHECK (anxiety IN (0, 1)),
    peer_pressure          INTEGER NOT NULL CHECK (peer_pressure IN (0, 1)),
    chronic_disease        INTEGER NOT NULL CHECK (chronic_disease IN (0, 1)),
    fatigue                INTEGER NOT NULL CHECK (fatigue IN (0, 1)),
    allergy                INTEGER NOT NULL CHECK (allergy IN (0, 1)),
    wheezing               INTEGER NOT NULL CHECK (wheezing IN (0, 1)),
    alcohol_consuming      INTEGER NOT NULL CHECK (alcohol_consuming IN (0, 1)),
    coughing               INTEGER NOT NULL CHECK (coughing IN (0, 1)),
    shortness_of_breath    INTEGER NOT NULL CHECK (shortness_of_breath IN (0, 1)),
    swallowing_difficulty  INTEGER NOT NULL CHECK (swallowing_difficulty IN (0, 1)),
    chest_pain             INTEGER NOT NULL CHECK (chest_pain IN (0, 1)),
    lung_cancer            INTEGER NOT NULL CHECK (lung_cancer IN (0, 1))
);

CREATE INDEX idx_patients_target   ON patients (lung_cancer);
CREATE INDEX idx_patients_age_band ON patients (age_band);
CREATE INDEX idx_patients_gender   ON patients (gender);

-- Audit trail: survives re-ingests, one row per metric per run.
CREATE TABLE IF NOT EXISTS ingest_log (
    run_at       TEXT NOT NULL,
    source_file  TEXT NOT NULL,
    source_sha256 TEXT NOT NULL,
    metric       TEXT NOT NULL,
    value        TEXT NOT NULL
);

-- Written by training; read by the API, the app and the chatbot.
DROP TABLE IF EXISTS model_metrics;
CREATE TABLE model_metrics (
    split   TEXT NOT NULL,   -- cv | test | baseline
    metric  TEXT NOT NULL,
    value   REAL NOT NULL
);

DROP TABLE IF EXISTS model_coefficients;
CREATE TABLE model_coefficients (
    feature        TEXT PRIMARY KEY,
    feature_group  TEXT NOT NULL,
    coefficient    REAL NOT NULL,
    odds_ratio     REAL NOT NULL,
    direction      TEXT NOT NULL
);
