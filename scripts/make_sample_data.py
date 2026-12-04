"""Generate a SYNTHETIC stand-in for the Kaggle 'survey lung cancer.csv'.

Same headers (including the trailing spaces in 'FATIGUE ' and 'ALLERGY '),
same 1=NO / 2=YES coding, YES/NO target, M/F gender, ~87% positive class
and ~10% exact duplicate rows -- so the cleaning code is exercised exactly
as it would be on the real file.

Use the real dataset for anything you show an interviewer:
https://www.kaggle.com/datasets/mysarahmadbhat/lung-cancer
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lcr import config  # noqa: E402

RAW_HEADERS = [
    "GENDER", "AGE", "SMOKING", "YELLOW_FINGERS", "ANXIETY", "PEER_PRESSURE",
    "CHRONIC DISEASE", "FATIGUE ", "ALLERGY ", "WHEEZING", "ALCOHOL CONSUMING",
    "COUGHING", "SHORTNESS OF BREATH", "SWALLOWING DIFFICULTY", "CHEST PAIN", "LUNG_CANCER",
]


def main(n_unique: int = 276, n_dupes: int = 33, seed: int = config.SEED) -> Path:
    rng = np.random.default_rng(seed)
    n = n_unique
    gender = rng.choice(["M", "F"], n, p=[0.52, 0.48])
    age = np.clip(rng.normal(62, 8, n).round(), 21, 87).astype(int)

    smoking = rng.random(n) < 0.56
    peer = rng.random(n) < np.where(smoking, 0.55, 0.45)
    alcohol = rng.random(n) < np.where(gender == "M", 0.70, 0.40)
    yellow = rng.random(n) < np.where(smoking, 0.65, 0.48)
    anxiety = rng.random(n) < np.where(yellow, 0.60, 0.40)
    chronic = rng.random(n) < 0.50
    allergy = rng.random(n) < 0.55
    fatigue = rng.random(n) < 0.67
    wheezing = rng.random(n) < np.where(allergy, 0.65, 0.45)
    coughing = rng.random(n) < np.where(wheezing, 0.70, 0.45)
    sob = rng.random(n) < np.where(fatigue, 0.70, 0.55)
    swallow = rng.random(n) < np.where(anxiety, 0.65, 0.30)
    chest = rng.random(n) < 0.56

    logit = (
        -3.2 + 0.02 * (age - 62) + 0.4 * smoking + 0.9 * yellow + 0.6 * anxiety
        + 0.9 * peer + 0.8 * chronic + 1.0 * fatigue + 1.3 * allergy + 0.5 * wheezing
        + 1.2 * alcohol + 0.9 * coughing + 0.2 * sob + 1.1 * swallow + 0.6 * chest
    )
    y = rng.random(n) < 1 / (1 + np.exp(-logit))

    def code(b):  # survey coding: 1 = NO, 2 = YES
        return np.where(b, 2, 1)

    df = pd.DataFrame({
        "GENDER": gender, "AGE": age, "SMOKING": code(smoking), "YELLOW_FINGERS": code(yellow),
        "ANXIETY": code(anxiety), "PEER_PRESSURE": code(peer), "CHRONIC DISEASE": code(chronic),
        "FATIGUE ": code(fatigue), "ALLERGY ": code(allergy), "WHEEZING": code(wheezing),
        "ALCOHOL CONSUMING": code(alcohol), "COUGHING": code(coughing),
        "SHORTNESS OF BREATH": code(sob), "SWALLOWING DIFFICULTY": code(swallow),
        "CHEST PAIN": code(chest), "LUNG_CANCER": np.where(y, "YES", "NO"),
    })[RAW_HEADERS]

    dupes = df.sample(n_dupes, random_state=seed)
    df = pd.concat([df, dupes]).sample(frac=1, random_state=seed).reset_index(drop=True)

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.SAMPLE_CSV, index=False)
    print(f"wrote {len(df)} synthetic rows -> {config.SAMPLE_CSV}  (positives: {(df.LUNG_CANCER == 'YES').mean():.1%})")
    return config.SAMPLE_CSV


if __name__ == "__main__":
    main()
