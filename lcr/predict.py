"""Load the trained model and score one patient, with per-feature explanations."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from lcr import config


def risk_band(p: float) -> str:
    return "low" if p < 0.4 else "moderate" if p < 0.7 else "high"


class RiskModel:
    def __init__(self, path: Path | None = None):
        bundle = joblib.load(path or config.MODEL_PATH)
        self.pipeline = bundle["pipeline"]
        self.threshold: float = bundle["threshold"]
        self.features: list[str] = bundle["features"]
        self.trained_at: str = bundle["trained_at"]

    def predict(self, patient: dict) -> dict:
        row = pd.DataFrame([[patient[f] for f in self.features]], columns=self.features)
        p = float(self.pipeline.predict_proba(row)[0, 1])

        # Linear model -> each feature's contribution to the log-odds is coef * (transformed value).
        # Binary flags contribute only when present; age contributes relative to the training mean age.
        pre, clf = self.pipeline.named_steps["pre"], self.pipeline.named_steps["clf"]
        z = np.asarray(pre.transform(row))[0]
        contrib = clf.coef_[0] * z
        factors = sorted(
            (
                {"feature": n, "contribution": round(float(c), 3),
                 "effect": "raises risk" if c > 0 else "lowers risk"}
                for n, c in zip(pre.get_feature_names_out(), contrib)
                if abs(c) > 1e-6
            ),
            key=lambda d: -abs(d["contribution"]),
        )
        return {
            "probability": round(p, 4),
            "predicted_label": int(p >= self.threshold),
            "risk_band": risk_band(p),
            "threshold": round(self.threshold, 4),
            "top_factors": factors[:6],
            "disclaimer": config.DISCLAIMER,
        }
