"""Train + evaluate a Logistic Regression classifier from the SQLite table.

    python -m lcr.train

Design choices (each one is an interview talking point):
  * Reads from SQLite, not the CSV -> the DB is the single source of truth.
  * Stratified split: the positive class is ~85%, a random split could starve
    the test set of negatives.
  * class_weight='balanced': without it the model can score ~85% accuracy by
    predicting "positive" for everyone. The DummyClassifier baseline proves it.
  * C tuned with stratified 5-fold CV on the training set only, scored on ROC-AUC.
  * Decision threshold picked from out-of-fold training predictions (Youden's J),
    never from the test set -> no test leakage.
  * Only `age` is scaled; binary flags pass through, so coefficients stay readable
    as odds ratios ("having X multiplies the odds by e^coef").
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from lcr import config
from lcr.db import connect_rw, query_df

log = logging.getLogger("lcr.train")


def load_training_data(db_path: Path | None = None) -> tuple[pd.DataFrame, pd.Series]:
    sql = (
        "SELECT CASE gender WHEN 'M' THEN 1 ELSE 0 END AS gender_male, age, "
        + ", ".join(config.BINARY_FEATURES)
        + f", {config.TARGET} FROM patients ORDER BY patient_id"
    )
    df = query_df(sql, db_path=db_path)
    return df[config.MODEL_FEATURES], df[config.TARGET]


def build_pipeline(C: float = 1.0) -> Pipeline:
    pre = ColumnTransformer(
        [("age", StandardScaler(), ["age"])],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=config.SEED)
    return Pipeline([("pre", pre), ("clf", clf)])


def classification_metrics(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall_sensitivity": recall_score(y_true, pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def youden_threshold(y_true, proba) -> float:
    fpr, tpr, thr = roc_curve(y_true, proba)
    t = float(thr[int(np.argmax(tpr - fpr))])
    return t if np.isfinite(t) else 0.5


def train(db_path: Path | None = None, model_dir: Path | None = None) -> dict:
    model_dir = Path(model_dir or config.MODEL_DIR)
    X, y = load_training_data(db_path)
    log.info("Loaded %d rows, prevalence %.1f%%", len(y), 100 * y.mean())

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=config.SEED
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)

    grid = GridSearchCV(
        build_pipeline(), {"clf__C": [0.01, 0.1, 1.0, 10.0]}, scoring="roc_auc", cv=cv
    )
    grid.fit(X_tr, y_tr)
    best_C = grid.best_params_["clf__C"]
    model: Pipeline = grid.best_estimator_
    cv_auc_mean = float(grid.cv_results_["mean_test_score"][grid.best_index_])
    cv_auc_std = float(grid.cv_results_["std_test_score"][grid.best_index_])

    oof = cross_val_predict(build_pipeline(best_C), X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    threshold = youden_threshold(y_tr, oof)

    proba_te = model.predict_proba(X_te)[:, 1]
    test_tuned = classification_metrics(y_te, proba_te, threshold)
    test_default = classification_metrics(y_te, proba_te, 0.5)

    dummy = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    base_pred = dummy.predict(X_te)
    baseline = {
        "accuracy": accuracy_score(y_te, base_pred),
        "specificity": 0.0,
        "roc_auc": 0.5,
    }

    # Coefficients -> odds ratios
    names = model.named_steps["pre"].get_feature_names_out()
    coefs = model.named_steps["clf"].coef_[0]
    age_sd = float(model.named_steps["pre"].named_transformers_["age"].scale_[0])
    coef_rows = sorted(
        (
            {
                "feature": n,
                "feature_group": config.FEATURE_TO_GROUP[n],
                "coefficient": float(c),
                "odds_ratio": float(np.exp(c)),
                "direction": "raises risk" if c > 0 else "lowers risk",
            }
            for n, c in zip(names, coefs)
        ),
        key=lambda r: -abs(r["coefficient"]),
    )

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
        "test_negatives": int((y_te == 0).sum()),
        "best_C": best_C,
        "threshold": threshold,
        "age_sd_years": age_sd,
        "cv": {"roc_auc_mean": cv_auc_mean, "roc_auc_std": cv_auc_std},
        "test_at_tuned_threshold": test_tuned,
        "test_at_0.5": test_default,
        "baseline_majority_class": baseline,
        "coefficients": coef_rows,
    }
    metrics = json.loads(json.dumps(metrics, default=lambda o: o.item() if hasattr(o, "item") else str(o)))

    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipeline": model, "threshold": threshold, "features": config.MODEL_FEATURES,
         "trained_at": metrics["trained_at"], "sklearn_version": sklearn.__version__},
        model_dir / config.MODEL_PATH.name,
    )
    (model_dir / config.METRICS_PATH.name).write_text(json.dumps(metrics, indent=2))
    _write_to_db(metrics, db_path)
    return metrics


def _write_to_db(m: dict, db_path: Path | None) -> None:
    t = m["test_at_tuned_threshold"]
    rows = [("test", k, float(v)) for k, v in t.items()]
    rows += [("test_at_0.5", k, float(v)) for k, v in m["test_at_0.5"].items() if k in {"accuracy", "recall_sensitivity", "specificity"}]
    rows += [("cv", "roc_auc_mean", m["cv"]["roc_auc_mean"]), ("cv", "roc_auc_std", m["cv"]["roc_auc_std"])]
    rows += [("baseline", k, float(v)) for k, v in m["baseline_majority_class"].items()]
    rows += [("model", "threshold", m["threshold"]), ("model", "n_test", m["n_test"])]
    with connect_rw(db_path) as con:
        con.execute("DELETE FROM model_metrics")
        con.execute("DELETE FROM model_coefficients")
        con.executemany("INSERT INTO model_metrics (split, metric, value) VALUES (?, ?, ?)", rows)
        con.executemany(
            "INSERT INTO model_coefficients VALUES (:feature, :feature_group, :coefficient, :odds_ratio, :direction)",
            m["coefficients"],
        )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    m = train()
    t = m["test_at_tuned_threshold"]
    print(f"\nC={m['best_C']}  threshold={m['threshold']:.3f}  (test n={m['n_test']}, negatives={m['test_negatives']})")
    print(f"CV ROC-AUC     {m['cv']['roc_auc_mean']:.3f} +/- {m['cv']['roc_auc_std']:.3f}")
    print(f"Test ROC-AUC   {t['roc_auc']:.3f}   PR-AUC {t['pr_auc']:.3f}")
    print(f"Test accuracy  {t['accuracy']:.3f}   (majority-class baseline {m['baseline_majority_class']['accuracy']:.3f})")
    print(f"Sensitivity    {t['recall_sensitivity']:.3f}   Specificity {t['specificity']:.3f}   F1 {t['f1']:.3f}")
    print(f"Confusion      TN={t['tn']} FP={t['fp']} FN={t['fn']} TP={t['tp']}")
    print("\nTop drivers (odds ratio):")
    for r in m["coefficients"][:6]:
        print(f"  {r['feature']:24s} OR={r['odds_ratio']:.2f}  {r['direction']}")
