"""Catalog of vetted SQL insight queries.

Each entry has a description written for *retrieval*: the chatbot embeds these
descriptions and picks the queries whose description best matches the user's
question, runs them, and grounds its answer in the result rows.

    python -m lcr.insights            # list catalog
    python -m lcr.insights --report   # run all -> reports/eda_report.md
"""
from __future__ import annotations

import argparse
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from lcr import config
from lcr.db import query_df, to_markdown


@dataclass(frozen=True)
class Insight:
    name: str
    title: str
    description: str
    sql: str


class InsightUnavailable(RuntimeError):
    """Query references a table that does not exist yet (e.g. model not trained)."""


def _factor_lift_sql(features: list[str]) -> str:
    # Identifiers come from the config whitelist, never from user input.
    parts = [
        f"""SELECT '{f}' AS factor, '{config.FEATURE_TO_GROUP[f]}' AS factor_group,
       SUM({f}) AS n_with,
       ROUND(100.0 * SUM(CASE WHEN {f} = 1 THEN lung_cancer END) / NULLIF(SUM({f}), 0), 1) AS pct_positive_with,
       ROUND(100.0 * SUM(CASE WHEN {f} = 0 THEN lung_cancer END) / NULLIF(SUM(1 - {f}), 0), 1) AS pct_positive_without
FROM patients"""
        for f in features
    ]
    return (
        "SELECT factor, factor_group, n_with, pct_positive_with, pct_positive_without,\n"
        "       ROUND(pct_positive_with - pct_positive_without, 1) AS diff_pct_points,\n"
        "       ROUND(pct_positive_with / NULLIF(pct_positive_without, 0), 2) AS relative_risk\n"
        "FROM (\n" + "\nUNION ALL\n".join(parts) + "\n)\nORDER BY diff_pct_points DESC"
    )


_SYMPTOM_SUM = " + ".join(config.FEATURE_GROUPS["symptom"])

CATALOG: list[Insight] = [
    Insight(
        "dataset_overview",
        "Dataset overview",
        "Overall summary: how many patients records rows in total, how many positive and negative "
        "lung cancer cases, overall prevalence rate percentage, class balance imbalance, average age range.",
        """SELECT COUNT(*) AS patients,
       SUM(lung_cancer) AS positive,
       COUNT(*) - SUM(lung_cancer) AS negative,
       ROUND(100.0 * AVG(lung_cancer), 1) AS pct_positive,
       ROUND(AVG(age), 1) AS avg_age, MIN(age) AS min_age, MAX(age) AS max_age
FROM patients""",
    ),
    Insight(
        "by_gender",
        "Prevalence by gender",
        "Lung cancer rate split by gender sex: male vs female, men vs women comparison.",
        """SELECT CASE gender WHEN 'M' THEN 'male' ELSE 'female' END AS gender,
       COUNT(*) AS n, SUM(lung_cancer) AS positive,
       ROUND(100.0 * AVG(lung_cancer), 1) AS pct_positive
FROM patients GROUP BY gender ORDER BY pct_positive DESC""",
    ),
    Insight(
        "by_age_band",
        "Prevalence by age band",
        "Lung cancer rate by age group band bracket: young vs older patients, does risk increase with age, "
        "elderly, under 40, 50s, 60s, over 70.",
        """SELECT age_band, COUNT(*) AS n, SUM(lung_cancer) AS positive,
       ROUND(100.0 * AVG(lung_cancer), 1) AS pct_positive
FROM patients GROUP BY age_band ORDER BY MIN(age)""",
    ),
    Insight(
        "age_by_outcome",
        "Age profile by outcome",
        "Average mean age of positive vs negative patients, are lung cancer patients older, age difference "
        "between diagnosed and not diagnosed.",
        """SELECT CASE lung_cancer WHEN 1 THEN 'positive' ELSE 'negative' END AS outcome,
       COUNT(*) AS n, ROUND(AVG(age), 1) AS avg_age, MIN(age) AS min_age, MAX(age) AS max_age
FROM patients GROUP BY lung_cancer ORDER BY lung_cancer DESC""",
    ),
    Insight(
        "lifestyle_factors",
        "Lifestyle factors vs lung cancer",
        "Lifestyle habits behaviour: do smokers have higher lung cancer rates than non-smokers, does smoking increase risk, "
        "alcohol drinking drinkers, peer pressure. Rate with vs without each lifestyle factor, relative risk, "
        "which habit matters most.",
        _factor_lift_sql(config.FEATURE_GROUPS["lifestyle"]),
    ),
    Insight(
        "symptom_factors",
        "Symptoms and clinical history vs lung cancer",
        "Symptoms and medical history: coughing cough, wheezing, chest pain, shortness of breath breathing, "
        "swallowing difficulty, fatigue tiredness, yellow fingers, allergy, anxiety, chronic disease. "
        "Which symptom is most associated strongly linked with lung cancer, relative risk with vs without.",
        _factor_lift_sql(config.FEATURE_GROUPS["symptom"] + config.FEATURE_GROUPS["clinical_history"]),
    ),
    Insight(
        "all_factors_ranked",
        "All factors ranked by association",
        "Rank every risk factor attribute variable together, strongest associations overall, top factors, "
        "most important patterns, compare all features side by side.",
        _factor_lift_sql(config.BINARY_FEATURES),
    ),
    Insight(
        "smoking_alcohol_combo",
        "Smoking x alcohol combination",
        "Combined effect interaction of smoking and alcohol drinking together: smokers who drink vs neither, "
        "both habits combination.",
        """SELECT CASE smoking WHEN 1 THEN 'smoker' ELSE 'non-smoker' END AS smoking,
       CASE alcohol_consuming WHEN 1 THEN 'drinks' ELSE 'no alcohol' END AS alcohol,
       COUNT(*) AS n, ROUND(100.0 * AVG(lung_cancer), 1) AS pct_positive
FROM patients GROUP BY smoking, alcohol_consuming ORDER BY pct_positive DESC""",
    ),
    Insight(
        "gender_smoking",
        "Gender x smoking",
        "Gender split of smoking: male smokers vs female smokers, women who smoke, men who smoke.",
        """SELECT CASE gender WHEN 'M' THEN 'male' ELSE 'female' END AS gender,
       CASE smoking WHEN 1 THEN 'smoker' ELSE 'non-smoker' END AS smoking,
       COUNT(*) AS n, ROUND(100.0 * AVG(lung_cancer), 1) AS pct_positive
FROM patients GROUP BY gender, smoking ORDER BY gender, smoking DESC""",
    ),
    Insight(
        "symptom_burden",
        "Symptom count vs lung cancer",
        "Number count of symptoms per patient, symptom burden load: more symptoms vs fewer symptoms, "
        "multiple symptoms together, how many symptoms.",
        f"""WITH s AS (SELECT lung_cancer, ({_SYMPTOM_SUM}) AS symptom_count FROM patients)
SELECT symptom_count, COUNT(*) AS n, ROUND(100.0 * AVG(lung_cancer), 1) AS pct_positive
FROM s GROUP BY symptom_count ORDER BY symptom_count""",
    ),
    Insight(
        "model_performance",
        "Model performance",
        "How accurate good is the machine learning logistic regression model: accuracy, precision, recall, "
        "sensitivity, specificity, F1, ROC AUC, cross-validation, baseline comparison, evaluation metrics.",
        """SELECT split, metric, ROUND(value, 3) AS value FROM model_metrics
ORDER BY CASE split WHEN 'test' THEN 1 WHEN 'cv' THEN 2 ELSE 3 END, metric""",
    ),
    Insight(
        "model_drivers",
        "Model drivers (odds ratios)",
        "Which features predictors does the model weigh most, feature importance, coefficients, odds ratios, "
        "what drives the prediction, explainability.",
        """SELECT feature, feature_group, ROUND(coefficient, 3) AS coefficient,
       ROUND(odds_ratio, 2) AS odds_ratio, direction
FROM model_coefficients ORDER BY ABS(coefficient) DESC""",
    ),
]

BY_NAME = {i.name: i for i in CATALOG}


def run_insight(name: str, db_path: Path | None = None) -> pd.DataFrame:
    if name not in BY_NAME:
        raise KeyError(name)
    try:
        return query_df(BY_NAME[name].sql, db_path=db_path)
    except (sqlite3.OperationalError, pd.errors.DatabaseError) as e:
        if "no such table" in str(e):
            raise InsightUnavailable(f"'{name}' needs a trained model: run python -m lcr.train") from e
        raise


def write_report(db_path: Path | None = None) -> Path:
    out = [f"# Lung cancer survey - SQL insights report\n\n> {config.DISCLAIMER}\n"]
    for ins in CATALOG:
        try:
            df = run_insight(ins.name, db_path)
        except InsightUnavailable as e:
            out.append(f"## {ins.title}\n\n_{e}_\n")
            continue
        out.append(f"## {ins.title}\n\n```sql\n{ins.sql}\n```\n\n{to_markdown(df)}\n")
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    path = config.REPORTS_DIR / "eda_report.md"
    path.write_text("\n".join(out))
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--report", action="store_true")
    if p.parse_args().report:
        print(f"wrote {write_report()}")
    else:
        for i in CATALOG:
            print(f"{i.name:24s} {i.title}")
