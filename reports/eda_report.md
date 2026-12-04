# Lung cancer survey - SQL insights report

> Educational project on a small public survey dataset. Not a diagnostic tool and not medical advice.

## Dataset overview

```sql
SELECT COUNT(*) AS patients,
       SUM(lung_cancer) AS positive,
       COUNT(*) - SUM(lung_cancer) AS negative,
       ROUND(100.0 * AVG(lung_cancer), 1) AS pct_positive,
       ROUND(AVG(age), 1) AS avg_age, MIN(age) AS min_age, MAX(age) AS max_age
FROM patients
```

| patients | positive | negative | pct_positive | avg_age | min_age | max_age |
|---|---|---|---|---|---|---|
| 276 | 238 | 38 | 86.2 | 62.9 | 21 | 87 |

## Prevalence by gender

```sql
SELECT CASE gender WHEN 'M' THEN 'male' ELSE 'female' END AS gender,
       COUNT(*) AS n, SUM(lung_cancer) AS positive,
       ROUND(100.0 * AVG(lung_cancer), 1) AS pct_positive
FROM patients GROUP BY gender ORDER BY pct_positive DESC
```

| gender | n | positive | pct_positive |
|---|---|---|---|
| male | 142 | 125 | 88.0 |
| female | 134 | 113 | 84.3 |

## Prevalence by age band

```sql
SELECT age_band, COUNT(*) AS n, SUM(lung_cancer) AS positive,
       ROUND(100.0 * AVG(lung_cancer), 1) AS pct_positive
FROM patients GROUP BY age_band ORDER BY MIN(age)
```

| age_band | n | positive | pct_positive |
|---|---|---|---|
| <40 | 3 | 2 | 66.7 |
| 40-49 | 11 | 9 | 81.8 |
| 50-59 | 78 | 65 | 83.3 |
| 60-69 | 118 | 99 | 83.9 |
| 70+ | 66 | 63 | 95.5 |

## Age profile by outcome

```sql
SELECT CASE lung_cancer WHEN 1 THEN 'positive' ELSE 'negative' END AS outcome,
       COUNT(*) AS n, ROUND(AVG(age), 1) AS avg_age, MIN(age) AS min_age, MAX(age) AS max_age
FROM patients GROUP BY lung_cancer ORDER BY lung_cancer DESC
```

| outcome | n | avg_age | min_age | max_age |
|---|---|---|---|---|
| positive | 238 | 63.3 | 38 | 81 |
| negative | 38 | 60.7 | 21 | 87 |

## Lifestyle factors vs lung cancer

```sql
SELECT factor, factor_group, n_with, pct_positive_with, pct_positive_without,
       ROUND(pct_positive_with - pct_positive_without, 1) AS diff_pct_points,
       ROUND(pct_positive_with / NULLIF(pct_positive_without, 0), 2) AS relative_risk
FROM (
SELECT 'smoking' AS factor, 'lifestyle' AS factor_group,
       SUM(smoking) AS n_with,
       ROUND(100.0 * SUM(CASE WHEN smoking = 1 THEN lung_cancer END) / NULLIF(SUM(smoking), 0), 1) AS pct_positive_with,
       ROUND(100.0 * SUM(CASE WHEN smoking = 0 THEN lung_cancer END) / NULLIF(SUM(1 - smoking), 0), 1) AS pct_positive_without
FROM patients
UNION ALL
SELECT 'alcohol_consuming' AS factor, 'lifestyle' AS factor_group,
       SUM(alcohol_consuming) AS n_with,
       ROUND(100.0 * SUM(CASE WHEN alcohol_consuming = 1 THEN lung_cancer END) / NULLIF(SUM(alcohol_consuming), 0), 1) AS pct_positive_with,
       ROUND(100.0 * SUM(CASE WHEN alcohol_consuming = 0 THEN lung_cancer END) / NULLIF(SUM(1 - alcohol_consuming), 0), 1) AS pct_positive_without
FROM patients
UNION ALL
SELECT 'peer_pressure' AS factor, 'lifestyle' AS factor_group,
       SUM(peer_pressure) AS n_with,
       ROUND(100.0 * SUM(CASE WHEN peer_pressure = 1 THEN lung_cancer END) / NULLIF(SUM(peer_pressure), 0), 1) AS pct_positive_with,
       ROUND(100.0 * SUM(CASE WHEN peer_pressure = 0 THEN lung_cancer END) / NULLIF(SUM(1 - peer_pressure), 0), 1) AS pct_positive_without
FROM patients
)
ORDER BY diff_pct_points DESC
```

| factor | factor_group | n_with | pct_positive_with | pct_positive_without | diff_pct_points | relative_risk |
|---|---|---|---|---|---|---|
| alcohol_consuming | lifestyle | 152 | 95.4 | 75.0 | 20.4 | 1.27 |
| peer_pressure | lifestyle | 140 | 92.9 | 79.4 | 13.5 | 1.17 |
| smoking | lifestyle | 150 | 87.3 | 84.9 | 2.4 | 1.03 |

## Symptoms and clinical history vs lung cancer

```sql
SELECT factor, factor_group, n_with, pct_positive_with, pct_positive_without,
       ROUND(pct_positive_with - pct_positive_without, 1) AS diff_pct_points,
       ROUND(pct_positive_with / NULLIF(pct_positive_without, 0), 2) AS relative_risk
FROM (
SELECT 'yellow_fingers' AS factor, 'symptom' AS factor_group,
       SUM(yellow_fingers) AS n_with,
       ROUND(100.0 * SUM(CASE WHEN yellow_fingers = 1 THEN lung_cancer END) / NULLIF(SUM(yellow_fingers), 0), 1) AS pct_positive_with,
       ROUND(100.0 * SUM(CASE WHEN yellow_fingers = 0 THEN lung_cancer END) / NULLIF(SUM(1 - yellow_fingers), 0), 1) AS pct_positive_without
FROM patients
UNION ALL
SELECT 'fatigue' AS factor, 'symptom' AS factor_group,
       SUM(fatigue) AS n_with,
       ROUND(100.0 * SUM(CASE WHEN fatigue = 1 THEN lung_cancer END) / NULLIF(SUM(fatigue), 0), 1) AS pct_positive_with,
       ROUND(100.0 * SUM(CASE WHEN fatigue = 0 THEN lung_cancer END) / NULLIF(SUM(1 - fatigue), 0), 1) AS pct_positive_without
FROM patients
UNION ALL
SELECT 'wheezing' AS factor, 'symptom' AS factor_group,
       SUM(wheezing) AS n_with,
       ROUND(100.0 * SUM(CASE WHEN wheezing = 1 THEN lung_cancer END) / NULLIF(SUM(wheezing), 0), 1) AS pct_positive_with,
       ROUND(100.0 * SUM(CASE WHEN wheezing = 0 THEN lung_cancer END) / NULLIF(SUM(1 - wheezing), 0), 1) AS pct_positive_without
FROM patients
UNION ALL
SELECT 'coughing' AS factor, 'symptom' AS factor_group,
       SUM(coughing) AS n_with,
       ROUND(100.0 * SUM(CASE WHEN coughing = 1 THEN lung_cancer END) / NULLIF(SUM(coughing), 0), 1) AS pct_positive_with,
       ROUND(100.0 * SUM(CASE WHEN coughing = 0 THEN lung_cancer END) / NULLIF(SUM(1 - coughing), 0), 1) AS pct_positive_without
FROM patients
UNION ALL
SELECT 'shortness_of_breath' AS factor, 'symptom' AS factor_group,
       SUM(shortness_of_breath) AS n_with,
       ROUND(100.0 * SUM(CASE WHEN shortness_of_breath = 1 THEN lung_cancer END) / NULLIF(SUM(shortness_of_breath), 0), 1) AS pct_positive_with,
       ROUND(100.0 * SUM(CASE WHEN shortness_of_breath = 0 THEN lung_cancer END) / NULLIF(SUM(1 - shortness_of_breath), 0), 1) AS pct_positive_without
FROM patients
UNION ALL
SELECT 'swallowing_difficulty' AS factor, 'symptom' AS factor_group,
       SUM(swallowing_difficulty) AS n_with,
       ROUND(100.0 * SUM(CASE WHEN swallowing_difficulty = 1 THEN lung_cancer END) / NULLIF(SUM(swallowing_difficulty), 0), 1) AS pct_positive_with,
       ROUND(100.0 * SUM(CASE WHEN swallowing_difficulty = 0 THEN lung_cancer END) / NULLIF(SUM(1 - swallowing_difficulty), 0), 1) AS pct_positive_without
FROM patients
UNION ALL
SELECT 'chest_pain' AS factor, 'symptom' AS factor_group,
       SUM(chest_pain) AS n_with,
       ROUND(100.0 * SUM(CASE WHEN chest_pain = 1 THEN lung_cancer END) / NULLIF(SUM(chest_pain), 0), 1) AS pct_positive_with,
       ROUND(100.0 * SUM(CASE WHEN chest_pain = 0 THEN lung_cancer END) / NULLIF(SUM(1 - chest_pain), 0), 1) AS pct_positive_without
FROM patients
UNION ALL
SELECT 'chronic_disease' AS factor, 'clinical_history' AS factor_group,
       SUM(chronic_disease) AS n_with,
       ROUND(100.0 * SUM(CASE WHEN chronic_disease = 1 THEN lung_cancer END) / NULLIF(SUM(chronic_disease), 0), 1) AS pct_positive_with,
       ROUND(100.0 * SUM(CASE WHEN chronic_disease = 0 THEN lung_cancer END) / NULLIF(SUM(1 - chronic_disease), 0), 1) AS pct_positive_without
FROM patients
UNION ALL
SELECT 'allergy' AS factor, 'clinical_history' AS factor_group,
       SUM(allergy) AS n_with,
       ROUND(100.0 * SUM(CASE WHEN allergy = 1 THEN lung_cancer END) / NULLIF(SUM(allergy), 0), 1) AS pct_positive_with,
       ROUND(100.0 * SUM(CASE WHEN allergy = 0 THEN lung_cancer END) / NULLIF(SUM(1 - allergy), 0), 1) AS pct_positive_without
FROM patients
UNION ALL
SELECT 'anxiety' AS factor, 'clinical_history' AS factor_group,
       SUM(anxiety) AS n_with,
       ROUND(100.0 * SUM(CASE WHEN anxiety = 1 THEN lung_cancer END) / NULLIF(SUM(anxiety), 0), 1) AS pct_positive_with,
       ROUND(100.0 * SUM(CASE WHEN anxiety = 0 THEN lung_cancer END) / NULLIF(SUM(1 - anxiety), 0), 1) AS pct_positive_without
FROM patients
)
ORDER BY diff_pct_points DESC
```

| factor | factor_group | n_with | pct_positive_with | pct_positive_without | diff_pct_points | relative_risk |
|---|---|---|---|---|---|---|
| allergy | clinical_history | 151 | 96.7 | 73.6 | 23.1 | 1.31 |
| swallowing_difficulty | symptom | 129 | 96.1 | 77.6 | 18.5 | 1.24 |
| coughing | symptom | 159 | 93.7 | 76.1 | 17.6 | 1.23 |
| wheezing | symptom | 151 | 94.0 | 76.8 | 17.2 | 1.22 |
| chest_pain | symptom | 154 | 92.2 | 78.7 | 13.5 | 1.17 |
| yellow_fingers | symptom | 159 | 91.8 | 78.6 | 13.2 | 1.17 |
| fatigue | symptom | 183 | 90.2 | 78.5 | 11.7 | 1.15 |
| chronic_disease | clinical_history | 144 | 91.0 | 81.1 | 9.9 | 1.12 |
| anxiety | clinical_history | 137 | 91.2 | 81.3 | 9.9 | 1.12 |
| shortness_of_breath | symptom | 174 | 87.9 | 83.3 | 4.6 | 1.06 |

## All factors ranked by association

```sql
SELECT factor, factor_group, n_with, pct_positive_with, pct_positive_without,
       ROUND(pct_positive_with - pct_positive_without, 1) AS diff_pct_points,
       ROUND(pct_positive_with / NULLIF(pct_positive_without, 0), 2) AS relative_risk
FROM (
SELECT 'smoking' AS factor, 'lifestyle' AS factor_group,
       SUM(smoking) AS n_with,
       ROUND(100.0 * SUM(CASE WHEN smoking = 1 THEN lung_cancer END) / NULLIF(SUM(smoking), 0), 1) AS pct_positive_with,
       ROUND(100.0 * SUM(CASE WHEN smoking = 0 THEN lung_cancer END) / NULLIF(SUM(1 - smoking), 0), 1) AS pct_positive_without
FROM patients
UNION ALL
SELECT 'yellow_fingers' AS factor, 'symptom' AS factor_group,
       SUM(yellow_fingers) AS n_with,
       ROUND(100.0 * SUM(CASE WHEN yellow_fingers = 1 THEN lung_cancer END) / NULLIF(SUM(yellow_fingers), 0), 1) AS pct_positive_with,
       ROUND(100.0 * SUM(CASE WHEN yellow_fingers = 0 THEN lung_cancer END) / NULLIF(SUM(1 - yellow_fingers), 0), 1) AS pct_positive_without
FROM patients
UNION ALL
SELECT 'anxiety' AS factor, 'clinical_history' AS factor_group,
       SUM(anxiety) AS n_with,
       ROUND(100.0 * SUM(CASE WHEN anxiety = 1 THEN lung_cancer END) / NULLIF(SUM(anxiety), 0), 1) AS pct_positive_with,
       ROUND(100.0 * SUM(CASE WHEN anxiety = 0 THEN lung_cancer END) / NULLIF(SUM(1 - anxiety), 0), 1) AS pct_positive_without
FROM patients
UNION ALL
SELECT 'peer_pressure' AS factor, 'lifestyle' AS factor_group,
       SUM(peer_pressure) AS n_with,
       ROUND(100.0 * SUM(CASE WHEN peer_pressure = 1 THEN lung_cancer END) / NULLIF(SUM(peer_pressure), 0), 1) AS pct_positive_with,
       ROUND(100.0 * SUM(CASE WHEN peer_pressure = 0 THEN lung_cancer END) / NULLIF(SUM(1 - peer_pressure), 0), 1) AS pct_positive_without
FROM patients
UNION ALL
SELECT 'chronic_disease' AS factor, 'clinical_history' AS factor_group,
       SUM(chronic_disease) AS n_with,
       ROUND(100.0 * SUM(CASE WHEN chronic_disease = 1 THEN lung_cancer END) / NULLIF(SUM(chronic_disease), 0), 1) AS pct_positive_with,
       ROUND(100.0 * SUM(CASE WHEN chronic_disease = 0 THEN lung_cancer END) / NULLIF(SUM(1 - chronic_disease), 0), 1) AS pct_positive_without
FROM patients
UNION ALL
SELECT 'fatigue' AS factor, 'symptom' AS factor_group,
       SUM(fatigue) AS n_with,
       ROUND(100.0 * SUM(CASE WHEN fatigue = 1 THEN lung_cancer END) / NULLIF(SUM(fatigue), 0), 1) AS pct_positive_with,
       ROUND(100.0 * SUM(CASE WHEN fatigue = 0 THEN lung_cancer END) / NULLIF(SUM(1 - fatigue), 0), 1) AS pct_positive_without
FROM patients
UNION ALL
SELECT 'allergy' AS factor, 'clinical_history' AS factor_group,
       SUM(allergy) AS n_with,
       ROUND(100.0 * SUM(CASE WHEN allergy = 1 THEN lung_cancer END) / NULLIF(SUM(allergy), 0), 1) AS pct_positive_with,
       ROUND(100.0 * SUM(CASE WHEN allergy = 0 THEN lung_cancer END) / NULLIF(SUM(1 - allergy), 0), 1) AS pct_positive_without
FROM patients
UNION ALL
SELECT 'wheezing' AS factor, 'symptom' AS factor_group,
       SUM(wheezing) AS n_with,
       ROUND(100.0 * SUM(CASE WHEN wheezing = 1 THEN lung_cancer END) / NULLIF(SUM(wheezing), 0), 1) AS pct_positive_with,
       ROUND(100.0 * SUM(CASE WHEN wheezing = 0 THEN lung_cancer END) / NULLIF(SUM(1 - wheezing), 0), 1) AS pct_positive_without
FROM patients
UNION ALL
SELECT 'alcohol_consuming' AS factor, 'lifestyle' AS factor_group,
       SUM(alcohol_consuming) AS n_with,
       ROUND(100.0 * SUM(CASE WHEN alcohol_consuming = 1 THEN lung_cancer END) / NULLIF(SUM(alcohol_consuming), 0), 1) AS pct_positive_with,
       ROUND(100.0 * SUM(CASE WHEN alcohol_consuming = 0 THEN lung_cancer END) / NULLIF(SUM(1 - alcohol_consuming), 0), 1) AS pct_positive_without
FROM patients
UNION ALL
SELECT 'coughing' AS factor, 'symptom' AS factor_group,
       SUM(coughing) AS n_with,
       ROUND(100.0 * SUM(CASE WHEN coughing = 1 THEN lung_cancer END) / NULLIF(SUM(coughing), 0), 1) AS pct_positive_with,
       ROUND(100.0 * SUM(CASE WHEN coughing = 0 THEN lung_cancer END) / NULLIF(SUM(1 - coughing), 0), 1) AS pct_positive_without
FROM patients
UNION ALL
SELECT 'shortness_of_breath' AS factor, 'symptom' AS factor_group,
       SUM(shortness_of_breath) AS n_with,
       ROUND(100.0 * SUM(CASE WHEN shortness_of_breath = 1 THEN lung_cancer END) / NULLIF(SUM(shortness_of_breath), 0), 1) AS pct_positive_with,
       ROUND(100.0 * SUM(CASE WHEN shortness_of_breath = 0 THEN lung_cancer END) / NULLIF(SUM(1 - shortness_of_breath), 0), 1) AS pct_positive_without
FROM patients
UNION ALL
SELECT 'swallowing_difficulty' AS factor, 'symptom' AS factor_group,
       SUM(swallowing_difficulty) AS n_with,
       ROUND(100.0 * SUM(CASE WHEN swallowing_difficulty = 1 THEN lung_cancer END) / NULLIF(SUM(swallowing_difficulty), 0), 1) AS pct_positive_with,
       ROUND(100.0 * SUM(CASE WHEN swallowing_difficulty = 0 THEN lung_cancer END) / NULLIF(SUM(1 - swallowing_difficulty), 0), 1) AS pct_positive_without
FROM patients
UNION ALL
SELECT 'chest_pain' AS factor, 'symptom' AS factor_group,
       SUM(chest_pain) AS n_with,
       ROUND(100.0 * SUM(CASE WHEN chest_pain = 1 THEN lung_cancer END) / NULLIF(SUM(chest_pain), 0), 1) AS pct_positive_with,
       ROUND(100.0 * SUM(CASE WHEN chest_pain = 0 THEN lung_cancer END) / NULLIF(SUM(1 - chest_pain), 0), 1) AS pct_positive_without
FROM patients
)
ORDER BY diff_pct_points DESC
```

| factor | factor_group | n_with | pct_positive_with | pct_positive_without | diff_pct_points | relative_risk |
|---|---|---|---|---|---|---|
| allergy | clinical_history | 151 | 96.7 | 73.6 | 23.1 | 1.31 |
| alcohol_consuming | lifestyle | 152 | 95.4 | 75.0 | 20.4 | 1.27 |
| swallowing_difficulty | symptom | 129 | 96.1 | 77.6 | 18.5 | 1.24 |
| coughing | symptom | 159 | 93.7 | 76.1 | 17.6 | 1.23 |
| wheezing | symptom | 151 | 94.0 | 76.8 | 17.2 | 1.22 |
| peer_pressure | lifestyle | 140 | 92.9 | 79.4 | 13.5 | 1.17 |
| chest_pain | symptom | 154 | 92.2 | 78.7 | 13.5 | 1.17 |
| yellow_fingers | symptom | 159 | 91.8 | 78.6 | 13.2 | 1.17 |
| fatigue | symptom | 183 | 90.2 | 78.5 | 11.7 | 1.15 |
| anxiety | clinical_history | 137 | 91.2 | 81.3 | 9.9 | 1.12 |
| chronic_disease | clinical_history | 144 | 91.0 | 81.1 | 9.9 | 1.12 |
| shortness_of_breath | symptom | 174 | 87.9 | 83.3 | 4.6 | 1.06 |
| smoking | lifestyle | 150 | 87.3 | 84.9 | 2.4 | 1.03 |

## Smoking x alcohol combination

```sql
SELECT CASE smoking WHEN 1 THEN 'smoker' ELSE 'non-smoker' END AS smoking,
       CASE alcohol_consuming WHEN 1 THEN 'drinks' ELSE 'no alcohol' END AS alcohol,
       COUNT(*) AS n, ROUND(100.0 * AVG(lung_cancer), 1) AS pct_positive
FROM patients GROUP BY smoking, alcohol_consuming ORDER BY pct_positive DESC
```

| smoking | alcohol | n | pct_positive |
|---|---|---|---|
| smoker | drinks | 79 | 96.2 |
| non-smoker | drinks | 73 | 94.5 |
| smoker | no alcohol | 71 | 77.5 |
| non-smoker | no alcohol | 53 | 71.7 |

## Gender x smoking

```sql
SELECT CASE gender WHEN 'M' THEN 'male' ELSE 'female' END AS gender,
       CASE smoking WHEN 1 THEN 'smoker' ELSE 'non-smoker' END AS smoking,
       COUNT(*) AS n, ROUND(100.0 * AVG(lung_cancer), 1) AS pct_positive
FROM patients GROUP BY gender, smoking ORDER BY gender, smoking DESC
```

| gender | smoking | n | pct_positive |
|---|---|---|---|
| female | smoker | 70 | 85.7 |
| female | non-smoker | 64 | 82.8 |
| male | smoker | 80 | 88.8 |
| male | non-smoker | 62 | 87.1 |

## Symptom count vs lung cancer

```sql
WITH s AS (SELECT lung_cancer, (yellow_fingers + fatigue + wheezing + coughing + shortness_of_breath + swallowing_difficulty + chest_pain) AS symptom_count FROM patients)
SELECT symptom_count, COUNT(*) AS n, ROUND(100.0 * AVG(lung_cancer), 1) AS pct_positive
FROM s GROUP BY symptom_count ORDER BY symptom_count
```

| symptom_count | n | pct_positive |
|---|---|---|
| 0 | 4 | 25.0 |
| 1 | 12 | 58.3 |
| 2 | 36 | 55.6 |
| 3 | 42 | 81.0 |
| 4 | 67 | 95.5 |
| 5 | 69 | 95.7 |
| 6 | 36 | 100.0 |
| 7 | 10 | 100.0 |

## Model performance

```sql
SELECT split, metric, ROUND(value, 3) AS value FROM model_metrics
ORDER BY CASE split WHEN 'test' THEN 1 WHEN 'cv' THEN 2 ELSE 3 END, metric
```

| split | metric | value |
|---|---|---|
| test | accuracy | 0.839 |
| test | f1 | 0.897 |
| test | fn | 9.0 |
| test | fp | 0.0 |
| test | pr_auc | 0.996 |
| test | precision | 1.0 |
| test | recall_sensitivity | 0.813 |
| test | roc_auc | 0.971 |
| test | specificity | 1.0 |
| test | tn | 8.0 |
| test | tp | 39.0 |
| cv | roc_auc_mean | 0.932 |
| cv | roc_auc_std | 0.029 |
| test_at_0.5 | accuracy | 0.875 |
| baseline | accuracy | 0.857 |
| model | n_test | 56.0 |
| test_at_0.5 | recall_sensitivity | 0.854 |
| baseline | roc_auc | 0.5 |
| test_at_0.5 | specificity | 1.0 |
| baseline | specificity | 0.0 |
| model | threshold | 0.581 |

## Model drivers (odds ratios)

```sql
SELECT feature, feature_group, ROUND(coefficient, 3) AS coefficient,
       ROUND(odds_ratio, 2) AS odds_ratio, direction
FROM model_coefficients ORDER BY ABS(coefficient) DESC
```

| feature | feature_group | coefficient | odds_ratio | direction |
|---|---|---|---|---|
| allergy | clinical_history | 0.829 | 2.29 | raises risk |
| alcohol_consuming | lifestyle | 0.691 | 2.0 | raises risk |
| chronic_disease | clinical_history | 0.688 | 1.99 | raises risk |
| peer_pressure | lifestyle | 0.612 | 1.84 | raises risk |
| swallowing_difficulty | symptom | 0.608 | 1.84 | raises risk |
| fatigue | symptom | 0.594 | 1.81 | raises risk |
| yellow_fingers | symptom | 0.536 | 1.71 | raises risk |
| anxiety | clinical_history | 0.481 | 1.62 | raises risk |
| coughing | symptom | 0.45 | 1.57 | raises risk |
| wheezing | symptom | 0.408 | 1.5 | raises risk |
| chest_pain | symptom | 0.37 | 1.45 | raises risk |
| shortness_of_breath | symptom | 0.275 | 1.32 | raises risk |
| smoking | lifestyle | 0.219 | 1.24 | raises risk |
| age | demographic | 0.126 | 1.13 | raises risk |
| gender_male | demographic | 0.037 | 1.04 | raises risk |
