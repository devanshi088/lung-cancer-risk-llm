# Lung Cancer Risk Prediction with LLM-based Insights

End-to-end project on public healthcare survey data:

- **Pipeline:** Pandas cleaning → SQLite (with constraints and an audit log) → SQL pattern analysis
- **Model:** a scikit-learn Logistic Regression that classifies records as lung cancer positive or negative
- **API:** a FastAPI backend serving predictions, insights and a model card
- **App:** a Streamlit front end
- **Chatbot:** an LLM that answers questions **only from live database query results** (RAG over SQL)

> Educational project on a small public survey dataset. Not a diagnostic tool and not medical advice.

---

## Architecture

```
 survey lung cancer.csv
        │  lcr/ingest.py   (validate headers → map 1/2→0/1, YES/NO→1/0 → drop invalid + duplicates)
        ▼
 ┌──────────────────────┐   lcr/insights.py  (12 vetted SQL queries)
 │  SQLite              │──────────────────────────────────────────┐
 │  patients            │                                          │
 │  ingest_log (audit)  │   lcr/train.py                           │
 │  model_metrics       │◀── LogisticRegression ──▶ models/*.joblib│
 │  model_coefficients  │                                          │
 └──────────────────────┘                                          │
        ▲ read-only                                                │
        │                                                          ▼
 ┌──────────────────────────── FastAPI (api/main.py) ─────────────────────────┐
 │ /predict  → RiskModel → probability + per-feature log-odds contributions    │
 │ /insights → run catalog query                                               │
 │ /chat     → RAG: retrieve query (TF-IDF) → run SQL → context → LLM answer   │
 │             no match → LLM writes SQL → guarded read-only execution         │
 │ /model    → metrics.json (model card)                                       │
 └─────────────────────────────────────────────────────────────────────────────┘
        ▲ HTTP
 Streamlit (app/streamlit_app.py): Predict · Insights · Ask the data · Model card
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Data: download "survey lung cancer.csv" from
#    https://www.kaggle.com/datasets/mysarahmadbhat/lung-cancer
#    and put it in data/raw/  (exact file name: "survey lung cancer.csv")
#    No Kaggle access yet? python scripts/make_sample_data.py  (synthetic, same schema)

python -m lcr.ingest              # CSV → SQLite + reports/data_quality.json
python -m lcr.train               # model + metrics
python -m lcr.insights --report   # reports/eda_report.md

# 2. Run (two terminals)
uvicorn api.main:app --reload --port 8000     # API docs: http://localhost:8000/docs
streamlit run app/streamlit_app.py            # UI: http://localhost:8501

# 3. Tests
pytest -q                                     # 35 tests
```

`make pipeline`, `make api`, `make app` and `make test` do the same things on Linux/macOS.

### Turning on the LLM

The chatbot works with no key: it returns the retrieved tables (extractive mode). For written answers:

```bash
# Free, local
ollama pull llama3.1
export LLM_PROVIDER=ollama

# or Anthropic
export LLM_PROVIDER=anthropic ANTHROPIC_API_KEY=sk-ant-...

# or any OpenAI-compatible API (OpenAI, Groq, Together ...)
export LLM_PROVIDER=openai OPENAI_API_KEY=... LLM_MODEL=<model> [OPENAI_BASE_URL=...]
```

On Windows PowerShell, use `$env:LLM_PROVIDER="ollama"` instead of `export`.

## Results (real Kaggle data)

| Metric | Value |
|---|---|
| Rows: raw → clean | 309 → 276 (33 exact duplicates removed) |
| Class balance | 238 positive / 38 negative (86.2% positive) |
| CV ROC-AUC (5-fold, stratified) | 0.932 ± 0.029 |
| Test ROC-AUC | 0.971 |
| Sensitivity / Specificity (test) | 0.812 / 1.000 |
| Accuracy vs majority-class baseline | 0.839 vs 0.857 (the baseline catches 0 negatives) |
| Decision threshold (Youden's J, out-of-fold) | 0.581 |
| Top odds ratios | allergy 2.29 · alcohol 2.00 · chronic disease 1.99 · peer pressure 1.84 |

SQL highlights: allergy 96.7% vs 73.6% positive (+23.1 pts), alcohol 95.4% vs 75.0% (+20.4 pts), smoking 87.3% vs 84.9% (+2.4 pts, weak in this survey; see the limitations below).

---

## Design decisions

| Decision | Why |
|---|---|
| Survey 1/2 coding → 0/1 | Binary 0/1 makes SQL `AVG()` a rate and makes coefficients interpretable |
| Drop exact duplicates (about 33 of 309 in the real file) | There's no respondent ID, so identical rows are likely double entries, and they would leak across train and test |
| SQLite `CHECK` constraints | A second line of defence if cleaning lets a bad value through |
| `ingest_log` with the source SHA-256 | Lineage: you can say exactly which file a model was trained on |
| Train from SQLite, not the CSV | One source of truth |
| Stratified split + `class_weight="balanced"` | The positive class is about 87%. A model that predicts "positive" for everyone gets about 87% accuracy, so the majority-class baseline is reported next to it |
| ROC-AUC, PR-AUC, sensitivity, specificity | Accuracy alone hides the minority class |
| `C` tuned by stratified 5-fold CV | Regularisation for a small dataset |
| Threshold set with Youden's J on **out-of-fold training** predictions | Choosing it on the test set would be leakage |
| Scale only `age` | Binary coefficients stay readable as odds ratios |
| Retrieve **SQL queries**, not text chunks | All numbers must come from the DB at query time, never from the LLM's memory |
| Text-to-SQL behind 4 layers | Regex pre-check → read-only file open → `PRAGMA query_only` → SQLite authorizer allow-list (+ row cap + CPU budget) |
| LLM via plain HTTP, 3 providers + fallback | No vendor lock-in, and the app degrades gracefully without a key |

## Known limitations

- **Small sample.** About 276 rows after deduplication, with fewer than 40 negatives in the real file. The test set holds fewer than 10 negatives, so test metrics have wide error bars. Use the CV mean ± std.
- **Survey data, self-reported, no clinical ground truth.** The results are associations, not causes. Some features (e.g. "yellow fingers") are proxies for smoking, which is why the smoking coefficient on its own can look weak (collinearity).
- **`class_weight="balanced"` shifts the probabilities.** The score ranks patients well but isn't a calibrated risk. Fix: `CalibratedClassifierCV`, or report the score as a rank.
- **TF-IDF retrieval is lexical.** Next step: sentence embeddings, with a small labelled set of questions to evaluate retrieval.
- **No auth or rate limiting on the API.** Fine for a demo, not for production.

## Project layout

```
lcr/config.py        settings, feature groups, env overrides
lcr/ingest.py        extract → validate → clean → load
lcr/db.py            read-only / read-write connections, helpers
lcr/insights.py      SQL insight catalog (+ report generator)
lcr/train.py         training, evaluation, model card
lcr/predict.py       inference + per-feature explanations
lcr/llm.py           provider-agnostic LLM client
lcr/rag.py           retriever, SQL guard, prompts, answer()
api/main.py          FastAPI app
app/streamlit_app.py Streamlit UI
sql/schema.sql       DDL with constraints
scripts/make_sample_data.py   synthetic data with the same schema
tests/               pipeline, RAG / SQL-guard, API tests
```
