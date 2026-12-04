"""Streamlit front end. Talks to the FastAPI backend only (no direct DB/model access).

    streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import os

import httpx
import pandas as pd
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
DISCLAIMER = "Educational project on a small public survey dataset. Not a diagnostic tool and not medical advice."

st.set_page_config(page_title="Lung Cancer Risk & Insights", page_icon="🫁", layout="wide")


def api(method: str, path: str, **kw):
    try:
        r = httpx.request(method, f"{API}{path}", timeout=90, **kw)
    except httpx.HTTPError as e:
        st.error(f"Cannot reach API at {API} ({e.__class__.__name__}). Is uvicorn running?")
        st.stop()
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        st.error(f"API error {r.status_code}: {detail}")
        return None
    return r.json()


def pretty(name: str) -> str:
    return name.replace("_", " ").replace("gender male", "male").capitalize()


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("🫁 Lung Cancer Risk")
    h = api("GET", "/health")
    if h:
        st.metric("Patients in DB", h.get("db_rows", "–"))
        st.write(f"Model loaded: {'✅' if h.get('model_loaded') else '❌'}")
        st.write(f"LLM provider: `{h.get('llm_provider')}`")
        src = h.get("data_source") or "unknown"
        st.write(f"Data: `{src}`")
        if src.startswith("sample"):
            st.warning("Running on SYNTHETIC sample data. Add the real Kaggle CSV for real results.")
    st.caption(DISCLAIMER)

tab_pred, tab_ins, tab_chat, tab_model = st.tabs(
    ["🔮 Risk prediction", "📊 Data insights", "💬 Ask the data", "🧾 Model card"]
)

# ---------------------------------------------------------------- prediction
with tab_pred:
    st.subheader("Estimate risk for one profile")
    with st.form("predict"):
        c0, c1 = st.columns(2)
        gender = c0.radio("Gender", ["M", "F"], horizontal=True)
        age = c1.slider("Age", 18, 90, 60)
        groups = {
            "Lifestyle": ["smoking", "alcohol_consuming", "peer_pressure"],
            "Clinical history": ["chronic_disease", "allergy", "anxiety"],
            "Symptoms": ["yellow_fingers", "fatigue", "wheezing", "coughing",
                         "shortness_of_breath", "swallowing_difficulty", "chest_pain"],
        }
        flags = {}
        for col, (label, feats) in zip(st.columns(3), groups.items()):
            col.markdown(f"**{label}**")
            for f in feats:
                flags[f] = col.checkbox(pretty(f), key=f"cb_{f}")
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        res = api("POST", "/predict", json={"gender": gender, "age": age, **flags})
        if res:
            a, b, c = st.columns(3)
            a.metric("Model score (P positive)", f"{res['probability']:.0%}")
            b.metric("Risk band", res["risk_band"].title())
            c.metric("Classified as", "Positive" if res["predicted_label"] else "Negative",
                     help=f"Decision threshold {res['threshold']:.2f}, tuned on cross-validation")
            if res["top_factors"]:
                st.markdown("**What pushed this score** (contribution to log-odds)")
                fdf = pd.DataFrame(res["top_factors"])
                fdf["feature"] = fdf["feature"].map(pretty)
                st.bar_chart(fdf.set_index("feature")["contribution"], horizontal=True)
            st.caption(res["disclaimer"])

# ---------------------------------------------------------------- insights
with tab_ins:
    st.subheader("SQL insights")
    catalog = api("GET", "/insights") or []
    titles = {i["title"]: i["name"] for i in catalog}
    choice = st.selectbox("Insight", list(titles))
    if choice:
        ins = api("GET", f"/insights/{titles[choice]}")
        if ins:
            df = pd.DataFrame(ins["rows"], columns=ins["columns"])
            st.dataframe(df, width="stretch", hide_index=True)
            value_col = next((c for c in ["pct_positive", "pct_positive_with", "odds_ratio"] if c in df), None)
            label_cols = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c]) and c not in {"direction", "factor_group"}]
            if value_col and len(df) > 1:
                label = df[label_cols].astype(str).agg(" · ".join, axis=1) if label_cols else df.iloc[:, 0].astype(str)
                st.bar_chart(pd.Series(df[value_col].values, index=label, name=value_col))
            with st.expander("SQL"):
                st.code(ins["sql"], language="sql")

# ---------------------------------------------------------------- chat
with tab_chat:
    st.subheader("Ask questions about the data")
    st.caption("Answers are generated only from live SQL query results (RAG). Sources are shown under each answer.")
    if "messages" not in st.session_state:
        st.session_state.messages = []

    examples = ["Which symptom is most strongly linked to lung cancer?",
                "Do smokers have higher lung cancer rates?",
                "Does risk increase with age?",
                "How accurate is the model?"]
    cols = st.columns(len(examples))
    clicked = next((q for c, q in zip(cols, examples) if c.button(q, width="stretch")), None)

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            for s in m.get("sources", []):
                with st.expander(f"Source: {s['title']} [{s['name']}]"):
                    st.code(s["sql"], language="sql")
                    st.dataframe(pd.DataFrame(s["rows"]), hide_index=True)

    question = st.chat_input("e.g. Is coughing associated with lung cancer?") or clicked
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.spinner("Querying the database..."):
            res = api("POST", "/chat", json={"question": question})
        if res:
            st.session_state.messages.append({
                "role": "assistant",
                "content": res["answer"] + f"\n\n<sub>mode: {res['mode']} · provider: {res['provider']}</sub>",
                "sources": res["sources"],
            })
        st.rerun()

# ---------------------------------------------------------------- model card
with tab_model:
    st.subheader("Model card — Logistic Regression")
    m = api("GET", "/model")
    if m:
        t = m["test_at_tuned_threshold"]
        k = st.columns(5)
        k[0].metric("ROC-AUC (test)", f"{t['roc_auc']:.2f}")
        k[1].metric("CV ROC-AUC", f"{m['cv']['roc_auc_mean']:.2f} ± {m['cv']['roc_auc_std']:.2f}")
        k[2].metric("Sensitivity", f"{t['recall_sensitivity']:.2f}")
        k[3].metric("Specificity", f"{t['specificity']:.2f}")
        k[4].metric("Accuracy", f"{t['accuracy']:.2f}",
                    delta=f"{t['accuracy'] - m['baseline_majority_class']['accuracy']:+.2f} vs baseline")

        left, right = st.columns(2)
        with left:
            st.markdown("**Confusion matrix (test, tuned threshold)**")
            st.dataframe(pd.DataFrame([[t["tn"], t["fp"]], [t["fn"], t["tp"]]],
                                      index=["Actual neg", "Actual pos"], columns=["Pred neg", "Pred pos"]))
            st.markdown(
                f"- Train/test: **{m['n_train']} / {m['n_test']}** rows "
                f"(only **{m['test_negatives']}** negatives in test → metrics are noisy)\n"
                f"- Regularisation C = **{m['best_C']}**, threshold = **{m['threshold']:.2f}** (Youden's J on OOF preds)\n"
                f"- Majority-class baseline accuracy: **{m['baseline_majority_class']['accuracy']:.2f}**\n"
                f"- class_weight='balanced' → scores are rankings, not calibrated probabilities"
            )
        with right:
            st.markdown("**Odds ratios** (>1 raises odds; age is per 1 SD ≈ "
                        f"{m['age_sd_years']:.1f} years)")
            cdf = pd.DataFrame(m["coefficients"])
            cdf["feature"] = cdf["feature"].map(pretty)
            st.bar_chart(cdf.set_index("feature")["odds_ratio"], horizontal=True)
        st.caption(f"Trained {m['trained_at']} · scikit-learn {m['sklearn_version']}")
