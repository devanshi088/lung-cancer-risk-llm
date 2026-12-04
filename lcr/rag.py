"""RAG over database query results.

    question
       |
       v
  [1] RETRIEVE  TF-IDF similarity: question vs. descriptions of the vetted SQL catalog
       |            (no match + LLM enabled -> [1b] LLM writes SQL, run behind a guard)
       v
  [2] EXECUTE   run the matched queries on a read-only SQLite connection
       |
       v
  [3] AUGMENT   result tables + their SQL go into the prompt as <context>
       |
       v
  [4] GENERATE  LLM answers ONLY from that context and cites [query_name]
                (LLM off/unavailable -> return the tables themselves)

Why "retrieve queries" instead of "retrieve text chunks": the knowledge here is
structured. Numbers must come from SQL, not from the model's memory, so the
retrievable unit is a query, and the context is its live result.
"""
from __future__ import annotations

import re
import sqlite3
from functools import lru_cache
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion

from lcr import config, llm
from lcr.db import connect_ro, records, to_markdown
from lcr.insights import BY_NAME, CATALOG, Insight, InsightUnavailable, run_insight

SYSTEM_PROMPT = """You are a data-analysis assistant for a public lung cancer SURVEY dataset stored in SQLite.

Rules:
1. Answer ONLY from the query results inside <context>. Do not add numbers or facts from outside knowledge.
2. Quote the exact figures you use and cite the source query in square brackets, e.g. [by_gender].
3. If the context does not answer the question, say so plainly and say what data would be needed. Never guess.
4. This is small, observational survey data: describe associations, never causation.
5. Never diagnose, never give medical advice. If asked for personal medical advice, say to consult a doctor.
6. Be concise: at most ~150 words, short paragraphs or bullets."""

SCHEMA_DOC = f"""Table patients (one row per survey respondent, duplicates removed):
  patient_id INTEGER, gender TEXT ('M'/'F'), age INTEGER, age_band TEXT ('<40','40-49','50-59','60-69','70+'),
  {", ".join(config.BINARY_FEATURES)} -- all INTEGER 0/1 (1 = yes),
  lung_cancer INTEGER 0/1 (1 = positive).
Table model_coefficients (feature, feature_group, coefficient, odds_ratio, direction).
Table model_metrics (split, metric, value)."""

TEXT2SQL_PROMPT = f"""Write ONE SQLite SELECT query that answers the user's question.
{SCHEMA_DOC}
Rules: SELECT or WITH only. Prefer aggregates (COUNT, AVG, percentages with ROUND(100.0*AVG(lung_cancer),1)).
Return only the SQL, no explanation, no markdown fences."""

ALLOWED_TABLES = {"patients", "model_metrics", "model_coefficients"}
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|attach|detach|pragma|vacuum|reindex|trigger|load_extension)\b",
    re.I,
)


# ---------------------------------------------------------------- retrieval
class InsightRetriever:
    """Word + character n-gram TF-IDF. Char n-grams make 'smokers' match 'smoking'
    without a stemmer. Swappable for sentence embeddings without touching callers."""

    def __init__(self, insights: list[Insight] = CATALOG):
        self.insights = list(insights)
        docs = [f"{i.title}. {i.description} {i.name.replace('_', ' ')}" for i in self.insights]
        self.vec = FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(4, 5), sublinear_tf=True)),
        ])
        self.matrix = self.vec.fit_transform(docs)

    def search(self, question: str, k: int = 2, min_score: float = 0.12) -> list[tuple[Insight, float]]:
        sims = cosine_similarity(self.vec.transform([question]), self.matrix)[0]
        ranked = sims.argsort()[::-1][:k]
        top = sims[ranked[0]]
        # keep the best hit, plus runners-up that are close to it
        return [
            (self.insights[i], round(float(sims[i]), 3))
            for i in ranked
            if sims[i] >= min_score and sims[i] >= 0.6 * top
        ]


@lru_cache(maxsize=1)
def get_retriever() -> InsightRetriever:
    return InsightRetriever()


# ---------------------------------------------------------------- guarded SQL
class UnsafeSQL(ValueError):
    pass


def validate_sql(sql: str) -> str:
    s = re.sub(r"^```(?:sql)?|```$", "", sql.strip(), flags=re.I).strip().rstrip(";").strip()
    if not s:
        raise UnsafeSQL("empty query")
    if ";" in s:
        raise UnsafeSQL("multiple statements are not allowed")
    if "--" in s or "/*" in s:
        raise UnsafeSQL("comments are not allowed")
    if not re.match(r"^(select|with)\b", s, re.I):
        raise UnsafeSQL("only SELECT / WITH queries are allowed")
    if _FORBIDDEN.search(s):
        raise UnsafeSQL("query contains a forbidden keyword")
    return s


def _authorizer(action, arg1, arg2, db_name, trigger):
    # Engine-level allow-list: the real control. Regex checks above are just fast rejects.
    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ:
        return sqlite3.SQLITE_OK if (arg1 in ALLOWED_TABLES or db_name is None) else sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION:
        return sqlite3.SQLITE_DENY if (arg2 or "").lower() == "load_extension" else sqlite3.SQLITE_OK
    if action == getattr(sqlite3, "SQLITE_RECURSIVE", -1):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def run_guarded_sql(sql: str, db_path: Path | None = None, max_rows: int = 50) -> tuple[str, pd.DataFrame]:
    safe = validate_sql(sql)
    con = connect_ro(db_path)  # file opened read-only + PRAGMA query_only
    try:
        con.set_authorizer(_authorizer)
        budget = {"ticks": 0}

        def _progress():  # abort runaway queries (~5M VM instructions)
            budget["ticks"] += 1
            return 1 if budget["ticks"] > 5000 else 0

        con.set_progress_handler(_progress, 1000)
        df = pd.read_sql_query(f"SELECT * FROM ({safe}) LIMIT {int(max_rows)}", con)
    except (sqlite3.DatabaseError, pd.errors.DatabaseError) as e:
        raise UnsafeSQL(f"query rejected or failed: {e}") from e
    finally:
        con.close()
    return safe, df


# ---------------------------------------------------------------- generation
def _context(sources: list[dict]) -> str:
    blocks = []
    for s in sources:
        blocks.append(
            f"### [{s['name']}] {s['title']}\nSQL:\n{s['sql']}\nResult:\n{to_markdown(pd.DataFrame(s['rows']))}"
        )
    return "\n\n".join(blocks)


def _extractive(sources: list[dict], note: str) -> str:
    parts = [note]
    for s in sources:
        parts.append(f"**{s['title']}** [{s['name']}]\n\n{to_markdown(pd.DataFrame(s['rows']))}")
    return "\n\n".join(parts)


def answer(question: str, db_path: Path | None = None, k: int = 2) -> dict:
    question = question.strip()
    hits = get_retriever().search(question, k=k)
    sources: list[dict] = []
    notes: list[str] = []
    mode = "catalog"

    for ins, score in hits:
        try:
            df = run_insight(ins.name, db_path)
        except InsightUnavailable as e:
            notes.append(str(e))
            continue
        sources.append({"name": ins.name, "title": ins.title, "sql": ins.sql,
                        "score": score, "rows": records(df)})

    if not sources and llm.is_enabled():
        mode = "text2sql"
        try:
            sql, df = run_guarded_sql(llm.complete(TEXT2SQL_PROMPT, question, max_tokens=400), db_path)
            sources.append({"name": "generated_sql", "title": "LLM-generated query (guarded)",
                            "sql": sql, "score": None, "rows": records(df)})
        except (UnsafeSQL, llm.LLMError) as e:
            notes.append(f"Generated SQL was not run: {e}")

    if not sources:
        examples = ", ".join(i.title.lower() for i in CATALOG[:6])
        return {
            "answer": "I couldn't match that to the data I can query. "
                      f"Try asking about: {examples}." + (f"\n\n_{'; '.join(notes)}_" if notes else ""),
            "sources": [], "mode": "no_match", "provider": llm.provider(),
        }

    if llm.is_enabled():
        try:
            text = llm.complete(
                SYSTEM_PROMPT,
                f"<context>\n{_context(sources)}\n</context>\n\nQuestion: {question}",
            )
        except llm.LLMError as e:
            mode += "+extractive"
            text = _extractive(sources, f"_LLM unavailable ({e}); showing the retrieved query results._")
    else:
        mode += "+extractive"
        text = _extractive(sources, "_LLM is off (LLM_PROVIDER=none), so here are the retrieved query results:_")

    return {"answer": text, "sources": sources, "mode": mode, "provider": llm.provider(), "notes": notes}


def list_topics() -> list[dict]:
    return [{"name": i.name, "title": i.title} for i in CATALOG]


__all__ = ["answer", "run_guarded_sql", "validate_sql", "UnsafeSQL", "get_retriever", "BY_NAME", "list_topics"]
