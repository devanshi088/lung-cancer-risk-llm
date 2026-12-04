"""FastAPI backend.

    uvicorn api.main:app --reload --port 8000      # docs at http://localhost:8000/docs
"""
from __future__ import annotations

import inspect
import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from lcr import config, llm, rag
from lcr.db import query_df, records
from lcr.insights import BY_NAME, CATALOG, InsightUnavailable, run_insight
from lcr.predict import RiskModel

log = logging.getLogger("lcr.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = RiskModel() if config.MODEL_PATH.exists() else None
    if app.state.model is None:
        log.warning("No model at %s -> /predict disabled. Run: python -m lcr.train", config.MODEL_PATH)
    yield


# Newer FastAPI versions ship built-in OpenTelemetry hooks that crash every request
# when the installed opentelemetry-api version doesn't match. We don't need them.
_extra = (
    {"telemetry": {"tracing": False, "metrics": False, "logs": False}}
    if "telemetry" in inspect.signature(FastAPI.__init__).parameters
    else {}
)

app = FastAPI(
    title="Lung Cancer Risk & Insights API",
    version="1.0.0",
    description=config.DISCLAIMER,
    lifespan=lifespan,
    **_extra,
)


@app.middleware("http")
async def timing(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Process-Time-ms"] = f"{(time.perf_counter() - t0) * 1000:.1f}"
    return response


# ---------------------------------------------------------------- schemas
class PatientIn(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"example": {
        "gender": "M", "age": 64, "smoking": True, "yellow_fingers": True, "anxiety": False,
        "peer_pressure": False, "chronic_disease": True, "fatigue": True, "allergy": False,
        "wheezing": True, "alcohol_consuming": True, "coughing": True, "shortness_of_breath": True,
        "swallowing_difficulty": False, "chest_pain": True}})

    gender: Literal["M", "F"]
    age: int = Field(ge=1, le=120)
    smoking: bool = False
    yellow_fingers: bool = False
    anxiety: bool = False
    peer_pressure: bool = False
    chronic_disease: bool = False
    fatigue: bool = False
    allergy: bool = False
    wheezing: bool = False
    alcohol_consuming: bool = False
    coughing: bool = False
    shortness_of_breath: bool = False
    swallowing_difficulty: bool = False
    chest_pain: bool = False

    def features(self) -> dict:
        return {"gender_male": int(self.gender == "M"), "age": self.age,
                **{f: int(getattr(self, f)) for f in config.BINARY_FEATURES}}


class FactorOut(BaseModel):
    feature: str
    contribution: float
    effect: str


class PredictionOut(BaseModel):
    probability: float
    predicted_label: int
    risk_band: str
    threshold: float
    top_factors: list[FactorOut]
    disclaimer: str


class ChatIn(BaseModel):
    question: str = Field(min_length=3, max_length=500)


# ---------------------------------------------------------------- routes
@app.get("/health")
def health():
    try:
        n = int(query_df("SELECT COUNT(*) AS n FROM patients")["n"][0])
    except Exception as e:  # noqa: BLE001
        return {"status": "degraded", "db": f"error: {e}", "model_loaded": app.state.model is not None}
    dq = config.REPORTS_DIR / "data_quality.json"
    return {
        "status": "ok",
        "db_rows": n,
        "model_loaded": app.state.model is not None,
        "llm_provider": llm.provider(),
        "data_source": json.loads(dq.read_text()).get("source") if dq.exists() else None,
    }


@app.post("/predict", response_model=PredictionOut)
def predict(patient: PatientIn):
    if app.state.model is None:
        raise HTTPException(503, "Model not trained. Run: python -m lcr.train")
    return app.state.model.predict(patient.features())


@app.get("/insights")
def list_insights():
    return [{"name": i.name, "title": i.title, "description": i.description} for i in CATALOG]


@app.get("/insights/{name}")
def get_insight(name: str):
    if name not in BY_NAME:
        raise HTTPException(404, f"Unknown insight '{name}'")
    try:
        df = run_insight(name)
    except InsightUnavailable as e:
        raise HTTPException(409, str(e)) from e
    ins = BY_NAME[name]
    return {"name": name, "title": ins.title, "sql": ins.sql, "columns": list(df.columns), "rows": records(df)}


@app.get("/model")
def model_card():
    if not config.METRICS_PATH.exists():
        raise HTTPException(404, "No metrics yet. Run: python -m lcr.train")
    return json.loads(config.METRICS_PATH.read_text())


@app.post("/chat")
def chat(body: ChatIn):
    return rag.answer(body.question)
