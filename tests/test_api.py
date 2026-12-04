import pytest
from fastapi.testclient import TestClient

from api.main import app

PATIENT = {"gender": "M", "age": 64, "smoking": True, "coughing": True, "chest_pain": True}


@pytest.fixture(scope="module")
def client(built):
    with TestClient(app) as c:  # runs lifespan -> loads model
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"] is True and body["db_rows"] > 0


def test_predict_ok(client):
    r = client.post("/predict", json=PATIENT)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["probability"] <= 1
    assert body["predicted_label"] in (0, 1)
    assert body["risk_band"] in {"low", "moderate", "high"}


@pytest.mark.parametrize("bad", [
    {**PATIENT, "age": -1},
    {**PATIENT, "gender": "X"},
    {**PATIENT, "unknown_field": 1},
    {"age": 50},
])
def test_predict_validation(client, bad):
    assert client.post("/predict", json=bad).status_code == 422


def test_insights(client):
    names = [i["name"] for i in client.get("/insights").json()]
    assert "by_gender" in names
    r = client.get("/insights/by_gender").json()
    assert r["rows"] and "pct_positive" in r["columns"]
    assert client.get("/insights/nope").status_code == 404


def test_model_card(client):
    m = client.get("/model").json()
    assert "test_at_tuned_threshold" in m and m["coefficients"]


def test_chat(client):
    r = client.post("/chat", json={"question": "Does risk increase with age?"})
    assert r.status_code == 200
    assert r.json()["sources"][0]["name"] == "by_age_band"
    assert client.post("/chat", json={"question": "x"}).status_code == 422
