"""Run after training and evaluate.py: python -m pytest"""
import pytest
from fastapi.testclient import TestClient

import app
from data import load, metrics


def test_split():
    labels, train, val, test = load()
    assert len(labels) == 77
    assert len(train[0]) == len(train[1]) and len(test[0]) == 3080
    assert not set(train[0]) & set(val[0])


def test_metrics():
    assert metrics([0, 1], [0, 1]) == {"accuracy": 1.0, "macro_f1": 1.0}
    assert metrics([0, 1], [0, 0])["accuracy"] == 0.5


@pytest.fixture(scope="module")
def client():
    if not (app.MODEL_DIR / "model.int8.onnx").exists():
        pytest.skip("no exported model: run train.py and evaluate.py first")
    with TestClient(app.app) as test_client:
        yield test_client


def test_predict(client):
    assert client.get("/health").json() == {"status": "ok"}
    body = client.post("/predict", json={"text": "I lost my card, what do I do?"}).json()
    assert body["intent"] == "lost_or_stolen_card"
    assert len(body["top3"]) == 3 and body["top3"][0]["intent"] == body["intent"]


@pytest.mark.parametrize("payload", [{}, {"text": ""}, {"text": "   "}, {"text": "a" * 1001}])
def test_rejects_bad_input(client, payload):
    assert client.post("/predict", json=payload).status_code == 422
