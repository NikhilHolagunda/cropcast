"""API tests for CropCast. They load the committed model in backend/model/."""

import csv
import os

import pytest
from fastapi.testclient import TestClient

from main import app

DATA_FILE = os.path.join(os.path.dirname(__file__), "..", "..", "data", "crop_data.csv")
FEATURES = ["nitrogen", "phosphorus", "potassium", "temperature", "humidity", "ph", "rainfall"]


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def sample_rows(per_crop=3):
    seen = {}
    with open(DATA_FILE, newline="") as handle:
        for row in csv.DictReader(handle):
            if seen.setdefault(row["crop"], 0) < per_crop:
                seen[row["crop"]] += 1
                yield row


def test_health_says_model_is_loaded(client):
    assert client.get("/health").json() == {"status": "healthy", "model_loaded": True}


def test_metadata_lists_22_crops(client):
    metadata = client.get("/metadata").json()
    assert metadata["n_classes"] == 22
    assert len(metadata["crops"]) == 22


def test_prediction_shape(client):
    row = next(sample_rows())
    body = client.post("/predict", json={f: float(row[f]) for f in FEATURES}).json()

    assert body["predicted_crop"] in client.get("/metadata").json()["crops"]
    assert 0 <= body["confidence"] <= 1
    assert len(body["top_3"]) == 3
    assert body["top_3"][0]["crop"] == body["predicted_crop"]


def test_model_gets_known_rows_right(client):
    rows = list(sample_rows())
    correct = sum(
        client.post("/predict", json={f: float(r[f]) for f in FEATURES}).json()["predicted_crop"] == r["crop"]
        for r in rows
    )
    assert correct / len(rows) >= 0.9


def test_out_of_range_input_is_rejected(client):
    bad = {f: 50.0 for f in FEATURES} | {"ph": 20}
    assert client.post("/predict", json=bad).status_code == 422
