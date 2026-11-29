from fastapi.testclient import TestClient

from serving.app import app
from serving.schemas import ChurnFeatures

client = TestClient(app)


def test_empty_payload_is_valid_schema():
    ChurnFeatures.model_validate({})


def test_rejects_negative_charges():
    resp = client.post("/predict", json={"MonthlyCharges": -1})
    assert resp.status_code == 422


def test_rejects_malformed_types():
    resp = client.post("/predict", json={"tenure": "not-a-number"})
    assert resp.status_code == 422


def test_rejects_unknown_fields():
    resp = client.post("/predict", json={"customerID": "x", "unexpected_col": 1})
    assert resp.status_code == 422


def test_rejects_senior_citizen_out_of_range():
    resp = client.post("/predict", json={"SeniorCitizen": 3})
    assert resp.status_code == 422
