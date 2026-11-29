from fastapi.testclient import TestClient

from serving.app import app
from serving.inference import load_artifacts, records_to_frame, score_frame

client = TestClient(app)

SAMPLE = {
    "customerID": "0001-TEST",
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85,
}


def test_artifacts_load():
    pipeline, metadata = load_artifacts()
    assert "predict_proba" in dir(pipeline)
    assert 0 < metadata["threshold"] < 1


def test_score_frame_shape_and_ids():
    df = records_to_frame([SAMPLE, {**SAMPLE, "customerID": "0002-TEST", "Contract": "Two year", "tenure": 70}])
    out = score_frame(df)
    assert list(out.columns) == [
        "customerID",
        "churn_probability",
        "churn_prediction",
        "decision_threshold",
        "model_used",
        "fallback_reason",
    ]
    assert len(out) == 2
    assert out["churn_probability"].between(0, 1).all()
    assert set(out["churn_prediction"]).issubset({0, 1})
    assert out.iloc[0]["customerID"] == "0001-TEST"


def test_unobserved_category_does_not_crash():
    df = records_to_frame([{**SAMPLE, "PaymentMethod": "Crypto-wallet"}])
    out = score_frame(df)
    assert len(out) == 1


def test_health_and_predict_endpoints():
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is True
    resp = client.post("/predict", json=SAMPLE)
    assert resp.status_code == 200
    body = resp.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn_prediction"] in (0, 1)
    assert body["model_used"] in {"lightgbm", "heuristic_fallback"}
