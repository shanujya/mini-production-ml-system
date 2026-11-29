import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

from src.data_pipeline import build_preprocessor, clean_frame, split_frames, xy
from src.evaluate import heuristic_scores


def _tiny_frame() -> pd.DataFrame:
    n = 40
    rng = np.random.default_rng(0)
    return pd.DataFrame(
        {
            "customerID": [f"id-{i}" for i in range(n)],
            "gender": rng.choice(["Female", "Male"], n),
            "SeniorCitizen": rng.integers(0, 2, n),
            "Partner": rng.choice(["Yes", "No"], n),
            "Dependents": rng.choice(["Yes", "No"], n),
            "tenure": rng.integers(0, 72, n),
            "PhoneService": rng.choice(["Yes", "No"], n),
            "MultipleLines": rng.choice(["Yes", "No", "No phone service"], n),
            "InternetService": rng.choice(["DSL", "Fiber optic", "No"], n),
            "OnlineSecurity": rng.choice(["Yes", "No", "No internet service"], n),
            "OnlineBackup": rng.choice(["Yes", "No", "No internet service"], n),
            "DeviceProtection": rng.choice(["Yes", "No", "No internet service"], n),
            "TechSupport": rng.choice(["Yes", "No", "No internet service"], n),
            "StreamingTV": rng.choice(["Yes", "No", "No internet service"], n),
            "StreamingMovies": rng.choice(["Yes", "No", "No internet service"], n),
            "Contract": rng.choice(["Month-to-month", "One year", "Two year"], n),
            "PaperlessBilling": rng.choice(["Yes", "No"], n),
            "PaymentMethod": rng.choice(
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
                n,
            ),
            "MonthlyCharges": rng.uniform(20, 100, n),
            "TotalCharges": rng.uniform(20, 5000, n),
            "Churn": rng.choice(["Yes", "No"], n, p=[0.3, 0.7]),
        }
    )


def test_clean_maps_target_and_total_charges():
    df = _tiny_frame()
    df["TotalCharges"] = df["TotalCharges"].astype(object)
    df.loc[0, "TotalCharges"] = " "
    cleaned = clean_frame(df)
    assert set(cleaned["Churn"].unique()) <= {0, 1}
    assert pd.isna(cleaned.loc[0, "TotalCharges"])


def test_preprocessor_fitted_only_on_train():
    df = clean_frame(_tiny_frame())
    train, val, test = split_frames(df)
    pre = build_preprocessor()
    X_train, _ = xy(train)
    X_val, _ = xy(val)
    pre.fit(X_train)
    transformed = pre.transform(X_val)
    assert transformed.shape[0] == len(val)
    encoder: OneHotEncoder = pre.named_transformers_["cat"].named_steps["encoder"]
    # Unobserved category must not explode the schema.
    X_val_unknown = X_val.copy()
    X_val_unknown["Contract"] = "Lifetime-platinum"
    again = pre.transform(X_val_unknown)
    assert again.shape == transformed.shape


def test_heuristic_flags_short_month_to_month():
    df = clean_frame(_tiny_frame())
    X, _ = xy(df)
    X = X.copy()
    X.loc[0, "Contract"] = "Month-to-month"
    X.loc[0, "tenure"] = 2
    X.loc[1, "Contract"] = "Two year"
    X.loc[1, "tenure"] = 60
    scores = heuristic_scores(X)
    assert scores[0] == 1.0
    assert scores[1] == 0.0
