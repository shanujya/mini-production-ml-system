<div class="titleblock">

**BITS Pilani — Work Integrated Learning Programmes (WILP)**

# Design and Build a Mini Production ML System

## Customer churn prediction (Option A)

**Course:** ML Model Engineering  
**Student:** Shanujya Mishra  
**ID:** 2025EM1200039  
**Submission:** Single consolidated report (6–10 pages)  
**Code proof:** [https://github.com/shanujya/mini-production-ml-system](https://github.com/shanujya/mini-production-ml-system)

</div>

This report documents a complete, cohesive production path for IBM Telco customer churn: leak-free preprocessing, a justified metric suite, serialized artifacts, a FastAPI service plus batch CLI, empirical latency/throughput numbers, and an operational drift/fallback blueprint. Accuracy is recorded but is **not** the success criterion.

## 1. Problem formulation, ingestion, and leak-free splitting

**Business objective.** Score a subscriber for the probability they cancel before the next billing cycle so retention teams can intervene on high-risk accounts without flooding the base with false alarms.

**Target.** Binary `Churn` (`Yes` → 1). Prevalence on the training partition is **26.5%** (imbalanced, not extreme).

**Inputs.** Nineteen operational features available at scoring time: `tenure`, `MonthlyCharges`, `TotalCharges`, `SeniorCitizen`, plus contract, billing, internet, and add-on categoricals. `customerID` is an opaque record key and is **never** a model feature.

**Serving paradigm.** Dual path, matching day-to-day operations:

- **Online:** REST `POST /predict` for a single customer payload (event-driven CRM / care desk).
- **Batch:** `serving/predict_batch.py` for campaign files (vectorized scoring, IDs preserved).

**Dataset.** IBM Telco Customer Churn (`n = 7,043` after load). It is a **cross-sectional snapshot**: there is no event timestamp, so a calendar cutoff split is not identifiable. Tenure is a *duration feature*, not a time index. Using it as a split key would discard the main tenure–churn relationship rather than prevent look-ahead.

**Partitioning.** Stratified 70 / 15 / 15 on the label (`random_state=42`): 4,929 train / 1,057 validation / 1,057 test. Stratification keeps the 26.5% rate aligned across folds so PR-AUC and threshold search are comparable.

**Leakage safeguards.**

- All imputers, the scaler, and the one-hot encoder live in a sklearn `Pipeline` fitted **only on train**.
- Validation, test, and live inference call `transform` / `predict_proba` only.
- `TotalCharges` blanks (tenure = 0) are coerced to numeric missing and median-imputed from **train**.
- `OneHotEncoder(handle_unknown="ignore")` so a new category does not leak a fitted dummy from the future.
- No post-event aggregates (e.g. “months since churn”) exist in this schema; we still treat `TotalCharges` as a function of tenure and monthly rate and do not engineer target-derived ratios at serve time.

```
Raw CSV → clean types → stratified split
                ↓
        fit preprocess on TRAIN only
                ↓
     transform val / test / live rows
```

## 2. Preprocessing, baseline, and model engineering

**Preprocess.** Median impute + `StandardScaler` on numeric columns; most-frequent impute + one-hot on categoricals; remainder dropped.

**Baselines (interpretable).**

1. **Dummy prior:** always emit the training churn rate; threshold 0.5 never predicts churn. This is the “do nothing” policy.
2. **Heuristic rule:** predict churn if `Contract == Month-to-month` **and** `tenure ≤ 6`. This is the operations story a retention manager would write on a whiteboard.
3. **Logistic regression** with `class_weight="balanced"` as a linear, still-auditable model.

**Primary model.** LightGBM (`n_estimators=300`, `learning_rate=0.05`) with **`scale_pos_weight = n_neg / n_pos = 2.77`**. Class skew is handled by a cost-sensitive loss, **not** random oversampling (which would distort calibration and leak if applied before the split). The decision threshold is **not** left at 0.5: it is chosen on **validation** to maximise **macro-F1** (`t* = 0.66`) and then frozen for test and production.

**Metric justification.**

| Metric | Why it is used here |
| --- | --- |
| **PR-AUC** | Primary ranking quality under 26.5% prevalence; ignores the easy true-negative mass that inflates accuracy/ROC. |
| **F1-macro** | Treats retain and churn as equally important classes for a balanced operating point. |
| **Recall@Precision≥0.50** | “How many churners can we catch if we refuse to drop precision below 50%?” — campaign capacity. |
| ROC-AUC | Secondary; reported for completeness, not as the gate. |
| Accuracy | Shown only to illustrate why it is a poor bar (dummy already has 73.5%). |

### Test-set comparison (held-out 1,057 rows)

| Model | PR-AUC | ROC-AUC | F1-macro | Precision (churn) | Recall (churn) | Recall@P≥0.50 | Accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy prior | 0.265 | 0.500 | 0.424 | 0.000 | 0.000 | 0.000 | 0.735 |
| Heuristic rule | 0.416 | 0.671 | 0.684 | 0.600 | 0.450 | 0.450 | 0.775 |
| LogReg balanced | 0.641 | 0.849 | 0.714 | 0.508 | 0.811 | 0.811 | 0.742 |
| **LightGBM + t\*** | **0.643** | 0.836 | **0.728** | **0.614** | 0.579 | 0.775 | 0.792 |

LightGBM and balanced logistic regression are close on PR-AUC. LightGBM is selected for production because validation-tuned macro-F1 is higher and the same sklearn pipeline serializes cleanly with the preprocessor. Logistic regression remains the **on-call linear backup** in the report; the coded fallback is the heuristic (no extra artifact).

**Confusion matrix (LightGBM, test, t = 0.66):** TN 675, FP 102, FN 118, TP 162.

<img src="confusion_matrix.png" alt="Confusion matrix" width="420" />
<p class="caption">Figure 1. Test confusion matrix at the frozen validation threshold.</p>

<img src="pr_curve.png" alt="PR curve" width="420" />
<p class="caption">Figure 2. Precision–recall curve on the test partition (PR-AUC = 0.643).</p>

**Artifacts.** `artifacts/churn_pipeline.joblib` (preprocess + LightGBM), `artifacts/metadata.json` (threshold, metrics, heuristic constants), `artifacts/train_feature_baseline.json` (histograms for PSI/KS).

## 3. Production architecture and inference

<img src="architecture.png" alt="Architecture" width="720" />
<p class="caption">Figure 3. Decoupled train vs serve: one serialized pipeline, two inference surfaces, shared monitoring hooks.</p>

The training job is offline. Serving loads the **frozen** joblib file; it never refits. Pydantic (`extra="forbid"`) rejects unknown keys and illegal types with **HTTP 422** before the model runs.

| Endpoint / CLI | Contract |
| --- | --- |
| `GET /health` | `{status, model_loaded, threshold}` |
| `POST /predict` | One `ChurnFeatures` body → probability, 0/1, threshold, `model_used` |
| `python serving/predict_batch.py --input --output` | CSV in, CSV out with `customerID`, logs records/s |
| `GET /metrics` | In-process p50/p95/p99 and error rate |

**Example (online).**

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/predict -H 'Content-Type: application/json' \
  -d '{"customerID":"0001-TEST","tenure":1,"Contract":"Month-to-month", ...}'
```

**Example (batch).**

```bash
python serving/predict_batch.py \
  --input data/raw/Telco-Customer-Churn.csv \
  --output outputs/scored.csv \
  --drift-report outputs/drift.json
```

**Container.** `Dockerfile` serves uvicorn on port 8000; Docker is optional. Pinned `requirements.txt` plus this README is sufficient for local reproduction (`python src/train.py` then `uvicorn serving.app:app`).

**Fallback.** If `predict_proba` raises, the API does **not** fail closed with a 500 for model internals: it emits the heuristic probability (0.75 if the short month-to-month rule fires, else the training prior 0.265) and sets `model_used=heuristic_fallback` with the exception string. Schema violations still 422. Residual uncaught errors 500.

**Tests.** Twelve unit tests cover 422 on malformed types / extra fields / out-of-range `SeniorCitizen`, leak-free `transform` with an unseen category, heuristic flags, `/health`+`/predict`, and prediction shape/IDs (`pytest -q`: 12 passed).

## 4. Profiling, robustness, and drift monitoring

### 4.1 Empirical performance

Measured with `serving/benchmark.py` against FastAPI `TestClient` (same code path as HTTP, no extra network hop) on this machine.

| Surface | Result |
| --- | --- |
| API requests | 300 / 300 HTTP 200 |
| p50 latency | **88.0 ms** |
| p95 latency | **122.3 ms** |
| p99 latency | **158.6 ms** |
| Batch | 400 rows in 0.11 s → **~3,760 records/s** |
| Malformed payload | HTTP **422** |
| Extra field | HTTP **422** |

For a care-desk event this p95 is acceptable. Campaign scoring is comfortably a batch job.

### 4.2 Robustness and edge cases

| Case | Behaviour |
| --- | --- |
| Missing optional fields | Imputed by the **train-fitted** pipeline; request returns 200 |
| Unobserved category (`PaymentMethod=Crypto-wallet`) | OHE ignore; LightGBM scores (example p ≈ 0.22) |
| Extreme numeric outlier (`MonthlyCharges=9999`, `tenure=720`) | Scaled as a large z-score; still LightGBM (example p ≈ 0.29) |
| `tenure="not-a-number"`, negative charges | **422** from Pydantic |
| Unknown JSON key | **422** (`extra="forbid"`) |
| Model exception | Heuristic probability + `fallback_reason` |

### 4.3 Operational monitoring blueprint

**Feature drift.** At batch time, `monitoring/drift.py` compares live numeric columns to the training histogram (10 bins) via **Population Stability Index**, and runs a **Kolmogorov–Smirnov** test against a stored train sample (n = 500). Categorical PSI uses training class shares.

| PSI | Action |
| --- | ---: |
| &lt; 0.10 | Stable — log only |
| 0.10–0.20 | Moderate shift — ticket to the ML owner |
| &gt; 0.20 | Significant — page + block auto-refresh of the production joblib until review |
| KS p &lt; 0.01 and statistic &gt; 0.15 | Same as significant PSI |

**Sanity check on this dataset.** Scoring the **test** slice vs the train baseline: tenure PSI ≈ **0.010**, monthly charges PSI ≈ **0.022**, **no alerts** (same generating process). After a synthetic shift (`tenure + 40`, charges × 2.5): tenure PSI ≈ **7.33**, monthly PSI ≈ **4.65**, `retrain_recommended=true`.

**System metrics to log (API `/metrics` plus access logs).** Request count, 4xx (schema), 5xx (unexpected), fallback rate, latency p50/p95/p99, batch records/s, drift alert set.

**Retrain trigger.** Any of: PSI &gt; 0.20 on a core feature (`tenure`, `MonthlyCharges`, `Contract`) for two consecutive daily batches; fallback rate &gt; 2%; p95 latency &gt; 300 ms for 15 minutes; weekly PR-AUC on a delayed label window dropping more than 0.03 vs the frozen test PR-AUC (0.643). Retrain is **gated**: fit on a new time-respecting extract if a date column is later added; until then, repeat the stratified protocol, compare validation PR-AUC, and only then replace `churn_pipeline.joblib`.

**Reliability.** Prefer a stale but validated model plus heuristic fallback over a silent empty response. If the artifact file is missing, `/health` reports `degraded` and load balancer can fail the replica.

## 5. Reproducibility and limitations

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/train.py
PYTHONPATH=. uvicorn serving.app:app --port 8000
pytest -q
python serving/benchmark.py
```

**Limitations.** (1) Telco has no event time, so the assignment’s preferred temporal cutoff is discussed rather than faked. (2) Labels are a billing-cycle snapshot, not a survival outcome. (3) LightGBM probabilities are not Platt/isotonic calibrated; thresholding is empirical. (4) Docker does not retrain; it only serves committed artifacts.

## 6. Repository and submission checklist

**Public Git repository (mandatory proof):** [https://github.com/shanujya/mini-production-ml-system](https://github.com/shanujya/mini-production-ml-system)

The repo contains `README.md`, pinned `requirements.txt`, `Dockerfile`, `src/` (pipeline, train, evaluate), `serving/` (API, schemas, batch, benchmark), `monitoring/drift.py`, `tests/`, and serialized artifacts.

**This PDF filename:** `MLME_Assignment_2025EM1200039_Shanujya_Mishra.pdf`

---

*End of report. All numeric results in Sections 2 and 4 were produced by `src/train.py` and `serving/benchmark.py` in this repository.*
