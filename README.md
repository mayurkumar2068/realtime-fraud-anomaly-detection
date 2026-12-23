# Credit Card Fraud Detection with Anomaly Detection

*Case Study: SecurePay FinTech (Master Artificial Intelligence) • Made by **Omeshwari Sarne**, Guru Govind Institute, Nasik*

This project detects fraudulent credit card transactions using semi-supervised novelty detection in Python and scikit-learn, comparing Isolation Forest against Local Outlier Factor (`novelty=True`) on the Kaggle/ULB dataset. It removes duplicates first, splits chronologically by `Time` (60/20/20) to prevent data leakage, selects hyperparameters and thresholds strictly on validation, freezes the decision before touching the test set once, and reports 95% stratified bootstrap confidence intervals. The final model (`LOF`, `n_neighbors=20`, trained on 20,000 normal transactions with only `Amount` scaled) is served through a validated FastAPI service (`POST /score` and `POST /score/batch`) backed by pytest tests and a latency benchmark.

---

## Final Test Results (Frozen Decision, Evaluated Once)

Held-out chronological test set: **`56,746` transactions**, **`74` frauds** (`0.1304%`), time span **`0.3190` days** (~7.7 hours). Confidence intervals use **1,000 stratified bootstrap resamples**.

| Model | Option | Threshold | Val PR-AUC | Test PR-AUC (95% CI) | Test Precision (95% CI) | Test Recall (95% CI) | Test F1 | FP / day | Alerts / day |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- | ---: | ---: | ---: |
| **LOF** | **A: Best F1 ★** | **3.0403** | **0.4271** | **0.3846** `[0.2917, 0.5096]` | **0.5278** `[0.4318, 0.6308]` | **0.5135** `[0.4054, 0.6216]` | **0.5205** | **106.6** | **225.7** |
| LOF | B: ~100/day (fallback) | 3.3890 | 0.4271 | 0.3846 `[0.2917, 0.5096]` | 0.6250 `[0.5000, 0.7556]` | 0.4054 `[0.2973, 0.5135]` | 0.4918 | 56.4 | 150.5 |
| LOF | C: ≥80% recall | 1.7344 | 0.4271 | 0.3846 `[0.2917, 0.5096]` | 0.0344 `[0.0302, 0.0386]` | 0.7838 `[0.6892, 0.8652]` | 0.0658 | 5,110.4 | 5,292.2 |
| IsolationForest | A: Best F1 | 0.5567 | 0.0380 | 0.0735 `[0.0565, 0.0971]` | 0.1140 `[0.0825, 0.1418]` | 0.4189 `[0.2973, 0.5270]` | 0.1792 | 755.6 | 852.8 |
| IsolationForest | B: ~100/day | 0.7127 | 0.0380 | 0.0735 `[0.0565, 0.0971]` | 0.0000 `[0.0000, 0.0000]` | 0.0000 `[0.0000, 0.0000]` | 0.0000 | 59.6 | 59.6 |
| IsolationForest | C: ≥80% recall | 0.4352 | 0.0380 | 0.0735 `[0.0565, 0.0971]` | 0.0358 `[0.0317, 0.0396]` | 0.8243 `[0.7297, 0.9054]` | 0.0687 | 5,144.9 | 5,336.1 |

- Recommended equivalent contamination (validation): **`0.00088`** (`0.088%`).
- Final model test counts (`LOF`, Option A): **`38` true positives**, **`34` false positives**, **`36` missed frauds** (`56,638` true negatives).
- Single-transaction API benchmark (Apple M1, 8 logical cores, 1,000 requests with **one sequential client** after 50 warm-up calls): **p50 `7.684 ms`**, **p95 `11.629 ms`**, **p99 `16.431 ms`**, **`120.4 req/s`**.
- Full analysis and business trade-offs: [reports/performance_report.md](reports/performance_report.md).

![Validation PR Curves with Thresholds A, B, and C](reports/figures/pr_curves_thresholds.png)

---

## Architecture

```mermaid
flowchart LR
    A["creditcard.csv<br/>(data/)"] --> B["src/preprocess.py<br/>dedupe + Time split + RobustScaler"]
    B --> C["src/models.py<br/>IsolationForest & LOF (novelty=True)"]
    C --> D["src/evaluate.py<br/>PR-AUC, thresholds, bootstrap CIs"]
    C --> E["models/lof.joblib<br/>& models/decision.json"]
    E --> F["api/main.py<br/>FastAPI POST /score & /score/batch"]
    B -.->|"transform_transactions()"| F
    C -.->|"score_anomaly()"| F
    F --> G["Decision: review / approve<br/>+ score & latency_ms"]
```

---

## Setup & Usage

### 1. Environment setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download the dataset
Download `creditcard.csv` from Kaggle/ULB:
- https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Place it at `data/creditcard.csv` (excluded from Git via `.gitignore`).

### 3. Reproduce training, evaluation, and report figures
Run the full notebook end-to-end from a clean kernel:
```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/fraud_detection.ipynb
```
This runs EDA, scaling checks, Isolation Forest tuning, LOF tuning & comparison, saves `models/iforest.joblib` and `models/lof.joblib`, evaluates the frozen `models/decision.json` on the test set once, and exports charts to `reports/figures/`.

### 4. Run the FastAPI service
```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000
```
- `GET /health` — service status, loaded model name, and frozen threshold.
- `POST /score` — scores one transaction (`V1`–`V28` and raw `Amount >= 0`).
- `POST /score/batch` — scores `1` to `1,000` transactions in one request.
- Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`.

### 5. Example `curl` request and real response
```bash
curl -sS -X POST http://127.0.0.1:8000/score \
  -H "Content-Type: application/json" \
  -d '{"V1": -1.148777, "V2": 0.950548, "V3": -2.815091, "V4": -2.11649, "V5": 3.419491, "V6": 2.498558, "V7": 0.553323, "V8": 1.05433, "V9": -0.305002, "V10": -0.041944, "V11": -0.241613, "V12": 0.089269, "V13": -0.381935, "V14": 1.112109, "V15": 0.265137, "V16": -0.638162, "V17": -0.333172, "V18": -0.49995, "V19": -0.31926, "V20": 0.135513, "V21": 0.217374, "V22": 0.707846, "V23": -0.227824, "V24": 0.759831, "V25": -0.165657, "V26": 0.117659, "V27": 0.525183, "V28": 0.309, "Amount": 9.17}'
```
Real response (first real request right after startup, with warm-up enabled):
```json
{"score":1.2533512668659563,"threshold":3.0403424664568233,"decision":"approve","model_name":"LOF","latency_ms":5.706374999135733}
```
*(After warm-up, 1,000 sequential calls recorded server-only p50 latency `4.616 ms` and p95 `7.607 ms`.)*

### 6. Run tests and benchmark
```bash
pytest -v
python scripts/benchmark.py --requests 1000 --warmup 50
```
Tests requiring `data/creditcard.csv` or `models/` automatically skip with a clear message if those files are missing.

### 7. Docker (mounts `models/` at runtime)
`models/` and `data/` are never baked into the image. The container runs as a non-root user on `python:3.14-slim` with exact pinned `scikit-learn==1.10.0`:
```bash
docker build -t fraud-anomaly-api .
docker run --rm -p 8000:8000 \
  -v "$(pwd)/models:/app/models:ro" \
  fraud-anomaly-api
```
*(Note: Docker CLI is installed locally, but the Docker daemon was not running in this environment, so the container build/run was not executed.)*

---

## Key ML Decisions

- **Why not accuracy?** With only `0.10%`–`0.20%` fraud, predicting "all normal" looks great on naive error rate (`99.83%`–`99.90%`) while catching zero frauds. Every decision uses **PR-AUC, precision, recall, F1, false positives, and alerts/day**.
- **Why normal-only training (semi-supervised novelty detection)?** Excluding known frauds from the training set keeps the detector focused on normal behavior. Comparing against unlabeled training proved why: Isolation Forest PR-AUC improved `+21.6%` (`0.0313` → `0.0380`), and LOF jumped **`9.4×`** (`0.0456` → `0.4271`).
- **How the threshold was chosen:** We never tuned scikit-learn's `contamination` parameter because it only shifts `offset_` without changing PR-AUC. Instead, we compared three validation thresholds — **A (best F1)**, **B (~100 alerts/day scaled by split time span)**, and **C (≥80% recall)** — and froze **LOF Option A (`3.0403`)** before touching the test set once. It catches **50% more fraud** than Option B (`27` vs `18` validation frauds) while keeping alerts practical (`173.9`/day on validation, `225.7`/day on test), whereas Option C creates `5,000+` false alarms/day.

---

## Limitations

- **Anonymised PCA features (`V1`–`V28`):** Because these features are already PCA-transformed and unnamed, a real production system must run its own raw-feature & PCA pipeline *before* calling this API.
- **No authentication or rate limiting:** Add API keys/mTLS, rate limiting, and HTTPS behind a gateway before exposing this service.
- **No live drift monitoring:** Fraud patterns shift even across 2 days (`0.2009%` train → `0.1004%` val → `0.1304%` test). Production requires score-percentile monitoring (`p99`, `p99.9`, `max`), analyst feedback logging, and periodic threshold recalibration.
- **Short dataset & few frauds:** The dataset covers only `1.9999` days (`57` frauds in validation, `74` in test), leading to ~`±10` percentage point bootstrap confidence intervals.
- **Labels used for filtering and tuning:** While LOF and Isolation Forest are unsupervised algorithms, `Class` labels were used to filter training rows to normal-only and select hyperparameters/thresholds on validation.
- **LOF duplicate-vector stability & grid boundary:** Even after exact full-row deduplication, `train` contains `4,623` extra repeated `(V1..V28, Amount)` rows at different timestamps (`7,128` rows in repeated groups; largest group `77`), and `561` validation / `648` test rows (all normal, `0` fraud) share a feature vector with `train`. Inside the saved 20,000-row LOF sample (`seed=42`), the largest duplicate group is `9` (below `n_neighbors=20`), so there are no extreme validation scores (`max = 4.5125`); over 5 random 20k samples, val PR-AUC averaged `0.4847 ± 0.0683`. In a 50,000-row sample, duplicate clusters reached `21` copies and caused `~10¹⁰` scores (PR-AUC fell to `0.0291`). Also, `n_neighbors=20` was the lowest value in the grid (`[20, 50, 100, 200]`), so smaller values might perform better. Future retraining must deduplicate feature-only vectors before fitting LOF.

---

## Project Structure

```text
├── api/main.py                  # FastAPI service (/health, /score, /score/batch)
├── notebooks/fraud_detection.ipynb  # Full reproducible analysis (Phases 1–4)
├── reports/
│   ├── performance_report.md    # 2–3 page technical & business report
│   ├── phase4_results.json      # Structured frozen validation/test metrics
│   └── figures/                 # Exported charts referenced by report & README
├── scripts/benchmark.py         # Single-request latency benchmark
├── src/
│   ├── preprocess.py            # Audit, dedupe, Time split, RobustScaler, inference transform
│   ├── models.py                # IsolationForest, LOF (novelty=True), bundle I/O
│   └── evaluate.py              # PR-AUC, thresholds A/B/C, stratified bootstrap CIs
├── tests/                       # Pytest unit, parity, and API validation tests
├── Dockerfile & .dockerignore   # Non-root slim container (mounts models/ at runtime)
├── requirements.txt             # Exact pinned dependencies (scikit-learn==1.10.0)
└── .gitignore                   # Excludes data/, models/, .venv/, caches, .env
```
