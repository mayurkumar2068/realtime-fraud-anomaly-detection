# Project Explanation: Real-Time Anomaly Detection in Financial Transactions

- **Case Study:** SecurePay FinTech (Master Artificial Intelligence)
- **Author:** Omeshwari Sarne — Guru Govind Institute, Nasik
- **Repository:** https://github.com/mayurkumar2068/realtime-fraud-anomaly-detection
- **Live Frontend Demo (Static Preview):** https://mayurkumar2068.github.io/realtime-fraud-anomaly-detection/

---

## 1. What Is This Project?

This project is an **end-to-end credit card fraud detection system** built with Python, scikit-learn, FastAPI, and a responsive multi-page web workbench.

Instead of relying on traditional classification models from the start, the main system (**v1**) uses **semi-supervised novelty detection** (a type of anomaly detection). It learns what *normal* card payments look like from historical non-fraud transactions, then assigns every new transaction an **anomaly score** (`-model.score_samples(X)`, where **higher = more suspicious**). If the score is at or above a frozen threshold (`3.0403`), the transaction is flagged as **`review`** for a human fraud analyst; otherwise, it is marked **`approve`**.

Two anomaly detection algorithms are trained, tuned, and compared side by side:
1. **Isolation Forest (IF)** — isolates unusual points using random decision trees.
2. **Local Outlier Factor (`LOF`, `novelty=True`)** — measures whether a transaction sits in a much less dense neighborhood than its closest normal neighbors.

In addition, the project includes a separate research experiment (**v2**) that benchmarks supervised models (`LogisticRegression` and `HistGradientBoostingClassifier`) against the anomaly detectors to measure honestly how much fraud labels help.

---

## 2. Why Was This Project Built?

Credit card fraud creates several real-world engineering challenges that simple textbook demos ignore:

1. **Extreme class imbalance:** In the Kaggle/ULB dataset (`284,807` transactions), only **`492` (`0.1727%`)** are fraud. A broken model that blindly labels *every* transaction as "normal" still looks `99.83%` right on naive error rate while catching **zero frauds**.
2. **Cold-start & evolving fraud:** New payment systems often start with very few confirmed fraud labels, and fraudsters constantly change tactics. Anomaly detection can flag unusual behavior without needing large numbers of labeled fraud examples up front.
3. **Preventing data leakage:** Many beginner notebooks randomly shuffle transactions, leave duplicate rows across train and test, or tune thresholds on the test set. Those shortcuts produce unrealistically high scores that fail in production.
4. **Operational alert fatigue:** Flagging too many legitimate purchases frustrates customers and overwhelms fraud analysts. A real system must turn anomaly scores into a **business-ready threshold** based on daily alert volume and precision/recall trade-offs.
5. **Production engineering & portfolio value:** Beyond a Jupyter notebook, this Master's and portfolio project demonstrates how to ship reusable Python modules (`src/`), automated tests (`pytest`), a validated REST API (`FastAPI`), latency benchmarking, containerization (`Dockerfile`), and an interactive web UI.

---

## 3. How Does the Project Work? (End-to-End Flow)

```mermaid
flowchart LR
    A["Kaggle/ULB Dataset<br/>data/creditcard.csv"] --> B["Clean & Split<br/>src/preprocess.py"]
    B --> C["Train Anomaly Models<br/>src/models.py"]
    C --> D["Tune & Pick Threshold<br/>src/evaluate.py (Validation Only)"]
    D --> E["Freeze Decision<br/>models/decision.json"]
    E --> F["One-Time Test Evaluation<br/>reports/performance_report.md"]
    E --> G["FastAPI Scoring Service<br/>api/main.py (/score, /score/batch)"]
    G --> H["Interactive Web Workbench<br/>frontend/ (10 pages)"]
```

### Step-by-step workflow
1. **Data audit & deduplication (`src/preprocess.py`):** Loads `data/creditcard.csv` (`284,807` rows, `31` columns, `0` missing values, `1.9999` days) and removes **`1,081` exact duplicate rows** (`1,062` normal, `19` fraud), leaving **`283,726`** clean transactions.
2. **Chronological 60/20/20 split by `Time`:** No random shuffling is used. The split mimics production (train on the past, validate on the near future, test on the latest future), with zero timestamp ties at either boundary:
   - **Train:** `170,235` rows (`342` frauds, `0.2009%`, `1.3934` days)
   - **Validation:** `56,745` rows (`57` frauds, `0.1004%`, `0.2875` days ≈ `6.9` hours)
   - **Test:** `56,746` rows (`74` frauds, `0.1304%`, `0.3190` days ≈ `7.7` hours)
3. **Leakage-safe preprocessing:** Drops raw `Time` (monotonic clock) and `Class` (label), leaving `29` input features (`V1`–`V28` + `Amount`). Fits `RobustScaler` on training normal rows only (`Amount` median `21.95`, IQR `71.34`).
4. **Semi-supervised novelty detection (`src/models.py`):** Excludes known fraud from training so the models learn only normal spending behavior. (Unlabeled training variants were also run to measure the benefit.)
5. **Validation tuning & threshold selection (`src/evaluate.py`):** Evaluates models using **PR-AUC, precision, recall, F1, false positives, and alerts/day** — never accuracy. Compares scaling options, hyperparameters, seeds, and three business thresholds (**A**, **B**, **C**).
6. **Freeze-before-test discipline:** Saves the chosen model (`LOF`), scaling rule, and threshold (`3.0403`) into `models/decision.json` **before** touching the test set once. Test results include **1,000 stratified bootstrap 95% confidence intervals**.
7. **Serving via FastAPI (`api/main.py`):** Loads `models/lof.joblib` and `models/decision.json` once at startup (plus a dummy warm-up scoring call so the first real request is fast), validates inputs strictly with Pydantic, reuses `src/` preprocessing/scoring directly, and returns `score`, `threshold`, `decision`, `model_name`, and `latency_ms`.
8. **Interactive Web Workbench (`frontend/`):** Lets users inspect transactions, run batch CSV checks with dynamic column mapping, triage flagged alerts in a local analyst queue, explore interactive charts, and check API health.

---

## 4. What Each Component Does

| Path | Role |
| :--- | :--- |
| `src/preprocess.py` | Data audit, exact-row deduplication, chronological 60/20/20 split, `RobustScaler` fitting, and inference feature transformation (`transform_transactions`). |
| `src/models.py` | Trains `IsolationForest` and `LocalOutlierFactor(novelty=True)`, scores with `-model.score_samples(X)`, saves/loads `.joblib` bundles, measures latency, and applies the threshold decision rule. |
| `src/evaluate.py` | Computes PR-AUC, best-F1 threshold, daily alert-budget threshold (~100/day scaled by time span), ≥80% recall threshold, confusion matrices, and 1,000-resample stratified bootstrap 95% CIs. |
| `notebooks/fraud_detection.ipynb` | Full reproducible v1 analysis: EDA, class imbalance, scaling comparison, IF and LOF tuning, 2D/3D PCA plots, PR curves, confusion matrices, threshold selection, and one-time test evaluation. |
| `notebooks/v2_supervised_baseline.ipynb` | Separate v2 research comparing `LogisticRegression` and `HistGradientBoostingClassifier` against v1 anomaly detectors on 3 expanding chronological folds (first 80% dev set only; v1 test untouched). |
| `api/main.py` | Production-style local FastAPI service exposing `GET /health`, `POST /score`, and `POST /score/batch` (1–1,000 rows) with strict validation (no `NaN`/infinity, `Amount >= 0`, no extra fields) and privacy-safe logging (request ID, decision, latency only — no transaction values logged). |
| `frontend/` | Responsive 10-page web workbench (Overview, Live Scorer, Batch Studio, Analyst Queue, Model Analytics, System Health, About, FAQ, Privacy Policy, Terms of Use) with Light/Dark mode, chart grid toggle, CSV progress bar, offline Chart.js, and static GitHub Pages support. |
| `scripts/benchmark.py` | Sends 1,000 sequential HTTP scoring requests after 50 warm-up calls to measure p50/p95/p99 latency and throughput. |
| `tests/` | 17 pytest tests covering score direction, metrics, no train/score overlap for LOF, API input validation, parity between API and `src/` scores, threshold edge cases, and `n_jobs` invariance. |
| `reports/` | Written technical reports (`performance_report.md`, `v2_supervised_baseline.md`), structured results (`phase4_results.json`), and exported charts (`figures/`, `v2_figures/`). |
| `Dockerfile` & `.dockerignore` | Non-root `python:3.14-slim` container definition with pinned `scikit-learn==1.10.0`; mounts `models/` at runtime instead of baking binaries into the image. *(Docker CLI is installed, though container build/run was not executed locally because the Docker daemon was stopped.)* |
| `.github/workflows/pages.yml` | Automatically deploys `frontend/` to GitHub Pages on pushes to `main`. |

---

## 5. Key Results Summary

### v1 Final Model: `LOF` (`novelty=True`, `n_neighbors=20`, 20,000 normal rows, `Amount`-only scaling)

Held-out chronological test set (`56,746` transactions, `74` frauds, `0.3190` days), evaluated **once** using frozen thresholds from `models/decision.json`:

| Model | Option | Threshold | Val PR-AUC | Test PR-AUC (95% CI) | Test Precision (95% CI) | Test Recall (95% CI) | Test F1 | FP / day | Alerts / day |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- | ---: | ---: | ---: |
| **LOF** | **A: Best F1 (Recommended)** | **3.0403** | **0.4271** | **0.3846** `[0.2917, 0.5096]` | **0.5278** `[0.4318, 0.6308]` | **0.5135** `[0.4054, 0.6216]` | **0.5205** | **106.6** | **225.7** |
| LOF | B: ~100/day (Fallback) | 3.3890 | 0.4271 | 0.3846 `[0.2917, 0.5096]` | 0.6250 `[0.5000, 0.7556]` | 0.4054 `[0.2973, 0.5135]` | 0.4918 | 56.4 | 150.5 |
| LOF | C: ≥80% recall | 1.7344 | 0.4271 | 0.3846 `[0.2917, 0.5096]` | 0.0344 `[0.0302, 0.0386]` | 0.7838 `[0.6892, 0.8652]` | 0.0658 | 5,110.4 | 5,292.2 |
| IsolationForest | A: Best F1 | 0.5567 | 0.0380 | 0.0735 `[0.0565, 0.0971]` | 0.1140 `[0.0825, 0.1418]` | 0.4189 `[0.2973, 0.5270]` | 0.1792 | 755.6 | 852.8 |
| IsolationForest | B: ~100/day | 0.7127 | 0.0380 | 0.0735 `[0.0565, 0.0971]` | 0.0000 `[0.0000, 0.0000]` | 0.0000 `[0.0000, 0.0000]` | 0.0000 | 59.6 | 59.6 |
| IsolationForest | C: ≥80% recall | 0.4352 | 0.0380 | 0.0735 `[0.0565, 0.0971]` | 0.0358 `[0.0317, 0.0396]` | 0.8243 `[0.7297, 0.9054]` | 0.0687 | 5,144.9 | 5,336.1 |

**Key v1 takeaways:**
- **Confusion matrix on test (`LOF`, Option A):** **`38` true positives** (frauds caught), **`34` false positives** (normal transactions flagged), **`36` false negatives** (missed frauds), and **`56,638` true negatives**.
- **LOF outperformed Isolation Forest sharply:** **5.2× higher test PR-AUC** (`0.3846` vs `0.0735`) and **11.2× higher validation PR-AUC** (`0.4271` vs `0.0380`).
- **Normal-only training mattered:** Excluding training frauds boosted Isolation Forest validation PR-AUC by `+21.6%` (`0.0313 → 0.0380`) and boosted LOF by **`9.4×`** (`0.0456 → 0.4271`).
- **Why only `Amount` was scaled:** Scaling `V1`–`V28` with `RobustScaler` equalized noisy low-variance PCA components with informative ones, dropping LOF validation PR-AUC from `0.4271` down to **`0.0857`**.
- **Why `contamination = 0.02` is unsuitable:** Assuming `2%` fraud is over `11×` higher than the true rate (`0.17%`). On Isolation Forest validation, `contamination = 0.02` generated **`1,408` false positives (`4,897`/day)** with only **`3.1%` precision**, and changing `contamination` never improves PR-AUC — it only shifts the cut-off. Our recommended equivalent contamination is **`0.00088`** (`0.088%`).
- **Speed & size:**
  - Model size: `LOF` = `7.78 MB`, `IF` = `4.39 MB`.
  - Direct single-row scoring (500 calls): `LOF` median `1.201 ms` / p95 `2.127 ms` vs `IF` median `6.099 ms` / p95 `7.258 ms`.
  - FastAPI HTTP benchmark (Apple M1, 8 logical cores, 1,000 requests with **one sequential client** after 50 warm-up calls): **p50 `7.684 ms`**, **p95 `11.629 ms`**, **p99 `16.431 ms`**, **`120.4 req/s`** (server-only p50 `4.616 ms`, p95 `7.607 ms`).

### v2 Research: Supervised Baseline vs Anomaly Detection
*(Run only on the first 80% dev set using 3 expanding chronological folds; v1 test set was never touched. Therefore, **v2 numbers are NOT directly comparable with v1 test results.**)*

| Model | Mean PR-AUC (3 folds) | PR-AUC Range |
| :--- | ---: | :--- |
| `HistGradientBoostingClassifier` | **0.7653** | `0.7373` – `0.7863` |
| `LogisticRegression` | **0.7570** | `0.6919` – `0.8067` |
| `RankAvg (LOF + IF)` | 0.3093 | `0.1361` – `0.5786` |
| `LOF (v1 settings)` | 0.2675 | `0.1068` – `0.4208` |
| `IsolationForest (v1 settings)` | 0.1522 | `0.0322` – `0.3570` |

- Across `242` evaluation frauds at the same `0.13%` flag rate, `HistGradientBoosting` caught **`98` frauds that `LOF_v1` missed**, while `LOF_v1` caught only **`2` frauds that `HistGradientBoosting` missed**.
- Even with just **`10%` of fraud labels (~25 frauds)**, `HistGradientBoosting` reached **`0.5555` PR-AUC**; with **`25%` (~61 frauds)**, it reached **`0.7290`** (`95%` of its full `100%` score).
- **Practical takeaway:** Use anomaly detection for **cold start** (when you have zero or very few confirmed fraud labels) and novel-attack research; switch to a **supervised model** as your primary detector as soon as ~50–60 reliable fraud labels are available.

---

## 6. How the Web App Works (Live Local vs GitHub Pages)

The web workbench supports two honest operating modes:

- **Local Full-Stack Mode** (`uvicorn api.main:app` + `python frontend/serve.py`):
  - Every slider edit, custom transaction, and `V1`–`V28` + `Amount` CSV batch calls the live FastAPI `LOF` model in real time.
  - System Health runs live `/health` latency pings and Pydantic validation tests.
- **Static GitHub Pages Demo Mode** (https://mayurkumar2068.github.io/realtime-fraud-anomaly-detection/):
  - GitHub Pages hosts static files only (no Python backend). The UI automatically detects this and displays a **`Static Demo · Precomputed LOF`** badge.
  - All 10 pages, interactive Chart.js graphs, Light/Dark mode, `Grid On/Off` toggle, and `localStorage` Analyst Queue work live.
  - **Watch Demo**, the 3 preset buttons (`Normal`, `Fraud`, `Borderline FP`), and the **25 validation samples** replay **real precomputed scores** saved from `models/lof.joblib` (never fake/invented numbers).
  - Any custom CSV uploaded without `V1`–`V28` can still be analyzed 100% in-browser using the clearly labeled **Generic Outlier Preview** (non-ML robust z-score).

---

## 7. Honest Limitations & Future Improvements

1. **Short 2-day dataset:** Weekly, monthly, and holiday spending patterns are unseen (`1.9999` days total).
2. **Few frauds in validation and test:** `57` validation frauds and `74` test frauds cause wide 95% confidence intervals (~±`10`–`11` percentage points).
3. **Anonymised PCA features (`V1`–`V28`):** Real production systems must compute interpretable features (merchant category, card velocity, geo-distance) and/or run their own PCA pipeline before calling the API.
4. **Labels used for filtering & tuning:** Even though LOF and Isolation Forest are unsupervised algorithms, `Class` labels were used to keep training rows normal-only and select hyperparameters/thresholds on validation.
5. **Fraud drift over time:** Even over 2 days, the fraud rate moved from `0.2009%` (`train`) to `0.1004%` (`val`) to `0.1304%` (`test`). Production requires score-percentile monitoring (`p99`, `p99.9`, `max`), analyst feedback loops, and periodic threshold recalibration.
6. **LOF duplicate-vector stability & grid boundary:**
   - After exact full-row deduplication, `train` still had `4,623` extra repeated `(V1..V28, Amount)` rows at different timestamps (largest group `77`, all normal), and `561` validation / `648` test rows (`0` frauds) share feature vectors with `train`.
   - Inside the saved 20,000-row LOF sample (`seed=42`), the largest duplicate group is `9` (`< n_neighbors=20`), so there are no extreme scores (`max = 4.5125` on val). Across 5 random 20k samples, val PR-AUC averaged **`0.4847 ± 0.0683`**.
   - In a 50,000-row sample, duplicate groups hit `21` copies, causing `k`-distance = `0.0` and exploding LOF scores to `~10¹⁰` (PR-AUC fell to `0.0291`). Future retraining must deduplicate feature-only vectors before fitting LOF.
   - `n_neighbors=20` was the lowest grid value tested (`[20, 50, 100, 200]`), so smaller values might perform better after feature deduplication.
7. **Security & deployment gaps:** No API authentication, API keys/mTLS, HTTPS gateway, or rate limiting is built into the local demo.

---

## 8. Quick Q&A (For Presentations, Viva & Interviews)

- **Why didn't you report accuracy?**  
  Because fraud is only `0.17%` of transactions. Predicting "always normal" gives `99.83%` naive correctness while catching zero fraud. We use PR-AUC, precision, recall, F1, false positives, and alerts/day instead.
- **Why split by `Time` instead of random `train_test_split`?**  
  In production, a model predicts *future* transactions from *past* history. Random splitting leaks future fraud patterns into training and inflates metrics.
- **Why is this called semi-supervised novelty detection?**  
  The algorithms themselves (LOF, Isolation Forest) are unsupervised, but we used the label once to train on **normal rows only**, teaching the model what normal behavior looks like so unseen fraud stands out.
- **Why not just tune `contamination`?**  
  In scikit-learn, `contamination` does not change how transactions are ranked or change PR-AUC at all — it only moves the cut-off threshold. Tuning the threshold explicitly on validation PR curves gives direct control over precision, recall, and analyst workload.
- **Why did you pick LOF over Isolation Forest?**  
  On validation and test, LOF delivered over **5× higher test PR-AUC**, **16.5× fewer validation false positives**, and **5× faster single-transaction scoring** (`1.20 ms` vs `6.10 ms` median direct call).
- **Would you deploy anomaly detection alone in a real bank?**  
  Only during cold start when very few fraud labels exist. As our v2 experiment showed, once even `~50`–`60` confirmed fraud labels exist, supervised models (`HistGradientBoosting`, `LogisticRegression`) perform far better and more stably across time.

---

## 9. How to Run Locally

```bash
# 1. Setup virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Place Kaggle/ULB creditcard.csv at data/creditcard.csv, then run tests
pytest -v

# 3. Start the FastAPI scoring server (terminal 1)
uvicorn api.main:app --host 127.0.0.1 --port 8000

# 4. Start the multi-page web workbench (terminal 2)
python frontend/serve.py
# Open http://127.0.0.1:8501

# 5. Optional: run the single-request latency benchmark
python scripts/benchmark.py --requests 1000 --warmup 50
```

For full technical details, see [README.md](README.md), [reports/performance_report.md](reports/performance_report.md), and [reports/v2_supervised_baseline.md](reports/v2_supervised_baseline.md).
