# v2 Report: Supervised Baseline vs Anomaly Detection

> **Important Scope Note:** All experiments ran on the `v2-supervised-baseline` branch using **only the first 80% of deduplicated rows by `Time`** (v1 `train` + `val`, `226,980` rows, `399` frauds). **The v1 test set (last 20%) was never loaded into modeling or scored**, and **no v1 file, model, threshold, or result was modified**. Therefore, **v2 numbers are NOT directly comparable with v1 test results.** Accuracy is never used anywhere in this report.

---

## 1. Question & Headline Answer

**Question:** How much does using fraud labels improve detection compared with semi-supervised anomaly detection?

**Answer:** Using fraud labels improves detection **dramatically**. With **no hyperparameter tuning**, **`HistGradientBoostingClassifier`** reached **`0.7653` mean PR-AUC** (range `0.7373`–`0.7863`) and **`LogisticRegression`** reached **`0.7570`** (range `0.6919`–`0.8067`) across 3 expanding chronological folds — roughly **`2.9×` higher** than v1 **`LOF`** (`0.2675`, range `0.1068`–`0.4208`), **`5.0×` higher** than v1 **`IsolationForest`** (`0.1522`, range `0.0322`–`0.3570`), and **`2.5×` higher** than the **`LOF + IF` rank average** (`0.3093`, range `0.1361`–`0.5786`). Even with just **`10%` of training fraud labels (~25 frauds)**, `HistGradientBoostingClassifier` hit **`0.5555` PR-AUC** (more than double `LOF_v1`).

---

## 2. Experimental Setup (3 Expanding Time Folds)

We deduplicated exact full rows first, sorted stably by `Time`, kept only the first `80%` (`226,980` rows, `399` frauds, `0`–`145,233` s), and discarded the last `20%`. We split that development set into 4 equal chronological blocks (`B0`–`B3`, `56,745` rows each):

| Fold | Train blocks | Train raw rows | Feature-overlap rows removed | Train clean rows (frauds) | Eval block | Eval rows | Eval frauds | Eval fraud rate |
| ---: | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| 1 | `B0` | 56,745 | **923** (`0` fraud) | 55,822 (`157`) | `B1` | 56,745 | **79** | 0.1392% |
| 2 | `B0 + B1` | 113,490 | **1,463** (`0` fraud) | 112,027 (`236`) | `B2` | 56,745 | **106** | 0.1868% |
| 3 | `B0 + B1 + B2` | 170,235 | **342** (`0` fraud) | 169,893 (`342`) | `B3` | 56,745 | **57** | 0.1004% |

- Every evaluation block has **≥ 20 frauds** (`57`–`106`).
- Before fitting each fold, **every training row whose exact `(V1..V28, Amount)` also appeared in that fold's evaluation block was removed** (`923`, `1,463`, and `342` rows removed — all normal).
- `RobustScaler` on `Amount` was fit inside each fold's training set only (all training rows for supervised models; normal-only training rows for anomaly detectors). Raw `Time` was never used.
- *Boundary note:* `B0`/`B1` share timestamp `47,702`s and `B1`/`B2` share `73,272`s; `B2`/`B3` have `0` shared timestamps.

**Fixed model settings (no tuning, `random_state=42`):**
- `LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)`
- `HistGradientBoostingClassifier(class_weight="balanced", early_stopping=False, random_state=42)`
- `LOF_v1`: `LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=-1)` on `20,000` normal rows (`seed=42`)
- `IsolationForest_v1`: `IsolationForest(n_estimators=100, max_samples=4096, contamination="auto", n_jobs=-1)` on all fold normal rows (`seed=42`)
- `RankAvg_LOF_IF`: equal average of `LOF_v1` and `IsolationForest_v1` percentile ranks on each eval block

---

## 3. Results: PR-AUC & Fair `@0.13%` Flag-Rate Comparison

To compare every model fairly without tuning thresholds, we also report precision and recall when **each model flags the exact same `0.13%` of transactions** (`k = 74` alerts out of `56,745` rows per fold).

### Summary across 3 expanding folds

| Model | PR-AUC Mean | PR-AUC Range (`min`–`max`) | Mean Precision @ `0.13%` | Mean Recall @ `0.13%` |
| :--- | ---: | :--- | ---: | ---: |
| **`HistGradientBoosting`** | **0.7653** | `0.7373` – `0.7863` | **0.7658** | **0.7169** |
| **`LogisticRegression`** | **0.7570** | `0.6919` – `0.8067` | 0.7432 | 0.6969 |
| `RankAvg_LOF_IF` | 0.3093 | `0.1361` – `0.5786` | 0.4324 | 0.3628 |
| `LOF_v1` | 0.2675 | `0.1068` – `0.4208` | 0.3333 | 0.3552 |
| `IsolationForest_v1` | 0.1522 | `0.0322` – `0.3570` | 0.2027 | 0.1544 |

### Per-fold breakdown (`k = 74` alerts per fold)

| Fold (Eval frauds) | Model | PR-AUC | Precision @ `0.13%` | Recall @ `0.13%` | TP | FP | FN |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Fold 1 (`79`)** | `HistGradientBoosting` | **0.7722** | **0.7973** | **0.7468** | 59 | 15 | 20 |
| Fold 1 (`79`) | `LogisticRegression` | 0.6919 | 0.7432 | 0.6962 | 55 | 19 | 24 |
| Fold 1 (`79`) | `LOF_v1` | 0.2749 | 0.4865 | 0.4557 | 36 | 38 | 43 |
| Fold 1 (`79`) | `IsolationForest_v1` | 0.0674 | 0.1622 | 0.1519 | 12 | 62 | 67 |
| Fold 1 (`79`) | `RankAvg_LOF_IF` | 0.2133 | 0.3243 | 0.3038 | 24 | 50 | 55 |
| **Fold 2 (`106`)** | `LogisticRegression` | **0.8067** | 0.8919 | 0.6226 | 66 | 8 | 40 |
| Fold 2 (`106`) | `HistGradientBoosting` | 0.7863 | **0.9054** | **0.6321** | 67 | 7 | 39 |
| Fold 2 (`106`) | `RankAvg_LOF_IF` | 0.5786 | 0.7973 | 0.5566 | 59 | 15 | 47 |
| Fold 2 (`106`) | `IsolationForest_v1` | 0.3570 | 0.4459 | 0.3113 | 33 | 41 | 73 |
| Fold 2 (`106`) | `LOF_v1` | 0.1068 | 0.0946 | 0.0660 | 7 | 67 | 99 |
| **Fold 3 (`57`)** | `LogisticRegression` | **0.7723** | **0.5946** | **0.7719** | 44 | 30 | 13 |
| Fold 3 (`57`) | `HistGradientBoosting` | 0.7373 | **0.5946** | **0.7719** | 44 | 30 | 13 |
| Fold 3 (`57`) | `LOF_v1` | 0.4208 | 0.4189 | 0.5439 | 31 | 43 | 26 |
| Fold 3 (`57`) | `RankAvg_LOF_IF` | 0.1361 | 0.1757 | 0.2281 | 13 | 61 | 44 |
| Fold 3 (`57`) | `IsolationForest_v1` | 0.0322 | 0.0000 | 0.0000 | 0 | 74 | 57 |

*Notable anomaly-detector finding:* Individual anomaly detectors swung wildly between time blocks — in Fold 2, `LOF_v1` collapsed (`0.1068`) while `IsolationForest_v1` jumped (`0.3570`) and their rank average surged to **`0.5786`** (`59/106` caught). In Fold 3, the roles completely reversed (`LOF_v1 = 0.4208`, `IsolationForest_v1 = 0.0322`).

![v2 Comparison Charts](v2_figures/v2_comparison.png)

---

## 4. Fraud Overlap at `0.13%` Flag Rate (Supervised vs `LOF_v1`)

| Fold (Eval frauds) | Comparison | Caught by both | Supervised only | LOF only | Missed by both |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Fold 1 (`79`) | `HistGradientBoosting` vs `LOF_v1` | 36 | **23** | 0 | 20 |
| Fold 2 (`106`) | `HistGradientBoosting` vs `LOF_v1` | 6 | **61** | 1 | 38 |
| Fold 3 (`57`) | `HistGradientBoosting` vs `LOF_v1` | 30 | **14** | 1 | 12 |
| **Total (`242`)** | **`HistGradientBoosting` vs `LOF_v1`** | **72** | **98** | **2** | **70** |
| Fold 1 (`79`) | `LogisticRegression` vs `LOF_v1` | 34 | **21** | 2 | 22 |
| Fold 2 (`106`) | `LogisticRegression` vs `LOF_v1` | 7 | **59** | 0 | 40 |
| Fold 3 (`57`) | `LogisticRegression` vs `LOF_v1` | 31 | **13** | 0 | 13 |
| **Total (`242`)** | **`LogisticRegression` vs `LOF_v1`** | **72** | **93** | **2** | **75** |

Across all `242` evaluation frauds, `HistGradientBoosting` caught **`98` frauds that `LOF_v1` missed**, while `LOF_v1` caught only **`2` frauds that `HistGradientBoosting` missed**.

---

## 5. Label Scarcity (10%, 25%, 50%, 100% of Training Fraud Labels)

To simulate early fraud operations with limited labeled history, we kept all normal training rows and subsampled only `10%`, `25%`, `50%`, or `100%` of each fold's training fraud rows (`random_state=42`; hidden frauds were dropped rather than mislabeled as normal).

| Model | % Fraud labels | Avg train frauds | PR-AUC Mean | PR-AUC Range | Mean P @ `0.13%` | Mean R @ `0.13%` |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: |
| `HistGradientBoosting` | **10%** | 24.7 | **0.5555** | `0.4264` – `0.6599` | 0.6081 | 0.5627 |
| `HistGradientBoosting` | **25%** | 61.3 | **0.7290** | `0.6902` – `0.7693` | 0.7342 | 0.6809 |
| `HistGradientBoosting` | **50%** | 122.3 | 0.7433 | `0.7262` – `0.7520` | 0.7477 | 0.6979 |
| `HistGradientBoosting` | **100%** | 245.0 | **0.7653** | `0.7373` – `0.7863` | 0.7658 | 0.7169 |
| `LogisticRegression` | **10%** | 24.7 | 0.4847 | `0.1268` – `0.7260` | 0.5270 | 0.4987 |
| `LogisticRegression` | **25%** | 61.3 | 0.7236 | `0.6778` – `0.7673` | 0.7387 | 0.6889 |
| `LogisticRegression` | **50%** | 122.3 | 0.7219 | `0.6306` – `0.7728` | 0.7297 | 0.6826 |
| `LogisticRegression` | **100%** | 245.0 | 0.7570 | `0.6919` – `0.8067` | 0.7432 | 0.6969 |

- Just **`~25` labeled frauds (`10%`)** already put `HistGradientBoosting` **`2.1×` ahead** of `LOF_v1` (`0.5555` vs `0.2675`). Note `LogisticRegression` is unstable at 10% labels (range `0.1268`–`0.7260`).
- At **`~61` labeled frauds (`25%`)**, both supervised models already reach **`95%` of their full `100%` PR-AUC** (`0.7290` / `0.7653` for HGB; `0.7236` / `0.7570` for LR).

---

## 6. Conclusion: Supervised vs Anomaly Detection vs Both

- **Use supervised models** as your primary detector as soon as you have even **`~50`–`60` reliable fraud labels**. They deliver dramatically higher precision and recall and stay far more stable across time (`HGB` range `0.7373`–`0.7863` vs `LOF` `0.1068`–`0.4208`).
- **Use anomaly detection** primarily during **cold start** (zero or `< 20` confirmed fraud labels) or as a **research tool** for surfacing unusual behavior before labels arrive. If using anomaly detection, **combine complementary detectors** (e.g., `LOF + IsolationForest` rank average outperformed both individually on average here).
- **Use both together (defense-in-depth)** only when you care about catching brand-new, unseen fraud modes that supervised training has never seen. On this 2-day dataset, `LOF_v1` added only **`2` unique frauds** across `242` total frauds on top of `HistGradientBoosting` at a `0.13%` flag rate — a small gain, though potentially valuable against novel attacks over longer timelines.
