# Credit Card Fraud Detection — Performance Report
*Case Study: SecurePay FinTech (Master Artificial Intelligence)*  
*Made by Omeshwari Sarne — Guru Govind Institute, Nasik*

## 1. Summary

**Recommendation:** Serve **Local Outlier Factor (`LOF`, `novelty=True`, `n_neighbors=20`, trained on 20,000 normal transactions with only `Amount` scaled)** locally using the frozen validation best-F1 threshold of **`3.0403`** (equivalent contamination **`0.00088`**, or **`0.088%`**).

On the held-out chronological test set (`56,746` transactions, `74` frauds, `0.3190` days), this model achieved **PR-AUC `0.3846` (95% CI `[0.2917, 0.5096]`)**, **precision `0.5278` (95% CI `[0.4318, 0.6308]`)**, **recall `0.5135` (95% CI `[0.4054, 0.6216]`)**, and **F1 `0.5205`**, with **`38` true positives**, **`34` false positives**, and **`36` missed frauds** (`106.6` false positives/day, `225.7` total alerts/day). It outperformed Isolation Forest by more than **5× in test PR-AUC** (`0.3846` vs `0.0735`) and **11× in validation PR-AUC** (`0.4271` vs `0.0380`). If fraud analyst capacity is strictly capped at `100` alerts/day, switch to the documented fallback threshold **Option B (`3.3890`)**, which raises test precision to **`0.6250`** and reduces false positives to **`56.4`/day** while catching **`30` of `74` frauds** (`0.4054` recall, `18` false positives, `44` missed frauds).

---

## 2. Data and Method

The dataset is the Kaggle/ULB Credit Card Fraud Detection dataset (`284,807` transactions, `31` columns: `Time`, PCA components `V1`–`V28`, `Amount`, and `Class`). It has **`0` missing values**, **`492` frauds (`0.1727%`)**, and spans **`1.9999` days** (`0` to `172,792` seconds).

![Class Imbalance: Normal vs Fraud](figures/class_imbalance.png)

To prevent data leakage and mimic production:
- **Deduplication first:** Removed **`1,081` exact duplicate rows** (`1,062` normal, `19` fraud), leaving **`283,726`** clean transactions.
- **Chronological 60/20/20 split by `Time` (no random shuffling):** Zero timestamp ties existed at either boundary.

| Split | Rows | Normal | Fraud | Fraud rate | Time range (s) | Span (days) |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| `train` | 170,235 | 169,893 | 342 | 0.2009% | 0 – 120,392 | 1.3934 |
| `val` | 56,745 | 56,688 | 57 | 0.1004% | 120,393 – 145,233 | 0.2875 |
| `test` | 56,746 | 56,672 | 74 | 0.1304% | 145,234 – 172,792 | 0.3190 |

- **Why equal row splits have unequal time spans:** Transaction traffic drops overnight, so `train` covers `1.3934` days while `val` covers `0.2875` days (~`6.9` hours) and `test` covers `0.3190` days (~`7.7` hours). Daily alert budgets were scaled by each split's actual time span.
- **Why training on normal rows only is semi-supervised novelty detection:** We use the label `Class` once to exclude known fraud from the training set, then fit unsupervised detectors (`IsolationForest` and `LocalOutlierFactor(novelty=True)`) on normal history alone. For comparison, we also tested truly unlabeled variants trained on all training rows without reading `Class`.
- **Leakage-safe preprocessing:** Excluded raw `Time` (monotonic clock) and `Class` from features (`29` features total: `V1`–`V28` + `Amount`). Fitted `RobustScaler` on training normal rows only (`Amount` median `21.95`, IQR `71.34`).
- **Evaluation metrics:** With `0.10%`–`0.20%` fraud, predicting "all normal" looks great on naive error rate (`99.83%`–`99.90%` correct) while catching **zero frauds**. This report never uses accuracy; all decisions use **PR-AUC, precision, recall, F1, false positives, and alerts/day**. Anomaly scores use `-model.score_samples(X)` so **higher = more suspicious**.
- **Freeze-before-test discipline:** All model tuning and threshold selection happened on **validation only**. The final model and all thresholds were frozen in `models/decision.json` before scoring the test set once.

---

## 3. Isolation Forest vs LOF (Validation Comparison)

| Model | Train rows | Val PR-AUC | Precision | Recall | F1 | FP | Fit (s) | Batch (ms / 1k) | Single med (ms) | Single p95 (ms) | Size (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `IF_full_170k` | 169,893 | 0.037992 | 0.0596 | 0.4211 | 0.1043 | 379 | 0.465* | **6.28** | 6.099 | 7.258 | **4.39** |
| `IF_20k_same` | 20,000 | 0.035137 | 0.0558 | 0.4035 | 0.0981 | 389 | **0.244** | 6.41 | 5.982 | 9.031 | — |
| **`LOF_20k_k20`** | **20,000** | **0.427118** | **0.5400** | **0.4737** | **0.5047** | **23** | 0.357 | 16.32 | **1.201** | **2.127** | 7.78 |

*\*`IF_full_170k` fit time was recorded in Phase 2 (`0.465s`); it was reloaded from disk in Phase 3.*

- **Detection quality:** LOF (`A_amount_only_scaled`, `n_neighbors=20`, normal-only) beats Isolation Forest by **11.2× in validation PR-AUC** (`0.4271` vs `0.0380`) and cuts false positives by **16.5×** (`23` vs `379`).
- **Normal-only vs unlabeled:** Excluding training frauds improved both models sharply — Isolation Forest PR-AUC rose from `0.0313` to `0.0380` (**+21.6%** relative), while LOF jumped from `0.0456` to `0.4271` (**9.4× higher**; just `41` frauds in the 20,000 unlabeled sample formed local fraud clusters).
- **Speed & model size:** Isolation Forest scores bulk batches faster (`6.28` vs `16.32` ms / 1k rows) and is smaller on disk (`4.39` vs `7.78` MB). However, for **single-transaction API calls** (500-call sequential benchmark), LOF is **5× faster** (`1.201` ms median / `2.127` ms p95 vs `6.099` ms / `7.258` ms) because a single row avoids `IsolationForest`'s 100-tree parallel dispatch overhead. In the FastAPI HTTP benchmark (`1,000` calls with **one sequential client** after warm-up), the local LOF service reached **`120.4 req/s`** (`7.684 ms` p50, `11.629 ms` p95).
- **Scaling insight:** Scaling `V1`–`V28` with `RobustScaler` dropped LOF validation PR-AUC from **`0.4271` to `0.0857`** (`5×` worse) because it equalized noisy low-variance PCA components with the most informative leading components.
- **Fraud overlap (57 validation frauds, best-F1 thresholds):** Caught by **both = `12`**, only **IF = `12`**, only **LOF = `15`**, missed by **both = `18`** (union caught: `39 / 57`).
- **Stability note:** Across 5 random seeds/samples, `IF_full_170k` (`n_estimators=100, max_samples=4096`) averaged **`0.0377 ± 0.0051`**, while `LOF_20k_k20` averaged **`0.4847 ± 0.0683`** (range `[0.4118, 0.5802]`).

---

## 4. Threshold Recommendation (Validation Only)

We compared three validation threshold options (`0.2875` days, so `100` alerts/day ≈ `29` alerts):
- **A (`A_best_f1`):** Maximizes validation F1.
- **B (`B_100_per_day`):** Targets ~`100` alerts/day.
- **C (`C_recall_80pct`):** Highest threshold catching at least `80%` of validation frauds.

| Model | Option | Threshold | Precision | Recall | F1 | TP | FP | Alerts / day | FP / day | Equivalent contamination |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IsolationForest | A (Best F1) | 0.5567 | 0.0596 | 0.4211 | 0.1043 | 24 | 379 | 1,401.7 | 1,318.3 | 0.00710 |
| IsolationForest | B (~100/day) | 0.7127 | 0.0000 | 0.0000 | 0.0000 | 0 | 29 | 100.9 | 100.9 | 0.00051 |
| IsolationForest | C (≥80% rec) | 0.4352 | 0.0222 | 0.8070 | 0.0432 | 46 | 2,027 | 7,210.4 | 7,050.4 | 0.03653 |
| **LOF** | **A (Best F1) ★** | **3.0403** | **0.5400** | **0.4737** | **0.5047** | **27** | **23** | **173.9** | **80.0** | **0.00088** |
| LOF | B (~100/day) | 3.3890 | 0.6207 | 0.3158 | 0.4186 | 18 | 11 | 100.9 | 38.3 | 0.00051 |
| LOF | C (≥80% rec) | 1.7344 | 0.0261 | 0.8070 | 0.0506 | 46 | 1,714 | 6,121.7 | 5,961.7 | 0.03102 |

**Why LOF Option A (`3.0403`, equivalent contamination `0.00088`)?**
- Option C produces **`6,122` alerts/day** (`5,962` false positives/day) — unusable for human review.
- Option B keeps alerts at `100.9`/day (`38.3` false positives/day), but misses `9` extra frauds compared to Option A (`18` vs `27` caught).
- **Option A** catches **50% more fraud** than Option B while keeping review workload manageable (`173.9` alerts/day, `80.0` false positives/day, more than half of alerts are real fraud). If a review team strictly cannot handle more than `100` alerts/day, Option B (`3.3890`) is the fallback.

![Validation PR Curves with Thresholds A, B, and C](figures/pr_curves_thresholds.png)

![LOF Precision, Recall, and F1 vs Threshold](figures/lof_metrics_vs_threshold.png)

---

## 5. Final Test Results (Single Evaluation, Frozen Thresholds)

The test set (`56,746` rows, `74` frauds, `0.1304%` fraud rate, `0.3190` days) was scored **once** using the frozen thresholds from `models/decision.json`. Confidence intervals use **1,000 stratified bootstrap resamples** (`random_state=42`).

| Model | Option | Threshold | Val PR-AUC | Test PR-AUC (95% CI) | Test Precision (95% CI) | Test Recall (95% CI) | Test F1 | Test TP / FP / FN / TN | Alerts / day | FP / day |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- | ---: | :--- | ---: | ---: |
| **LOF** | **A ★** | **3.0403** | 0.4271 | **0.3846** `[0.2917, 0.5096]` | **0.5278** `[0.4318, 0.6308]` | **0.5135** `[0.4054, 0.6216]` | **0.5205** | 38 / 34 / 36 / 56,638 | 225.7 | 106.6 |
| LOF | B | 3.3890 | 0.4271 | 0.3846 `[0.2917, 0.5096]` | 0.6250 `[0.5000, 0.7556]` | 0.4054 `[0.2973, 0.5135]` | 0.4918 | 30 / 18 / 44 / 56,654 | 150.5 | 56.4 |
| LOF | C | 1.7344 | 0.4271 | 0.3846 `[0.2917, 0.5096]` | 0.0344 `[0.0302, 0.0386]` | 0.7838 `[0.6892, 0.8652]` | 0.0658 | 58 / 1,630 / 16 / 55,042 | 5,292.2 | 5,110.4 |
| IF | A | 0.5567 | 0.0380 | 0.0735 `[0.0565, 0.0971]` | 0.1140 `[0.0825, 0.1418]` | 0.4189 `[0.2973, 0.5270]` | 0.1792 | 31 / 241 / 43 / 56,431 | 852.8 | 755.6 |
| IF | B | 0.7127 | 0.0380 | 0.0735 `[0.0565, 0.0971]` | 0.0000 `[0.0000, 0.0000]` | 0.0000 `[0.0000, 0.0000]` | 0.0000 | 0 / 19 / 74 / 56,653 | 59.6 | 59.6 |
| IF | C | 0.4352 | 0.0380 | 0.0735 `[0.0565, 0.0971]` | 0.0358 `[0.0317, 0.0396]` | 0.8243 `[0.7297, 0.9054]` | 0.0687 | 61 / 1,641 / 13 / 55,031 | 5,336.1 | 5,144.9 |

**Validation vs test check:**
- **LOF generalized reliably:** Validation PR-AUC (`0.4271`), precision (`0.5400`), and recall (`0.4737`) all sit comfortably inside their test 95% bootstrap confidence intervals. The median/90th/99th score percentiles barely moved (`[1.2035, 1.5061, 1.9605]` val vs `[1.1851, 1.4985, 1.9565]` test). Alerts/day increased (`173.9` → `225.7`) because the test window had both a slightly higher fraud rate (`0.1304%` vs `0.1004%`) and a slightly heavier upper tail (`99.9th` pct `3.2495` vs `2.9669`; max `15.8442` vs `4.5125`).
- **Isolation Forest improved on test (`0.0380` → `0.0735` PR-AUC):** Driven by the higher test fraud rate (`+30%` relative) and fewer high-scoring normal transactions (`99th` pct fell from `0.5339` to `0.5028`, cutting false positives from `379` to `241` at Option A). Even so, it remains **5.2× worse** than LOF in PR-AUC and caught **0 frauds** at Option B.

![Side-by-Side Test Confusion Matrices (Option A)](figures/test_confusion_matrices.png)

![Final Model Validation vs Test with 95% Bootstrap CIs](figures/val_vs_test_comparison.png)

---

## 6. Why `contamination = 0.02` Is Not Suitable Here

Setting `contamination = 0.02` assumes roughly **2% of transactions are fraud** — more than **11× higher** than the true dataset rate (`0.17%`) and **22.7× higher** than our recommended equivalent contamination (`0.00088`).

Our Phase 2 sweep on Isolation Forest (`validation`, `0.2875` days) proves the cost:
- `contamination = 0.020` flagged **`1,453` transactions** (`5,054` alerts/day), yielding **`1,408` false positives** (`4,897`/day), **`45` TPs**, **precision = `0.0310`**, **recall = `0.7895`**, **F1 = `0.0596`**.
- **97% of alerts are false alarms.** Even for LOF, flagging `2%` of transactions would send `~1,135` alerts in `6.9` hours (`~3,948`/day), close to Option C's `0.0310` rate where precision collapses to `0.0261`.
- Furthermore, `contamination` **never changes PR-AUC** (`0.037992` across all tested values `0.001`–`0.020` for Isolation Forest); it only shifts the cut-off. Choosing thresholds explicitly on validation PR curves avoids wasting analyst time on thousands of false positives.

---

## 7. Limitations

1. **Only 2 days of data:** The entire capture covers `1.9999` days, so weekly, monthly, and holiday spending cycles are completely unseen.
2. **Few frauds in validation and test:** Validation has only `57` frauds and test has `74`, producing wide 95% confidence intervals (roughly ±`10`–`11` percentage points on precision and recall).
3. **Anonymised PCA features:** `V1`–`V28` cannot be interpreted directly, making it harder to explain individual alerts to customers or analysts or engineer domain features (merchant category, card velocity, geo-distance).
4. **Labels used for tuning & semi-supervised filtering:** Although LOF and Isolation Forest are unsupervised algorithms, we used `Class` to keep training rows normal-only and to pick hyperparameters and thresholds on validation. Purely unlabeled performance is much lower.
5. **Changing fraud patterns:** Fraudsters adapt over time, and even within 2 days the fraud rate dropped from `0.2009%` (`train`) to `0.1004%` (`val`) and rose to `0.1304%` (`test`). A static threshold and static model will drift.
6. **LOF duplicate-vector stability & grid boundary (critical findings):**
   - **Feature-only duplicates (identical `V1`–`V28` and `Amount`, different `Time`):** Even after removing exact full-row duplicates, `train` (`170,235` rows) still contains **`4,623` extra duplicate rows** (`7,128` rows in repeated groups; `165,612` unique vectors; largest group = **`77`**) — and all `4,623` extra duplicates are normal rows (`train_normal`: `169,893` rows, `165,270` unique vectors).
   - **Inside the saved 20,000-row LOF fit sample (`seed=42`):** **`150` extra duplicate rows** (`239` rows in repeated groups; `19,850` unique vectors). The largest group is **`9`**, safely below **`n_neighbors=20`** (`0` groups `>= 20`), so the saved model produces **no extreme validation scores** (percentiles `[50, 95, 99, 99.9, max]` = **`[1.2035, 1.6412, 1.9605, 2.9669, 4.5125]`**; `0` rows `> 10`, `> 100`, or `> 1,000`).
   - **Shared across splits (same `V1`–`V28` and `Amount`, different `Time`):** **`561` validation rows** (`0` frauds) match a training feature vector (`115` match the 20k LOF sample, `0` frauds), and **`648` test rows** (`0` frauds) match a training feature vector (`103` match the 20k LOF sample, `0` frauds).
   - **Why 50k failed:** In the 50,000-row sample (`seed=42`), 3 duplicate clusters reached `>= 20` copies (`max = 21`), causing `k`-distance = `0.0` and exploding LOF scores to `~10¹⁰` (PR-AUC collapsed from `0.4271` to `0.0291`). Future retraining must deduplicate feature-only vectors before fitting LOF.
   - **Sample variance (Phase 3, 5 random 20k samples):** Mean validation PR-AUC was **`0.4847`** with std **`0.0683`** (`0.484733 ± 0.068327`, range `[0.4118, 0.5802]`).
   - **Lower grid bound:** **`n_neighbors=20` was the lowest value tested in the grid** (`[20, 50, 100, 200]`), so a smaller `n_neighbors` might perform better — though smaller `k` also increases sensitivity to repeated feature vectors.

---

## 8. Next Steps

1. **Production safeguard:** Deduplicate on feature columns `(V1..V28, Amount)` before fitting future LOF snapshots, test smaller `n_neighbors` values safely after deduplication, and monitor score percentiles (`p99`, `p99.9`, `max`) for tail explosions or drift.
2. **Ensembling & supervised baselines:** Because Isolation Forest caught `12` validation frauds that LOF missed (union `39 / 57`), test a lightweight rank-averaged ensemble alongside supervised baselines (e.g., logistic regression, LightGBM) once enough labeled history exists.
3. **Online features & monitoring:** On raw production data, add interpretable velocity/amount-ratio features, log every alert outcome from analysts, and schedule periodic recalibration of the alert threshold.
4. **Local API service (Phase 5):** Serve `models/lof.joblib` and the frozen threshold from `models/decision.json` locally behind FastAPI (`POST /score`) with input validation, startup warm-up, latency logging, and automated pytest checks.
