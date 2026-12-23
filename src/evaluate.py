"""Leakage-safe anomaly detection evaluation metrics (never accuracy)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
)


def compute_pr_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Compute Average Precision (PR-AUC) where higher score = more suspicious."""
    return float(average_precision_score(y_true, scores))


def find_best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    """Find the threshold maximizing F1 on the precision-recall curve.

    Note: `scores >= threshold` flags a transaction as fraud (positive class 1).
    """
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    # `precision` and `recall` have length len(thresholds) + 1; the last point is a sentinel.
    prec_t = precision[:-1]
    rec_t = recall[:-1]
    denom = prec_t + rec_t
    f1_t = np.divide(
        2.0 * prec_t * rec_t,
        denom,
        out=np.zeros_like(denom, dtype=np.float64),
        where=denom > 0,
    )

    best_idx = int(np.argmax(f1_t))
    return {
        "threshold": float(thresholds[best_idx]),
        "precision": float(prec_t[best_idx]),
        "recall": float(rec_t[best_idx]),
        "f1": float(f1_t[best_idx]),
    }


def evaluate_at_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Evaluate predictions (`scores >= threshold`) using fraud-appropriate metrics.

    Accuracy is intentionally omitted because it is misleading under ~0.17% prevalence.
    """
    y_arr = np.asarray(y_true, dtype=np.int64)
    s_arr = np.asarray(scores, dtype=np.float64)
    y_pred = (s_arr >= threshold).astype(np.int64)

    cm = confusion_matrix(y_arr, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    pr_auc = compute_pr_auc(y_arr, s_arr)

    return {
        "pr_auc": pr_auc,
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "predicted_positives": tp + fp,
        "alert_rate": float((tp + fp) / len(y_arr)) if len(y_arr) > 0 else 0.0,
        "confusion_matrix": cm,
    }


def timing_ms_per_1k(elapsed_seconds: float, n_rows: int) -> float:
    """Convert total scoring seconds into milliseconds per 1,000 rows."""
    if n_rows <= 0:
        raise ValueError("n_rows must be positive.")
    return float((elapsed_seconds * 1000.0) * (1000.0 / n_rows))


def find_alert_budget_threshold(
    scores: np.ndarray,
    time_span_days: float,
    alerts_per_day: float = 100.0,
) -> float:
    """Return the threshold producing approximately `alerts_per_day * time_span_days` alerts."""
    if time_span_days <= 0:
        raise ValueError("time_span_days must be positive.")
    s_arr = np.asarray(scores, dtype=np.float64)
    target_alerts = int(round(alerts_per_day * time_span_days))
    target_alerts = max(1, min(len(s_arr), target_alerts))
    sorted_desc = np.sort(s_arr)[::-1]
    return float(sorted_desc[target_alerts - 1])


def find_min_recall_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    min_recall: float = 0.80,
) -> float:
    """Return the highest threshold whose recall is at least `min_recall`."""
    if not (0.0 < min_recall <= 1.0):
        raise ValueError("min_recall must be in (0, 1].")
    _, recall, thresholds = precision_recall_curve(y_true, scores)
    rec_t = recall[:-1]
    valid_idx = np.where(rec_t >= min_recall)[0]
    if len(valid_idx) == 0:
        return float(np.min(scores))
    # Highest threshold achieving recall >= min_recall
    return float(np.max(thresholds[valid_idx]))


def stratified_bootstrap_ci(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    random_state: int = 42,
) -> dict[str, tuple[float, float]]:
    """Compute stratified bootstrap CIs for PR-AUC, precision, and recall."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    s_arr = np.asarray(scores, dtype=np.float64)
    pos_idx = np.where(y_arr == 1)[0]
    neg_idx = np.where(y_arr == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Both positive and negative classes are required for stratified bootstrap.")

    rng = np.random.default_rng(random_state)
    pr_aucs = np.empty(n_resamples, dtype=np.float64)
    precisions = np.empty(n_resamples, dtype=np.float64)
    recalls = np.empty(n_resamples, dtype=np.float64)

    for i in range(n_resamples):
        b_pos = rng.choice(pos_idx, size=n_pos, replace=True)
        b_neg = rng.choice(neg_idx, size=n_neg, replace=True)
        idx = np.concatenate([b_pos, b_neg])
        yb = y_arr[idx]
        sb = s_arr[idx]
        pb = sb >= threshold

        pr_aucs[i] = average_precision_score(yb, sb)
        tp = int((pb & (yb == 1)).sum())
        fp = int((pb & (yb == 0)).sum())
        precisions[i] = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recalls[i] = tp / n_pos

    alpha = 1.0 - confidence
    lo_q, hi_q = 100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)
    return {
        "pr_auc": (float(np.percentile(pr_aucs, lo_q)), float(np.percentile(pr_aucs, hi_q))),
        "precision": (float(np.percentile(precisions, lo_q)), float(np.percentile(precisions, hi_q))),
        "recall": (float(np.percentile(recalls, lo_q)), float(np.percentile(recalls, hi_q))),
    }


def summarize_at_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    time_span_days: float,
    label: str = "",
) -> dict[str, Any]:
    """Evaluate a threshold and include daily alert rates and equivalent contamination."""
    ev = evaluate_at_threshold(y_true, scores, threshold)
    ev["label"] = label
    ev["alerts_per_day"] = float(ev["predicted_positives"] / time_span_days)
    ev["fp_per_day"] = float(ev["fp"] / time_span_days)
    ev["equivalent_contamination"] = float(ev["alert_rate"])
    return ev
