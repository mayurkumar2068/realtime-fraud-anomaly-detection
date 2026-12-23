"""Pytest unit tests for Phase 2 scoring direction and evaluation metrics."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluate import (
    compute_pr_auc,
    evaluate_at_threshold,
    find_best_f1_threshold,
    timing_ms_per_1k,
)
from src.models import score_anomaly, train_isolation_forest


def test_score_anomaly_higher_means_more_suspicious() -> None:
    """Outliers far from the normal cluster must receive higher anomaly scores."""
    rng = np.random.default_rng(42)
    X_normal = rng.normal(loc=0.0, scale=1.0, size=(300, 4))
    X_outliers = np.array(
        [
            [12.0, -11.0, 10.0, -12.0],
            [15.0, 14.0, -13.0, 11.0],
            [-14.0, 12.0, 13.0, -15.0],
        ]
    )

    model, fit_time = train_isolation_forest(
        X_normal, n_estimators=100, max_samples=256, random_state=42, n_jobs=1
    )
    normal_scores, score_time = score_anomaly(model, X_normal)
    outlier_scores, _ = score_anomaly(model, X_outliers)

    assert fit_time >= 0.0
    assert score_time >= 0.0
    assert normal_scores.shape == (300,)
    assert outlier_scores.shape == (3,)
    # Confirm exact negation of scikit-learn's score_samples
    np.testing.assert_allclose(outlier_scores, -model.score_samples(X_outliers))
    # Clear outliers must score strictly higher than typical normal points
    assert outlier_scores.min() > np.median(normal_scores)
    assert outlier_scores.mean() > np.percentile(normal_scores, 95)


def test_compute_pr_auc_and_metrics_exact_values() -> None:
    """Verify PR-AUC, precision, recall, F1, false positives, and confusion matrix."""
    y_true = np.array([0, 0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.7, 0.3, 0.9, 0.6])

    # Threshold 0.65 flags indices [2 (neg), 4 (pos)] -> TP=1, FP=1, FN=1, TN=3
    res = evaluate_at_threshold(y_true, scores, threshold=0.65)
    assert res["tp"] == 1
    assert res["fp"] == 1
    assert res["fn"] == 1
    assert res["tn"] == 3
    assert res["predicted_positives"] == 2
    assert res["precision"] == pytest.approx(0.5)
    assert res["recall"] == pytest.approx(0.5)
    assert res["f1"] == pytest.approx(0.5)
    assert res["confusion_matrix"].tolist() == [[3, 1], [1, 1]]
    assert "accuracy" not in res

    # PR-AUC for perfect ranking should be 1.0
    perfect_scores = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.9])
    assert compute_pr_auc(y_true, perfect_scores) == pytest.approx(1.0)


def test_find_best_f1_threshold_recovers_optimal_cut() -> None:
    """Best-F1 threshold should cleanly separate separable classes."""
    y_true = np.array([0, 0, 0, 0, 0, 1, 1])
    scores = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.85, 0.95])

    best = find_best_f1_threshold(y_true, scores)
    assert best["f1"] == pytest.approx(1.0)
    assert best["precision"] == pytest.approx(1.0)
    assert best["recall"] == pytest.approx(1.0)
    assert 0.4 < best["threshold"] <= 0.85


def test_timing_ms_per_1k() -> None:
    """Verify unit conversion from seconds to ms per 1,000 rows."""
    assert timing_ms_per_1k(0.5, 5000) == pytest.approx(100.0)
    with pytest.raises(ValueError):
        timing_ms_per_1k(0.1, 0)
