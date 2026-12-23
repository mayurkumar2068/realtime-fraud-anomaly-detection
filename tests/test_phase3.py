"""Pytest unit tests for Phase 3 LOF scoring direction and zero fit/score overlap."""

from __future__ import annotations

import numpy as np
import pytest

from src.models import sample_rows, score_anomaly, train_lof


def test_lof_score_anomaly_higher_means_more_suspicious() -> None:
    """Outliers far from the normal cluster must get higher LOF anomaly scores."""
    rng = np.random.default_rng(42)
    X_fit = rng.normal(loc=0.0, scale=1.0, size=(400, 5))
    X_eval_normal = rng.normal(loc=0.0, scale=1.0, size=(100, 5))
    X_eval_outliers = np.array(
        [
            [8.0, -7.0, 9.0, -8.0, 7.0],
            [10.0, 9.0, -10.0, 8.0, -9.0],
            [-9.0, 10.0, 8.0, -7.0, 10.0],
        ]
    )

    model, fit_time = train_lof(X_fit, n_neighbors=20, n_jobs=1)
    assert model.novelty is True
    assert fit_time >= 0.0

    normal_scores, score_time = score_anomaly(model, X_eval_normal)
    outlier_scores, _ = score_anomaly(model, X_eval_outliers)

    assert score_time >= 0.0
    assert normal_scores.shape == (100,)
    assert outlier_scores.shape == (3,)
    # Confirm exact negation of scikit-learn's score_samples
    np.testing.assert_allclose(outlier_scores, -model.score_samples(X_eval_outliers))
    # Clear outliers must score strictly higher than normal points
    assert outlier_scores.min() > np.percentile(normal_scores, 95)


def test_no_overlap_between_lof_fitted_and_scored_rows() -> None:
    """Ensure sampled training rows and validation/scored rows are strictly disjoint."""
    rng = np.random.default_rng(123)
    # Give every row a unique integer ID in column 0 to verify exact disjointness
    n_total = 1000
    all_ids = np.arange(n_total, dtype=np.float64)
    X_all = np.column_stack([all_ids, rng.normal(size=(n_total, 4))])

    # Chronological split: first 600 train, next 200 val
    X_train, X_val = X_all[:600], X_all[600:800]
    X_fit, fit_idx = sample_rows(X_train, n_samples=200, random_state=42)

    fit_ids = set(X_fit[:, 0].astype(int).tolist())
    val_ids = set(X_val[:, 0].astype(int).tolist())

    assert len(fit_idx) == 200
    assert len(set(fit_idx.tolist())) == 200  # no duplicate samples
    assert fit_ids.isdisjoint(val_ids)


def test_sample_rows_bounds_validation() -> None:
    """sample_rows must reject invalid sample sizes."""
    X = np.zeros((10, 3))
    with pytest.raises(ValueError):
        sample_rows(X, n_samples=0)
    with pytest.raises(ValueError):
        sample_rows(X, n_samples=11)
