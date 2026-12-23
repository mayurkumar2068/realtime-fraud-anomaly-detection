"""Pytest unit tests for Phase 4 threshold selection and stratified bootstrap CIs."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluate import (
    find_alert_budget_threshold,
    find_min_recall_threshold,
    stratified_bootstrap_ci,
    summarize_at_threshold,
)


def test_find_alert_budget_threshold_scales_with_days() -> None:
    """Alert budget threshold must scale target count by split time span."""
    scores = np.arange(1, 101, dtype=np.float64)
    # 0.2 days * 100 alerts/day = 20 alerts -> scores >= 81.0
    thr = find_alert_budget_threshold(scores, time_span_days=0.2, alerts_per_day=100.0)
    assert thr == pytest.approx(81.0)
    assert int((scores >= thr).sum()) == 20


def test_find_min_recall_threshold_returns_highest_valid_cut() -> None:
    """Must pick the highest threshold that still catches at least 80% of positives."""
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.55, 0.5, 0.6, 0.7, 0.8, 0.9])
    thr = find_min_recall_threshold(y_true, scores, min_recall=0.80)
    # Catching 4/5 frauds requires threshold <= 0.6
    assert thr == pytest.approx(0.6)
    recall = float(((scores >= thr) & (y_true == 1)).sum() / y_true.sum())
    assert recall >= 0.80


def test_stratified_bootstrap_ci_bounds_and_determinism() -> None:
    """Bootstrap CIs must be deterministic, ordered, and within [0, 1]."""
    y_true = np.array([0] * 90 + [1] * 10)
    rng = np.random.default_rng(7)
    scores = np.concatenate([rng.normal(0.2, 0.1, 90), rng.normal(0.7, 0.15, 10)])
    ci1 = stratified_bootstrap_ci(y_true, scores, threshold=0.5, n_resamples=200, random_state=42)
    ci2 = stratified_bootstrap_ci(y_true, scores, threshold=0.5, n_resamples=200, random_state=42)
    for key in ("pr_auc", "precision", "recall"):
        lo, hi = ci1[key]
        assert 0.0 <= lo <= hi <= 1.0
        assert ci1[key] == ci2[key]


def test_summarize_at_threshold_reports_daily_rates_and_no_accuracy() -> None:
    """Summary must include alerts/day, fp/day, equivalent contamination, never accuracy."""
    y_true = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9, 0.3])
    s = summarize_at_threshold(y_true, scores, threshold=0.75, time_span_days=0.5, label="B")
    assert s["predicted_positives"] == 2
    assert s["alerts_per_day"] == pytest.approx(4.0)
    assert s["fp_per_day"] == pytest.approx(2.0)
    assert s["equivalent_contamination"] == pytest.approx(0.4)
    assert "accuracy" not in s
