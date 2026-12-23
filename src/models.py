"""Model training, anomaly scoring, and artifact persistence helpers."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from src.preprocess import RANDOM_STATE


def sample_rows(
    X: np.ndarray,
    n_samples: int,
    random_state: int = RANDOM_STATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically sample rows without replacement; return (X_sample, indices)."""
    if n_samples <= 0 or n_samples > len(X):
        raise ValueError(f"n_samples must be in [1, {len(X)}], got {n_samples}.")
    rng = np.random.default_rng(random_state)
    indices = rng.choice(len(X), size=n_samples, replace=False)
    return X[indices], indices


def score_anomaly(model: Any, X: np.ndarray) -> tuple[np.ndarray, float]:
    """Return anomaly scores where higher = more suspicious, plus scoring time (s).

    scikit-learn anomaly detectors return *higher* values for normal points from
    `score_samples(X)`. Negating gives intuitive anomaly scores: higher = more suspicious.
    """
    t0 = time.perf_counter()
    scores = -model.score_samples(X)
    elapsed_s = time.perf_counter() - t0
    return scores.astype(np.float64, copy=False), elapsed_s


def train_isolation_forest(
    X_train: np.ndarray,
    n_estimators: int = 200,
    max_samples: int | str = 256,
    contamination: str | float = "auto",
    random_state: int = RANDOM_STATE,
    n_jobs: int = -1,
) -> tuple[IsolationForest, float]:
    """Fit an IsolationForest and return (fitted_model, fit_time_seconds)."""
    model = IsolationForest(
        n_estimators=n_estimators,
        max_samples=max_samples,
        contamination=contamination,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    t0 = time.perf_counter()
    model.fit(X_train)
    fit_time_s = time.perf_counter() - t0
    return model, fit_time_s


def train_lof(
    X_train: np.ndarray,
    n_neighbors: int = 50,
    contamination: str | float = "auto",
    n_jobs: int = -1,
) -> tuple[LocalOutlierFactor, float]:
    """Fit a LocalOutlierFactor with novelty=True and return (fitted_model, fit_time_s)."""
    model = LocalOutlierFactor(
        n_neighbors=n_neighbors,
        novelty=True,
        contamination=contamination,
        n_jobs=n_jobs,
    )
    t0 = time.perf_counter()
    model.fit(X_train)
    fit_time_s = time.perf_counter() - t0
    return model, fit_time_s


def measure_single_tx_latency_ms(
    model: Any,
    X: np.ndarray,
    n_calls: int = 500,
    random_state: int = RANDOM_STATE,
) -> dict[str, float]:
    """Measure median and p95 latency (ms) of single-row `-model.score_samples(x)` calls."""
    if n_calls <= 0:
        raise ValueError("n_calls must be positive.")
    rng = np.random.default_rng(random_state)
    row_indices = rng.choice(len(X), size=n_calls, replace=(n_calls > len(X)))

    # Small warm-up (not timed)
    _ = -model.score_samples(X[row_indices[0] : row_indices[0] + 1])

    latencies_ms = np.empty(n_calls, dtype=np.float64)
    for i, idx in enumerate(row_indices):
        row = X[idx : idx + 1]
        t0 = time.perf_counter()
        _ = -model.score_samples(row)
        latencies_ms[i] = (time.perf_counter() - t0) * 1000.0

    return {
        "median_ms": float(np.median(latencies_ms)),
        "p95_ms": float(np.percentile(latencies_ms, 95)),
        "mean_ms": float(np.mean(latencies_ms)),
        "n_calls": int(n_calls),
    }


def save_model_bundle(
    path: str | Path,
    model: Any,
    scaler: Any,
    feature_names: list[str],
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Persist a fitted model together with its scaler, feature list, and metadata."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "scaler": scaler,
        "feature_names": list(feature_names),
        "metadata": dict(metadata or {}),
    }
    joblib.dump(bundle, out_path)
    return out_path


def load_model_bundle(path: str | Path) -> dict[str, Any]:
    """Load a persisted model bundle created by `save_model_bundle`."""
    return joblib.load(Path(path))


def make_decision(score: float, threshold: float) -> str:
    """Map an anomaly score (higher = more suspicious) to a binary API decision."""
    return "review" if float(score) >= float(threshold) else "approve"
