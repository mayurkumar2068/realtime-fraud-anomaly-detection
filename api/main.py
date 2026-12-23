"""FastAPI service for real-time credit card anomaly scoring.

Loads the frozen model bundle (`models/lof.joblib`) and threshold decision
(`models/decision.json`) once at startup via a lifespan handler, and reuses
`src.preprocess.transform_transactions` and `src.models.score_anomaly` so
API preprocessing and scoring always match training exactly.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.models import load_model_bundle, make_decision, score_anomaly
from src.preprocess import transform_transactions

logger = logging.getLogger("fraud_api")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DECISION_PATH = PROJECT_ROOT / "models" / "decision.json"


def _validate_finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError("Value must be finite (NaN and Infinity are not allowed).")
    return value


class TransactionRequest(BaseModel):
    """Strict schema for a single credit card transaction (V1-V28 + raw Amount)."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(..., ge=0.0, description="Raw transaction amount (>= 0)")

    @field_validator("*", mode="after")
    @classmethod
    def check_finite(cls, v: float) -> float:
        return _validate_finite(v)


class ScoreResponse(BaseModel):
    """Response payload for a single scored transaction."""

    score: float
    threshold: float
    decision: Literal["review", "approve"]
    model_name: str
    latency_ms: float


class BatchScoreRequest(BaseModel):
    """Strict schema for scoring 1 to 1,000 transactions in one call."""

    model_config = ConfigDict(extra="forbid")

    transactions: list[TransactionRequest] = Field(..., min_length=1, max_length=1000)


class BatchItemResult(BaseModel):
    """Per-transaction score result inside a batch response."""

    score: float
    threshold: float
    decision: Literal["review", "approve"]
    model_name: str


class BatchScoreResponse(BaseModel):
    """Response payload for batch scoring."""

    results: list[BatchItemResult]
    count: int
    latency_ms: float


class HealthResponse(BaseModel):
    """Health check response payload."""

    status: str
    model_name: str
    threshold: float


def load_artifacts(
    decision_path: Path | None = None,
    model_path_override: Path | None = None,
) -> dict[str, Any]:
    """Load decision.json and the referenced model bundle; fail clearly if missing."""
    dec_path = decision_path or Path(os.environ.get("DECISION_PATH", str(DEFAULT_DECISION_PATH)))
    if not dec_path.exists():
        raise FileNotFoundError(
            f"Decision file not found at {dec_path}. "
            "Run Phase 4 to generate models/decision.json before starting the API."
        )

    decision = json.loads(dec_path.read_text())
    model_path = model_path_override or Path(
        os.environ.get("MODEL_PATH", str(PROJECT_ROOT / decision["final_model_path"]))
    )
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model bundle not found at {model_path}. "
            "Run Phase 3 to generate models/lof.joblib (or mount models/) before starting the API."
        )

    bundle = load_model_bundle(model_path)
    model = bundle["model"]
    scoring_n_jobs = os.environ.get("SCORING_N_JOBS")
    if scoring_n_jobs is not None and hasattr(model, "n_jobs"):
        model.n_jobs = int(scoring_n_jobs)

    return {
        "model": model,
        "scaler": bundle["scaler"],
        "feature_names": list(bundle["feature_names"]),
        "scale_v_features": bool(bundle.get("metadata", {}).get("scale_v_features", False)),
        "model_name": str(decision["final_model"]),
        "threshold": float(decision["recommended_threshold"]),
        "decision_path": str(dec_path),
        "model_path": str(model_path),
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model artifacts once at server startup and run one warm-up scoring call."""
    artifacts = load_artifacts()
    app.state.artifacts = artifacts

    # Warm-up scoring call so the first real request avoids cold-start overhead
    dummy_row = {col: 0.0 for col in artifacts["feature_names"]}
    X_dummy = transform_transactions(
        rows=[dummy_row],
        scaler=artifacts["scaler"],
        feature_names=artifacts["feature_names"],
        scale_v_features=artifacts["scale_v_features"],
    )
    score_anomaly(artifacts["model"], X_dummy)

    logger.info(
        "startup model=%s threshold=%.6f warmup=done",
        artifacts["model_name"],
        artifacts["threshold"],
    )
    yield
    app.state.artifacts = None


app = FastAPI(
    title="Credit Card Fraud Anomaly Detection API",
    description="Scores credit card transactions using a frozen semi-supervised anomaly detector.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Return a clean 422 JSON response even when input contains NaN or Infinity."""
    sanitized_errors = []
    for err in exc.errors():
        sanitized_errors.append(
            {
                "type": err.get("type"),
                "loc": err.get("loc"),
                "msg": err.get("msg"),
            }
        )
    return JSONResponse(status_code=422, content={"detail": sanitized_errors})


def _get_artifacts() -> dict[str, Any]:
    artifacts = getattr(app.state, "artifacts", None)
    if artifacts is None:
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded.")
    return artifacts


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return service health, loaded model name, and frozen decision threshold."""
    artifacts = _get_artifacts()
    return HealthResponse(
        status="ok",
        model_name=artifacts["model_name"],
        threshold=artifacts["threshold"],
    )


@app.post("/score", response_model=ScoreResponse)
def score_single(tx: TransactionRequest) -> ScoreResponse:
    """Score one transaction (synchronous def because scoring is CPU-bound)."""
    request_id = str(uuid.uuid4())
    t0 = time.perf_counter()
    artifacts = _get_artifacts()

    X = transform_transactions(
        rows=[tx.model_dump()],
        scaler=artifacts["scaler"],
        feature_names=artifacts["feature_names"],
        scale_v_features=artifacts["scale_v_features"],
    )
    scores, _ = score_anomaly(artifacts["model"], X)
    score = float(scores[0])
    threshold = artifacts["threshold"]
    decision = make_decision(score, threshold)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    # Never log transaction feature values — only request ID, decision, and latency
    logger.info("request_id=%s decision=%s latency_ms=%.3f", request_id, decision, latency_ms)

    return ScoreResponse(
        score=score,
        threshold=threshold,
        decision=decision,
        model_name=artifacts["model_name"],
        latency_ms=latency_ms,
    )


@app.post("/score/batch", response_model=BatchScoreResponse)
def score_batch(payload: BatchScoreRequest) -> BatchScoreResponse:
    """Score 1 to 1,000 transactions in one call (synchronous def for CPU work)."""
    request_id = str(uuid.uuid4())
    t0 = time.perf_counter()
    artifacts = _get_artifacts()

    rows = [tx.model_dump() for tx in payload.transactions]
    X = transform_transactions(
        rows=rows,
        scaler=artifacts["scaler"],
        feature_names=artifacts["feature_names"],
        scale_v_features=artifacts["scale_v_features"],
    )
    scores, _ = score_anomaly(artifacts["model"], X)
    threshold = artifacts["threshold"]
    model_name = artifacts["model_name"]

    results: list[BatchItemResult] = []
    review_count = 0
    for s in scores:
        val = float(s)
        dec = make_decision(val, threshold)
        if dec == "review":
            review_count += 1
        results.append(
            BatchItemResult(
                score=val,
                threshold=threshold,
                decision=dec,
                model_name=model_name,
            )
        )

    latency_ms = (time.perf_counter() - t0) * 1000.0
    logger.info(
        "request_id=%s batch_count=%d decision=review:%d,approve:%d latency_ms=%.3f",
        request_id,
        len(results),
        review_count,
        len(results) - review_count,
        latency_ms,
    )

    return BatchScoreResponse(
        results=results,
        count=len(results),
        latency_ms=latency_ms,
    )
