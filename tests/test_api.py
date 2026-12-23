"""Pytest tests for the FastAPI fraud scoring service and parity with src/."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.main import app, load_artifacts
from src.models import load_model_bundle, make_decision, score_anomaly
from src.preprocess import (
    FEATURE_COLUMNS,
    load_raw_data,
    remove_duplicates_and_split,
    scale_split_features,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"
DECISION_PATH = PROJECT_ROOT / "models" / "decision.json"
LOF_PATH = PROJECT_ROOT / "models" / "lof.joblib"

HAS_MODELS = DECISION_PATH.exists() and LOF_PATH.exists()
HAS_DATA_AND_MODELS = DATA_PATH.exists() and HAS_MODELS

SAMPLE_TX = {col: 0.0 for col in FEATURE_COLUMNS}
SAMPLE_TX["Amount"] = 42.50


@pytest.mark.skipif(not HAS_MODELS, reason="Saved models or decision.json missing.")
def test_health_and_valid_score_and_no_feature_logging(caplog: pytest.LogCaptureFixture) -> None:
    """Health endpoint and valid single score succeed without logging feature values."""
    secret_amount = 1234.5678
    tx = dict(SAMPLE_TX, Amount=secret_amount)

    with caplog.at_level(logging.INFO, logger="fraud_api"):
        with TestClient(app) as client:
            h = client.get("/health")
            assert h.status_code == 200
            hb = h.json()
            assert hb["status"] == "ok"
            assert hb["model_name"] == "LOF"
            assert hb["threshold"] > 0

            r = client.post("/score", json=tx)
            assert r.status_code == 200
            body = r.json()
            assert set(body.keys()) == {"score", "threshold", "decision", "model_name", "latency_ms"}
            assert body["decision"] in {"review", "approve"}
            assert body["model_name"] == hb["model_name"]
            assert body["threshold"] == pytest.approx(hb["threshold"])
            assert body["latency_ms"] >= 0.0

    # Ensure raw transaction values never appear in logs
    log_text = " ".join(rec.getMessage() for rec in caplog.records)
    assert str(secret_amount) not in log_text
    assert "request_id=" in log_text
    assert "decision=" in log_text
    assert "latency_ms=" in log_text


@pytest.mark.skipif(not HAS_MODELS, reason="Saved models or decision.json missing.")
def test_validation_errors_missing_negative_nan_inf_unknown_batch() -> None:
    """Strict Pydantic validation rejects malformed, unsafe, or oversized payloads."""
    with TestClient(app) as client:
        # Missing field
        missing_tx = dict(SAMPLE_TX)
        missing_tx.pop("V14")
        assert client.post("/score", json=missing_tx).status_code == 422

        # Negative Amount
        neg_tx = dict(SAMPLE_TX, Amount=-0.01)
        assert client.post("/score", json=neg_tx).status_code == 422

        # NaN and Infinity via raw JSON text
        nan_payload = json.dumps(SAMPLE_TX).replace("42.5", "NaN")
        assert (
            client.post("/score", content=nan_payload, headers={"content-type": "application/json"}).status_code
            == 422
        )
        inf_payload = json.dumps(SAMPLE_TX).replace("42.5", "Infinity")
        assert (
            client.post("/score", content=inf_payload, headers={"content-type": "application/json"}).status_code
            == 422
        )

        # Unknown extra field
        extra_tx = dict(SAMPLE_TX, unexpected_field=1.0)
        assert client.post("/score", json=extra_tx).status_code == 422

        # Empty batch
        assert client.post("/score/batch", json={"transactions": []}).status_code == 422

        # Batch over 1,000 limit
        assert client.post("/score/batch", json={"transactions": [SAMPLE_TX] * 1001}).status_code == 422


def test_decision_boundary_review_vs_approve() -> None:
    """Score >= threshold must return 'review'; strictly below returns 'approve'."""
    thr = 3.040342
    assert make_decision(thr, thr) == "review"
    assert make_decision(thr + 0.0001, thr) == "review"
    assert make_decision(thr - 0.0001, thr) == "approve"


def test_missing_artifact_files_fail_clearly(tmp_path: Path) -> None:
    """Missing decision.json or model bundle must raise FileNotFoundError clearly."""
    with pytest.raises(FileNotFoundError, match="Decision file not found"):
        load_artifacts(decision_path=tmp_path / "missing_decision.json")

    fake_decision = tmp_path / "decision.json"
    fake_decision.write_text(
        json.dumps(
            {
                "final_model": "LOF",
                "final_model_path": "models/does_not_exist.joblib",
                "recommended_threshold": 3.0,
            }
        )
    )
    with pytest.raises(FileNotFoundError, match="Model bundle not found"):
        load_artifacts(decision_path=fake_decision, model_path_override=tmp_path / "missing.joblib")


@pytest.mark.skipif(not HAS_DATA_AND_MODELS, reason="Dataset or saved models missing.")
def test_api_scores_match_src_scores_on_20_val_rows() -> None:
    """API /score and /score/batch must match direct src/ scoring on 20 validation rows."""
    raw_df = load_raw_data(DATA_PATH)
    split = remove_duplicates_and_split(raw_df, train_frac=0.60, val_frac=0.20)
    data = scale_split_features(split, scale_v_features=False, fit_on_normal_only=True)

    bundle = load_model_bundle(LOF_PATH)
    expected_scores, _ = score_anomaly(bundle["model"], data.X_val[:20])

    # Build raw JSON payloads (raw Amount, not scaled) from split.val
    rows = split.val.iloc[:20][FEATURE_COLUMNS].to_dict(orient="records")

    with TestClient(app) as client:
        batch_resp = client.post("/score/batch", json={"transactions": rows})
        assert batch_resp.status_code == 200
        batch_body = batch_resp.json()
        assert batch_body["count"] == 20
        batch_scores = np.array([item["score"] for item in batch_body["results"]], dtype=np.float64)
        np.testing.assert_allclose(batch_scores, expected_scores, rtol=1e-12, atol=1e-12)

        single_scores = []
        for row in rows:
            sr = client.post("/score", json=row)
            assert sr.status_code == 200
            single_scores.append(sr.json()["score"])
        np.testing.assert_allclose(np.array(single_scores), expected_scores, rtol=1e-12, atol=1e-12)


@pytest.mark.skipif(not HAS_DATA_AND_MODELS, reason="Dataset or saved models missing.")
def test_changing_n_jobs_does_not_change_scores() -> None:
    """Changing n_jobs (-1 vs 1) at scoring time must produce identical anomaly scores."""
    raw_df = load_raw_data(DATA_PATH)
    split = remove_duplicates_and_split(raw_df, train_frac=0.60, val_frac=0.20)
    data = scale_split_features(split, scale_v_features=False, fit_on_normal_only=True)

    bundle = load_model_bundle(LOF_PATH)
    model = bundle["model"]
    orig_n_jobs = model.n_jobs
    try:
        model.n_jobs = -1
        scores_all, _ = score_anomaly(model, data.X_val[:200])
        model.n_jobs = 1
        scores_one, _ = score_anomaly(model, data.X_val[:200])
        np.testing.assert_allclose(scores_all, scores_one, rtol=0.0, atol=1e-12)
    finally:
        model.n_jobs = orig_n_jobs
