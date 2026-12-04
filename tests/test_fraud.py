"""Automated tests for SentinelPay Credit Card & UPI Fraud Detection."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.database import init_db
from app.main import app
from app.ml_engine import train_and_save_bundle


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FRAUD_DB_PATH", str(tmp_path / "test_fraud.db"))
    monkeypatch.setenv("FRAUD_MODEL_PATH", str(tmp_path / "test_bundle.joblib"))
    init_db()
    with TestClient(app) as test_client:
        yield test_client


def test_model_training_achieves_high_auc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FRAUD_MODEL_PATH", str(tmp_path / "unit_bundle.joblib"))
    bundle = train_and_save_bundle(n_samples=2500, seed=7)
    metrics = bundle["metrics"]
    assert metrics["roc_auc"] >= 0.95
    assert metrics["pr_auc"] >= 0.90
    assert len(metrics["top_features"]) == 10


def test_real_time_scoring_distinguishes_legit_vs_attack(client: TestClient):
    legit_res = client.post(
        "/api/score",
        json={
            "channel": "UPI",
            "amount": 480.0,
            "amount_to_avg_ratio": 0.9,
            "merchant_category": "groceries",
            "hour_of_day": 17,
            "tx_velocity_1h": 1,
            "geo_distance_km": 1.2,
            "is_new_device": False,
            "failed_pin_attempts": 0,
            "is_international": False,
        },
    )
    assert legit_res.status_code == 200
    assert legit_res.json()["decision"] == "APPROVE"
    assert legit_res.json()["risk_score"] < 35.0

    attack_res = client.post(
        "/api/score",
        json={
            "channel": "CARD",
            "amount": 72000.0,
            "amount_to_avg_ratio": 9.2,
            "merchant_category": "crypto_exchange",
            "hour_of_day": 2,
            "tx_velocity_1h": 9,
            "geo_distance_km": 1500.0,
            "is_new_device": True,
            "failed_pin_attempts": 4,
            "is_international": True,
        },
    )
    assert attack_res.status_code == 200
    attack = attack_res.json()
    assert attack["decision"] == "BLOCK"
    assert attack["risk_score"] >= 70.0
    assert len(attack["risk_factors"]) >= 3


def test_soc_audit_log_simulation_and_analyst_review(client: TestClient):
    sim = client.post("/api/simulate?count=5&include_attack=true")
    assert sim.status_code == 200
    assert sim.json()["simulated_count"] == 5

    events = client.get("/api/events").json()
    assert events["stats"]["total_scored"] >= 5
    first_id = events["events"][0]["id"]

    patched = client.patch(f"/api/events/{first_id}", json={"analyst_status": "CONFIRMED_FRAUD"})
    assert patched.status_code == 200
    assert patched.json()["analyst_status"] == "CONFIRMED_FRAUD"
