"""Real-time hybrid ML + security-rule fraud scoring and transaction stream simulator."""

from __future__ import annotations

import json
import random
import uuid
from typing import Any, Optional

import pandas as pd

from app.database import get_connection
from app.ml_engine import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def _evaluate_security_rules(tx: dict[str, Any]) -> tuple[float, list[str]]:
    """Compute deterministic security rule signals and human-readable risk explanations."""
    rule_boost = 0.0
    reasons: list[str] = []

    if tx["failed_pin_attempts"] >= 3:
        rule_boost += 0.25
        reasons.append(f"PIN/OTP brute-force pattern ({tx['failed_pin_attempts']} failed attempts)")

    if tx["tx_velocity_1h"] >= 5:
        rule_boost += 0.18
        reasons.append(f"High transaction velocity ({tx['tx_velocity_1h']} txns in 1 hour)")

    if tx["is_new_device"] == 1 and tx["amount_to_avg_ratio"] >= 2.5:
        rule_boost += 0.18
        reasons.append("Unrecognized device combined with high spend spike")
    elif tx["is_new_device"] == 1:
        reasons.append("New device fingerprint detected")

    if tx["geo_distance_km"] >= 200:
        rule_boost += 0.15
        reasons.append(f"Impossible travel / geo-anomaly ({tx['geo_distance_km']} km from home zone)")

    if tx["amount_to_avg_ratio"] >= 4.0:
        rule_boost += 0.12
        reasons.append(f"Amount is {tx['amount_to_avg_ratio']}x higher than user historical baseline")

    if 0 <= tx["hour_of_day"] <= 4 and tx["amount"] >= 10000:
        rule_boost += 0.08
        reasons.append(f"High-value late-night transaction at {tx['hour_of_day']:02d}:00")

    if tx["merchant_category"] in {"crypto_exchange", "gaming"} and tx["amount"] >= 15000:
        rule_boost += 0.08
        reasons.append(f"High-risk merchant category ({tx['merchant_category']})")

    if tx["channel"] == "CARD" and tx["is_international"] == 1:
        rule_boost += 0.07
        reasons.append("Cross-border card transaction")

    return min(rule_boost, 0.45), reasons


def score_transaction(tx: dict[str, Any], bundle: dict[str, Any], persist: bool = True) -> dict[str, Any]:
    """Score a single transaction in real time and optionally log it to SQLite."""
    clf = bundle["classifier"]
    iso = bundle["isolation_forest"]

    row_df = pd.DataFrame(
        [
            {
                "amount": float(tx["amount"]),
                "amount_to_avg_ratio": float(tx["amount_to_avg_ratio"]),
                "hour_of_day": int(tx["hour_of_day"]),
                "tx_velocity_1h": int(tx["tx_velocity_1h"]),
                "geo_distance_km": float(tx["geo_distance_km"]),
                "is_new_device": int(bool(tx["is_new_device"])),
                "failed_pin_attempts": int(tx["failed_pin_attempts"]),
                "is_international": int(bool(tx["is_international"])),
                "channel": tx["channel"],
                "merchant_category": tx["merchant_category"],
            }
        ],
        columns=NUMERIC_FEATURES + CATEGORICAL_FEATURES,
    )

    ml_prob = float(clf.predict_proba(row_df)[0, 1])

    encoded = clf.named_steps["prep"].transform(row_df)
    raw_iso = float(iso.decision_function(encoded)[0])  # higher = more normal, negative = outlier
    anomaly_score = round(max(0.0, min(1.0, 0.5 - raw_iso)), 4)

    rule_boost, reasons = _evaluate_security_rules(tx)
    blended = min(1.0, (0.72 * ml_prob) + (0.18 * anomaly_score) + rule_boost)
    risk_score = round(blended * 100, 1)

    if risk_score >= 70.0:
        decision = "BLOCK"
    elif risk_score >= 35.0:
        decision = "STEP_UP_OTP"
    else:
        decision = "APPROVE"

    if not reasons:
        reasons.append("Matches normal user behavioral baseline")

    tx_ref = tx.get("tx_ref") or f"{tx['channel']}-{uuid.uuid4().hex[:8].upper()}"

    record = {
        "tx_ref": tx_ref,
        "channel": tx["channel"],
        "amount": round(float(tx["amount"]), 2),
        "amount_to_avg_ratio": round(float(tx["amount_to_avg_ratio"]), 2),
        "merchant_category": tx["merchant_category"],
        "hour_of_day": int(tx["hour_of_day"]),
        "tx_velocity_1h": int(tx["tx_velocity_1h"]),
        "geo_distance_km": round(float(tx["geo_distance_km"]), 1),
        "is_new_device": bool(tx["is_new_device"]),
        "failed_pin_attempts": int(tx["failed_pin_attempts"]),
        "is_international": bool(tx["is_international"]),
        "ml_probability": round(ml_prob * 100, 1),
        "anomaly_score": round(anomaly_score * 100, 1),
        "risk_score": risk_score,
        "decision": decision,
        "risk_factors": reasons,
        "analyst_status": "UNREVIEWED",
    }

    if persist:
        with get_connection() as conn:
            cur = conn.execute(
                """
                INSERT INTO scored_transactions (
                    tx_ref, channel, amount, amount_to_avg_ratio, merchant_category,
                    hour_of_day, tx_velocity_1h, geo_distance_km, is_new_device,
                    failed_pin_attempts, is_international, ml_probability,
                    anomaly_score, risk_score, decision, risk_factors_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record["tx_ref"],
                    record["channel"],
                    record["amount"],
                    record["amount_to_avg_ratio"],
                    record["merchant_category"],
                    record["hour_of_day"],
                    record["tx_velocity_1h"],
                    record["geo_distance_km"],
                    int(record["is_new_device"]),
                    record["failed_pin_attempts"],
                    int(record["is_international"]),
                    record["ml_probability"],
                    record["anomaly_score"],
                    record["risk_score"],
                    record["decision"],
                    json.dumps(record["risk_factors"]),
                ),
            )
            row = conn.execute("SELECT id, created_at FROM scored_transactions WHERE id = ?", (cur.lastrowid,)).fetchone()
            record["id"] = row["id"]
            record["created_at"] = row["created_at"]

    return record


def list_events(decision: Optional[str] = None, channel: Optional[str] = None, limit: int = 100) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if decision:
        clauses.append("decision = ?")
        params.append(decision)
    if channel:
        clauses.append("channel = ?")
        params.append(channel)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)
    with get_connection() as conn:
        rows = conn.execute(
            f"SELECT * FROM scored_transactions {where_sql} ORDER BY id DESC LIMIT ?",
            params,
        ).fetchall()

    return [
        {
            "id": r["id"],
            "tx_ref": r["tx_ref"],
            "channel": r["channel"],
            "amount": r["amount"],
            "amount_to_avg_ratio": r["amount_to_avg_ratio"],
            "merchant_category": r["merchant_category"],
            "hour_of_day": r["hour_of_day"],
            "tx_velocity_1h": r["tx_velocity_1h"],
            "geo_distance_km": r["geo_distance_km"],
            "is_new_device": bool(r["is_new_device"]),
            "failed_pin_attempts": r["failed_pin_attempts"],
            "is_international": bool(r["is_international"]),
            "ml_probability": r["ml_probability"],
            "anomaly_score": r["anomaly_score"],
            "risk_score": r["risk_score"],
            "decision": r["decision"],
            "risk_factors": json.loads(r["risk_factors_json"]),
            "analyst_status": r["analyst_status"],
            "created_at": r["created_at"],
        }
        for r in rows
    ]


def update_analyst_status(event_id: int, status: str) -> Optional[dict[str, Any]]:
    with get_connection() as conn:
        cur = conn.execute(
            "UPDATE scored_transactions SET analyst_status = ? WHERE id = ?",
            (status, event_id),
        )
        if cur.rowcount == 0:
            return None
        row = conn.execute("SELECT * FROM scored_transactions WHERE id = ?", (event_id,)).fetchone()
    return {
        "id": row["id"],
        "tx_ref": row["tx_ref"],
        "analyst_status": row["analyst_status"],
        "decision": row["decision"],
    }


def get_soc_stats() -> dict[str, Any]:
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                COALESCE(SUM(CASE WHEN decision = 'BLOCK' THEN 1 ELSE 0 END), 0) AS blocked,
                COALESCE(SUM(CASE WHEN decision = 'STEP_UP_OTP' THEN 1 ELSE 0 END), 0) AS challenged,
                COALESCE(SUM(CASE WHEN decision = 'APPROVE' THEN 1 ELSE 0 END), 0) AS approved,
                COALESCE(SUM(CASE WHEN decision = 'BLOCK' THEN amount ELSE 0 END), 0) AS prevented_loss,
                COALESCE(AVG(risk_score), 0) AS avg_risk
            FROM scored_transactions
            """
        ).fetchone()

    return {
        "total_scored": int(row["total"]),
        "blocked": int(row["blocked"]),
        "step_up_otp": int(row["challenged"]),
        "approved": int(row["approved"]),
        "prevented_loss_inr": round(float(row["prevented_loss"]), 2),
        "avg_risk_score": round(float(row["avg_risk"]), 1),
    }


def generate_simulated_batch(bundle: dict[str, Any], count: int = 8, include_attack: bool = True) -> list[dict[str, Any]]:
    """Generate and score a realistic stream of UPI & Card transactions."""
    results: list[dict[str, Any]] = []
    for i in range(count):
        is_attack = include_attack and (i in {1, count - 1} or random.random() < 0.2)
        if is_attack:
            channel = random.choice(["UPI", "CARD"])
            tx = {
                "channel": channel,
                "amount": round(random.uniform(18000, 95000), 2),
                "amount_to_avg_ratio": round(random.uniform(4.2, 9.5), 2),
                "merchant_category": random.choice(["crypto_exchange", "electronics", "gaming", "p2p_transfer"]),
                "hour_of_day": random.choice([1, 2, 3, 23]),
                "tx_velocity_1h": random.randint(5, 11),
                "geo_distance_km": round(random.uniform(350, 1800), 1),
                "is_new_device": True,
                "failed_pin_attempts": random.randint(2, 4),
                "is_international": channel == "CARD" and random.random() < 0.6,
            }
        else:
            tx = {
                "channel": random.choice(["UPI", "CARD"]),
                "amount": round(random.uniform(120, 3200), 2),
                "amount_to_avg_ratio": round(random.uniform(0.4, 1.4), 2),
                "merchant_category": random.choice(["groceries", "utilities", "dining", "p2p_transfer"]),
                "hour_of_day": random.randint(9, 21),
                "tx_velocity_1h": random.randint(0, 2),
                "geo_distance_km": round(random.uniform(0.2, 12.0), 1),
                "is_new_device": False,
                "failed_pin_attempts": 0,
                "is_international": False,
            }
        results.append(score_transaction(tx, bundle, persist=True))
    return results
