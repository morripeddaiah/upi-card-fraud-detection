"""SQLite persistence for scored transactions and SOC analyst reviews."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = BASE_DIR / "data" / "fraud_events.db"


def get_db_path() -> Path:
    env_path = os.getenv("FRAUD_DB_PATH")
    return Path(env_path) if env_path else DEFAULT_DB_PATH


@contextmanager
def get_connection() -> Iterator[sqlite3.Connection]:
    db_path = get_db_path()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS scored_transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                tx_ref TEXT NOT NULL,
                channel TEXT NOT NULL CHECK (channel IN ('UPI', 'CARD')),
                amount REAL NOT NULL,
                amount_to_avg_ratio REAL NOT NULL,
                merchant_category TEXT NOT NULL,
                hour_of_day INTEGER NOT NULL,
                tx_velocity_1h INTEGER NOT NULL,
                geo_distance_km REAL NOT NULL,
                is_new_device INTEGER NOT NULL,
                failed_pin_attempts INTEGER NOT NULL,
                is_international INTEGER NOT NULL,
                ml_probability REAL NOT NULL,
                anomaly_score REAL NOT NULL,
                risk_score REAL NOT NULL,
                decision TEXT NOT NULL CHECK (decision IN ('APPROVE', 'STEP_UP_OTP', 'BLOCK')),
                risk_factors_json TEXT NOT NULL,
                analyst_status TEXT NOT NULL DEFAULT 'UNREVIEWED'
                    CHECK (analyst_status IN ('UNREVIEWED', 'CONFIRMED_FRAUD', 'FALSE_POSITIVE')),
                created_at TEXT NOT NULL DEFAULT (datetime('now'))
            );

            CREATE INDEX IF NOT EXISTS idx_scored_decision ON scored_transactions(decision);
            CREATE INDEX IF NOT EXISTS idx_scored_channel ON scored_transactions(channel);
            """
        )
