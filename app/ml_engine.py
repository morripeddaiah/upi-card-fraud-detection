"""Synthetic financial dataset generation and scikit-learn fraud model training."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "fraud_bundle.joblib"

NUMERIC_FEATURES = [
    "amount",
    "amount_to_avg_ratio",
    "hour_of_day",
    "tx_velocity_1h",
    "geo_distance_km",
    "is_new_device",
    "failed_pin_attempts",
    "is_international",
]
CATEGORICAL_FEATURES = ["channel", "merchant_category"]

MERCHANT_CATEGORIES = [
    "groceries",
    "utilities",
    "dining",
    "p2p_transfer",
    "electronics",
    "travel",
    "gaming",
    "crypto_exchange",
]


def get_model_path() -> Path:
    env_path = os.getenv("FRAUD_MODEL_PATH")
    return Path(env_path) if env_path else DEFAULT_MODEL_PATH


def generate_synthetic_transactions(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generate an imbalanced Credit Card & UPI dataset (~5% fraud) with realistic behavioral signals."""
    rng = np.random.default_rng(seed)

    n_fraud = int(n_samples * 0.05)
    n_legit = n_samples - n_fraud

    # Legitimate transactions
    legit = pd.DataFrame(
        {
            "channel": rng.choice(["UPI", "CARD"], size=n_legit, p=[0.62, 0.38]),
            "merchant_category": rng.choice(
                MERCHANT_CATEGORIES,
                size=n_legit,
                p=[0.28, 0.18, 0.18, 0.16, 0.08, 0.06, 0.04, 0.02],
            ),
            "amount": np.round(rng.lognormal(mean=6.6, sigma=0.85, size=n_legit).clip(20, 45000), 2),
            "amount_to_avg_ratio": np.round(rng.gamma(shape=2.2, scale=0.55, size=n_legit).clip(0.1, 4.5), 2),
            "hour_of_day": rng.choice(np.arange(24), size=n_legit, p=_daytime_hour_probs()),
            "tx_velocity_1h": rng.poisson(lam=1.1, size=n_legit).clip(0, 6),
            "geo_distance_km": np.round(rng.exponential(scale=8.0, size=n_legit).clip(0, 120), 1),
            "is_new_device": rng.binomial(1, 0.04, size=n_legit),
            "failed_pin_attempts": rng.choice([0, 1, 2], size=n_legit, p=[0.92, 0.07, 0.01]),
            "is_international": rng.binomial(1, 0.03, size=n_legit),
            "is_fraud": 0,
        }
    )

    # Fraudulent transactions (device takeover, velocity bursts, impossible travel, PIN brute-force)
    fraud_channels = rng.choice(["UPI", "CARD"], size=n_fraud, p=[0.48, 0.52])
    fraud = pd.DataFrame(
        {
            "channel": fraud_channels,
            "merchant_category": rng.choice(
                MERCHANT_CATEGORIES,
                size=n_fraud,
                p=[0.04, 0.04, 0.05, 0.17, 0.22, 0.14, 0.14, 0.20],
            ),
            "amount": np.round(rng.lognormal(mean=9.4, sigma=0.75, size=n_fraud).clip(1800, 180000), 2),
            "amount_to_avg_ratio": np.round(rng.uniform(2.8, 12.0, size=n_fraud), 2),
            "hour_of_day": rng.choice(np.arange(24), size=n_fraud, p=_night_skewed_hour_probs()),
            "tx_velocity_1h": rng.integers(3, 14, size=n_fraud),
            "geo_distance_km": np.round(rng.uniform(45.0, 2400.0, size=n_fraud), 1),
            "is_new_device": rng.binomial(1, 0.72, size=n_fraud),
            "failed_pin_attempts": rng.choice([0, 1, 2, 3, 4], size=n_fraud, p=[0.20, 0.20, 0.25, 0.20, 0.15]),
            "is_international": np.where(fraud_channels == "CARD", rng.binomial(1, 0.45, size=n_fraud), 0),
            "is_fraud": 1,
        }
    )

    df = pd.concat([legit, fraud], ignore_index=True)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def _daytime_hour_probs() -> np.ndarray:
    weights = np.array([1, 0.8, 0.6, 0.5, 0.6, 1.0, 2.0, 3.5, 5.0, 6.0, 6.5, 6.5,
                        7.0, 6.5, 6.0, 6.0, 6.5, 7.0, 7.5, 7.0, 6.0, 4.5, 3.0, 1.8])
    return weights / weights.sum()


def _night_skewed_hour_probs() -> np.ndarray:
    weights = np.array([8.0, 9.0, 9.5, 8.5, 6.5, 3.5, 2.0, 1.5, 1.5, 2.0, 2.0, 2.0,
                        2.5, 2.5, 2.5, 2.5, 3.0, 3.0, 3.5, 4.0, 4.5, 5.5, 6.5, 7.5])
    return weights / weights.sum()


def train_and_save_bundle(n_samples: int = 5000, seed: int = 42) -> dict[str, Any]:
    """Train RandomForest + IsolationForest fraud detectors and persist artifacts."""
    df = generate_synthetic_transactions(n_samples=n_samples, seed=seed)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    clf_pipeline = Pipeline(
        steps=[
            ("prep", preprocessor),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=160,
                    max_depth=12,
                    class_weight="balanced",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    clf_pipeline.fit(X_train, y_train)

    # Fit unsupervised IsolationForest on legitimate training data for zero-day anomaly signals
    X_train_legit_encoded = clf_pipeline.named_steps["prep"].transform(X_train[y_train == 0])
    iso_forest = IsolationForest(contamination=0.05, random_state=seed, n_jobs=-1)
    iso_forest.fit(X_train_legit_encoded)

    y_prob = clf_pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    feature_names = clf_pipeline.named_steps["prep"].get_feature_names_out()
    importances = clf_pipeline.named_steps["rf"].feature_importances_
    top_features = sorted(
        [
            {"feature": name.replace("num__", "").replace("cat__", ""), "importance": round(float(imp), 4)}
            for name, imp in zip(feature_names, importances)
        ],
        key=lambda item: item["importance"],
        reverse=True,
    )[:10]

    metrics = {
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "fraud_rate_pct": round(float(y.mean() * 100), 2),
        "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_prob)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "top_features": top_features,
    }

    bundle = {
        "classifier": clf_pipeline,
        "isolation_forest": iso_forest,
        "metrics": metrics,
    }

    model_path = get_model_path()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, model_path)
    return bundle


def load_or_train_bundle() -> dict[str, Any]:
    model_path = get_model_path()
    if model_path.exists():
        return joblib.load(model_path)
    return train_and_save_bundle()
