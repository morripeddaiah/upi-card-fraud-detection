"""FastAPI server for SentinelPay Real-Time Credit Card & UPI Fraud Detection."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import ml_engine, scoring
from app.database import init_db

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class TransactionScoreRequest(BaseModel):
    channel: Literal["UPI", "CARD"]
    amount: float = Field(..., gt=0, le=5_000_000)
    amount_to_avg_ratio: float = Field(default=1.0, gt=0, le=50.0)
    merchant_category: Literal[
        "groceries",
        "utilities",
        "dining",
        "p2p_transfer",
        "electronics",
        "travel",
        "gaming",
        "crypto_exchange",
    ]
    hour_of_day: int = Field(..., ge=0, le=23)
    tx_velocity_1h: int = Field(default=1, ge=0, le=100)
    geo_distance_km: float = Field(default=2.0, ge=0, le=20000)
    is_new_device: bool = False
    failed_pin_attempts: int = Field(default=0, ge=0, le=20)
    is_international: bool = False


class AnalystStatusUpdate(BaseModel):
    analyst_status: Literal["UNREVIEWED", "CONFIRMED_FRAUD", "FALSE_POSITIVE"]


@asynccontextmanager
async def lifespan(app_instance: FastAPI):
    init_db()
    app_instance.state.bundle = ml_engine.load_or_train_bundle()
    if scoring.get_soc_stats()["total_scored"] == 0:
        scoring.generate_simulated_batch(app_instance.state.bundle, count=10, include_attack=True)
    yield


app = FastAPI(
    title="SentinelPay — Credit Card & UPI Fraud Detection",
    description="Real-time ML + security rules fraud scoring with SOC monitoring dashboard.",
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _get_bundle() -> dict:
    bundle = getattr(app.state, "bundle", None)
    if bundle is None:
        bundle = ml_engine.load_or_train_bundle()
        app.state.bundle = bundle
    return bundle


@app.get("/", include_in_schema=False)
def serve_soc_dashboard() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/model/metrics")
def get_model_metrics() -> dict:
    return _get_bundle()["metrics"]


@app.post("/api/model/retrain")
def retrain_model() -> dict:
    app.state.bundle = ml_engine.train_and_save_bundle()
    return {"status": "retrained", "metrics": app.state.bundle["metrics"]}


@app.post("/api/score")
def score_single_transaction(payload: TransactionScoreRequest) -> dict:
    return scoring.score_transaction(payload.model_dump(), _get_bundle(), persist=True)


@app.post("/api/simulate")
def simulate_stream(count: int = Query(default=8, ge=1, le=50), include_attack: bool = True) -> dict:
    events = scoring.generate_simulated_batch(_get_bundle(), count=count, include_attack=include_attack)
    return {"simulated_count": len(events), "events": events}


@app.get("/api/events")
def get_events(
    decision: Optional[str] = Query(default=None, pattern="^(APPROVE|STEP_UP_OTP|BLOCK)$"),
    channel: Optional[str] = Query(default=None, pattern="^(UPI|CARD)$"),
    limit: int = Query(default=100, ge=1, le=500),
) -> dict:
    return {
        "stats": scoring.get_soc_stats(),
        "events": scoring.list_events(decision=decision, channel=channel, limit=limit),
    }


@app.patch("/api/events/{event_id}")
def review_event(event_id: int, payload: AnalystStatusUpdate) -> dict:
    updated = scoring.update_analyst_status(event_id, payload.analyst_status)
    if not updated:
        raise HTTPException(status_code=404, detail="Transaction event not found")
    return updated
