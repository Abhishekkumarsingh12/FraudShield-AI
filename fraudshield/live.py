"""Live event contracts and synthetic traffic generation (no payment credentials)."""
from __future__ import annotations
import secrets
import time
from datetime import datetime, timezone
from typing import Literal
from uuid import UUID, uuid4
from pydantic import AwareDatetime, BaseModel, ConfigDict
from .data import generate
from .schema import RAW, validate
from .model import score


class LiveEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event_id: UUID
    occurred_at: AwareDatetime
    transaction: dict[str, float]


class DemoEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scenario: Literal["mixed", "stress"] = "mixed"


def synthetic_event(scenario: str) -> LiveEvent:
    row = generate(1, secrets.randbits(32)).iloc[0]
    transaction = {key: float(row[key]) for key in RAW}
    # Stress cases exercise the review workflow, not a representative population.
    if scenario == "stress" or secrets.randbelow(5) == 0:
        transaction.update(amount=2200.0 + secrets.randbelow(5000), hour=2,
                           txn_count_1h=12, txn_count_24h=25,
                           avg_amount_30d=85.0, distance_from_home_km=1800.0,
                           account_age_days=35, merchant_risk_score=.92,
                           new_device=1, card_present=0, international=1,
                           failed_attempts_24h=7)
    return LiveEvent(event_id=uuid4(), occurred_at=datetime.now(timezone.utc),
                     transaction=transaction)


def normalize_event(event: LiveEvent):
    if set(event.transaction) != set(RAW):
        raise ValueError("Transaction must contain exactly the documented numeric features; no personal data.")
    df = validate([event.transaction])
    return (str(event.event_id), event.occurred_at.astimezone(timezone.utc).isoformat(), df)


def evaluate_live(bundle, df):
    # Single-event prediction is synchronous; sensitivity explanation is lazy
    # on opening a saved case, limiting work on the ingestion hot path.
    start = time.perf_counter()
    result = score(bundle, df, with_explanation=False)
    elapsed_ms = round((time.perf_counter() - start) * 1000, 3)
    return result, elapsed_ms
