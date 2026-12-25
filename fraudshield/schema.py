"""Shared feature contract. No card numbers, names, CVV or personal identifiers."""
from __future__ import annotations
import numpy as np
import pandas as pd

# name: (minimum, maximum, human-readable label, integer?)
SCHEMA = {
    "amount": (0.01, 100000, "Transaction amount", False),
    "hour": (0, 23, "Local transaction hour", True),
    "txn_count_1h": (0, 200, "Recent transaction count (1h)", True),
    "txn_count_24h": (0, 1000, "Recent transaction count (24h)", True),
    "avg_amount_30d": (0.01, 100000, "Typical purchase amount (30d)", False),
    "distance_from_home_km": (0, 20000, "Distance from normal location (km)", False),
    "account_age_days": (0, 30000, "Account age (days)", True),
    "merchant_risk_score": (0, 1, "Merchant risk indicator", False),
    "new_device": (0, 1, "New device observed", True),
    "card_present": (0, 1, "Card present", True),
    "international": (0, 1, "Cross-border transaction", True),
    "failed_attempts_24h": (0, 100, "Recent failed attempts (24h)", True),
}
RAW = list(SCHEMA)
FEATURES = RAW + ["log_amount", "amount_ratio", "hour_sin", "hour_cos"]
LABELS = dict((k,v[2]) for k,v in SCHEMA.items())
LABELS.update(log_amount="Log transaction amount", amount_ratio="Amount relative to usual spending",hour_sin="Time of day (cyclic)",hour_cos="Time of day (cyclic)")
DEFAULT = dict(amount=85.0,hour=14,txn_count_1h=1,txn_count_24h=5,avg_amount_30d=75.0,distance_from_home_km=12.0,account_age_days=730,merchant_risk_score=0.15,new_device=0,card_present=1,international=0,failed_attempts_24h=0)

def validate(raw) -> pd.DataFrame:
    df = pd.DataFrame(raw).copy()
    missing = set(RAW)-set(df.columns)
    if missing:
        raise ValueError("Missing required features: " + ", ".join(sorted(missing)))
    for name,(lo,hi,_,integer) in SCHEMA.items():
        df[name] = pd.to_numeric(df[name], errors="coerce")
        vals=df[name]
        if (~np.isfinite(vals) | (vals<lo) | (vals>hi)).any():
            raise ValueError(f"{name} must be finite and between {lo} and {hi}")
        if integer and (vals % 1 != 0).any():
            raise ValueError(f"{name} must be an integer")
        df[name]=vals.astype(int if integer else float)
    if (df.txn_count_24h < df.txn_count_1h).any():
        raise ValueError("24h count must be at least 1h count")
    return df[RAW]

def engineer(raw) -> pd.DataFrame:
    df = validate(raw)
    df["log_amount"] = np.log1p(df.amount)
    df["amount_ratio"] = np.log1p(df.amount / df.avg_amount_30d)
    df["hour_sin"] = np.sin(2*np.pi*df.hour/24)
    df["hour_cos"] = np.cos(2*np.pi*df.hour/24)
    return df[FEATURES]
