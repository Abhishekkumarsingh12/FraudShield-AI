"""Reproducible, explicitly synthetic transactions with noisy risk labels."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from .schema import RAW, validate

def generate(n=40000, seed=73):
    rng=np.random.default_rng(seed)
    phase=np.linspace(0,1,n)
    hour=rng.integers(0,24,n)
    usual=np.clip(rng.lognormal(4.2,0.65,n), 5, 2000)
    stress=rng.random(n)<(.065+.025*phase)
    amount=np.clip(usual*rng.lognormal(-.05+1.05*stress,.75+.4*stress,n),.01,30000)
    c1=rng.poisson(.9+2.0*stress,n)
    c24=c1+rng.poisson(4+3*stress,n)
    distance=np.clip(rng.lognormal(2.1+2.2*stress,1.3,n),0,15000)
    age=np.clip(rng.exponential(680,n).astype(int),0,10000)
    merchant=rng.beta(1.4+1.5*stress,5,n)
    device=rng.binomial(1,.09+.29*stress,n)
    present=rng.binomial(1,.62-.26*stress,n)
    international=rng.binomial(1,.07+.17*stress,n)
    failed=rng.poisson(.08+.65*stress,n)
    # Probabilistic labels: overlapping classes, interaction and temporal drift.
    logit=(-6.1 + 1.05*np.log1p(amount/usual) + .37*c1 + .12*failed
           + .80*device + .66*international + .95*merchant + .75*(1-present)
           + .46*(age<60) + .22*((hour<5)|(hour>=23))
           + .30*np.log1p(distance/50) + .45*device*(1-present)
           + .35*phase + rng.normal(0,.65,n))
    fraud=rng.binomial(1,expit(logit))
    df=pd.DataFrame(dict(transaction_id=[f"SYN-{i:07d}" for i in range(n)],
                         timestamp=pd.date_range("2025-01-01", periods=n, freq="7min",tz="UTC"),
                         amount=amount.round(2), hour=hour,txn_count_1h=c1,txn_count_24h=c24,
                         avg_amount_30d=usual.round(2),distance_from_home_km=distance.round(2),
                         account_age_days=age,merchant_risk_score=merchant.round(4),
                         new_device=device,card_present=present,international=international,
                         failed_attempts_24h=failed,is_fraud=fraud))
    return df

def audit(df):
    required=set(RAW+["timestamp","is_fraud","transaction_id"])
    if required-set(df):
        raise ValueError(f"Missing columns: {sorted(required-set(df))}")
    if df.transaction_id.isna().any() or df.transaction_id.duplicated().any():
        raise ValueError("Transaction IDs must be non-empty and unique")
    if df.transaction_id.astype(str).str.strip().eq("").any():
        raise ValueError("Transaction IDs must be non-empty and unique")
    validate(df)
    df=df.copy()
    df["timestamp"]=pd.to_datetime(df.timestamp,utc=True,errors="raise")
    if df.timestamp.isna().any(): raise ValueError("Missing timestamps")
    df["is_fraud"]=pd.to_numeric(df.is_fraud,errors="raise")
    if not df.is_fraud.isin([0,1]).all(): raise ValueError("Fraud label must be 0 or 1")
    return df.sort_values(["timestamp","transaction_id"],kind="stable").reset_index(drop=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--rows",type=int,default=40000);p.add_argument("--seed",type=int,default=73)
    p.add_argument("--output",default="data/transactions.csv")
    a=p.parse_args()
    if a.rows<1000: p.error("Provide at least 1000 rows.")
    dest=Path(a.output);dest.parent.mkdir(parents=True,exist_ok=True)
    df=generate(a.rows,a.seed);df.to_csv(dest,index=False)
    print(f"Wrote {len(df):,} synthetic transactions; fraud rate {df.is_fraud.mean():.2%} -> {dest}")
if __name__=="__main__": main()
