"""A portable calibrated stacking ensemble and local explanation layer."""
from __future__ import annotations
import numpy as np
import pandas as pd
from .schema import RAW, LABELS, engineer, validate

def component_scores(bundle,raw):
    X=engineer(raw)
    out={name: model.predict_proba(X)[:,1] for name,model in bundle["models"].items()}
    out["Isolation Forest"]=-bundle["anomaly"].score_samples(X)
    return pd.DataFrame(out)

def probabilities(bundle,raw):
    return bundle["stacker"].predict_proba(component_scores(bundle,raw))[:,1]

def decision(prob,bundle):
    if prob>=bundle["threshold_high"]: return "HIGH", "Manual review — priority"
    if prob>=bundle["threshold_review"]: return "MEDIUM", "Manual review"
    return "LOW", "Monitor"

def explain(bundle,raw,prob=None,top=5):
    raw=validate(raw)
    if len(raw)!=1: raise ValueError("Explanation expects one transaction.")
    orig=float(probabilities(bundle,raw)[0] if prob is None else prob)
    variants=pd.concat([raw]*len(RAW),ignore_index=True)
    for i,name in enumerate(RAW):
        variants.loc[i,name]=bundle["reference"][name]
    # Preserve the shared temporal-count invariant when changing one feature.
    for i,name in enumerate(RAW):
        if name=="txn_count_1h": variants.loc[i,name]=min(variants.loc[i,name],variants.loc[i,"txn_count_24h"])
        if name=="txn_count_24h": variants.loc[i,name]=max(variants.loc[i,name],variants.loc[i,"txn_count_1h"])
    deltas=orig-probabilities(bundle,variants)
    order=np.argsort(-np.abs(deltas))[:top]
    return [{"feature":RAW[i],"label":LABELS[RAW[i]],"value":float(raw.iloc[0][RAW[i]]),
             "reference":float(variants.iloc[i][RAW[i]]),"delta_pp":round(float(deltas[i]*100),3)}
            for i in order if abs(deltas[i])>1e-8]

def score(bundle,raw,with_explanation=True):
    clean=validate(raw)
    p=float(probabilities(bundle,clean)[0])
    if len(clean)!=1: raise ValueError("Score expects one transaction.")
    band,action=decision(p,bundle)
    factors=explain(bundle,clean,p) if with_explanation else []
    positive=[x["label"] for x in factors if x["delta_pp"]>0]
    summary=f"Estimated fraud probability: {p:.1%}. {action}."
    if positive: summary+=" Largest positive local model sensitivities: "+", ".join(positive[:3])+"."
    summary+=" This is a model estimate, not proof of fraud."
    return {"probability":round(p,6),"risk_score":round(p*100,2),"band":band,"action":action,
            "factors":factors,"ai_summary":summary,"model_version":bundle["version"]}

def drift_report(bundle,raw):
    clean=validate(raw)
    records=[]
    for name in RAW:
        profile=bundle["drift_reference"][name]
        obs=np.histogram(clean[name],bins=np.array(profile["bins"],float))[0]
        eps=1e-6
        p=np.asarray(profile["proportions"],float)+eps;p/=p.sum()
        q=obs.astype(float)+eps;q/=q.sum()
        psi=float(np.sum((q-p)*np.log(q/p)))
        records.append({"feature":name,"label":LABELS[name],"psi":round(psi,4)})
    return sorted(records,key=lambda r:-r["psi"])
