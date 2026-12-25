"""Chronological training, independent calibration and cost threshold selection."""
from __future__ import annotations
import argparse, json, platform, time, hashlib
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (average_precision_score,roc_auc_score,precision_score,recall_score,
                             f1_score,accuracy_score,confusion_matrix,brier_score_loss,precision_recall_curve,roc_curve)
from .schema import RAW, SCHEMA, engineer
from .data import generate,audit
from .model import component_scores, probabilities

def choose_threshold(y,p,fp_cost=8,fn_cost=300,max_review_rate=1.0):
    candidates=np.unique(np.r_[0.,p,1.])
    # Sort once and compute confusion counts at every score cut.
    order=np.argsort(p); s=p[order]; t=np.asarray(y)[order]
    npos=t.sum(); cum=np.r_[0,np.cumsum(t)]
    ix=np.searchsorted(s,candidates,side="left")
    fn=cum[ix]; fp=(len(t)-ix)-(npos-fn)
    costs=fn*fn_cost+fp*fp_cost
    eligible=(len(t)-ix)/len(t)<=max_review_rate
    valid=np.where(eligible)[0]
    best=valid[np.where(costs[valid]==costs[valid].min())[0][-1]]
    return float(candidates[best]),float(costs[best])

def metrics(y,p,threshold):
    pred=p>=threshold
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(pr_auc=float(average_precision_score(y,p)),roc_auc=float(roc_auc_score(y,p)),
                precision=float(precision_score(y,pred,zero_division=0)),
                recall=float(recall_score(y,pred,zero_division=0)),f1=float(f1_score(y,pred,zero_division=0)),
                accuracy=float(accuracy_score(y,pred)),
                brier=float(brier_score_loss(y,np.clip(p,0,1))),
                tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp),threshold=float(threshold))

def compact_curve(x,y,n=120):
    indices=np.unique(np.linspace(0,len(x)-1,min(n,len(x))).astype(int))
    return [[round(float(x[i]),6),round(float(y[i]),6)] for i in indices]

def train(df, out, source="synthetic", fp_cost=8., fn_cost=300., seed=73,max_review_rate=.15):
    started=time.time()
    df=audit(df);n=len(df)
    if n<4000: raise ValueError("At least 4,000 rows required for four chronological splits.")
    cuts=[0,int(.60*n),int(.75*n),int(.85*n),n]
    splits=[df.iloc[a:b].copy() for a,b in zip(cuts[:-1],cuts[1:])]
    for split in splits:
        if split.is_fraud.nunique()!=2 or split.is_fraud.sum()<10:
            raise ValueError("Each chronological partition needs at least ten fraud labels and both classes.")
    train_df,cal,policy,test=splits
    X=engineer(train_df); y=train_df.is_fraud
    models={
        "Logistic regression":make_pipeline(StandardScaler(),LogisticRegression(class_weight="balanced",max_iter=500,random_state=seed)),
        "Random forest":RandomForestClassifier(n_estimators=150,max_depth=11,min_samples_leaf=6,class_weight="balanced_subsample",random_state=seed,n_jobs=2),
        "Gradient boosting":HistGradientBoostingClassifier(max_iter=140,learning_rate=.065,max_leaf_nodes=23,l2_regularization=3,random_state=seed),
        "Neural network":make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(48,24),alpha=.01,early_stopping=True,max_iter=100,random_state=seed))
    }
    for name,model in models.items():
        print("Training",name,flush=True);model.fit(X,y)
    anomaly=IsolationForest(n_estimators=100,max_samples=512,random_state=seed,n_jobs=2).fit(X.loc[y==0])
    bundle={"models":models,"anomaly":anomaly,"version":"fs-"+hashlib.sha256(pd.util.hash_pandas_object(df, index=False).values.tobytes()+f"|v1|{sklearn.__version__}|{seed}|{fp_cost}|{fn_cost}|{max_review_rate}".encode()).hexdigest()[:12]}
    # Meta model receives predictions only from a later, unseen split.
    bundle["stacker"]=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=500,random_state=seed)).fit(component_scores(bundle,cal),cal.is_fraud)
    v=probabilities(bundle,policy)
    review,cost=choose_threshold(policy.is_fraud,v,fp_cost,fn_cost,max_review_rate)
    high=max(review,float(np.quantile(v,.99)))
    bundle.update(threshold_review=review,threshold_high=high)
    reference={};drift={}
    for name,(lo,hi,_,integer) in SCHEMA.items():
        vals=train_df[name].astype(float)
        reference[name]=float(vals.median() if not integer else round(vals.median()))
        if integer and lo==0 and hi==1: bins=np.array([lo-.5,.5,hi+.5])
        else:
            cuts2=np.unique(np.quantile(vals,[.1,.2,.3,.4,.5,.6,.7,.8,.9]))
            bins=np.unique(np.r_[lo-1,cuts2[(cuts2>lo)&(cuts2<hi)],hi+1])
        hist=np.histogram(vals,bins=bins)[0]
        drift[name]={"bins":bins.tolist(),"proportions":(hist/hist.sum()).tolist()}
    bundle.update(reference=reference,drift_reference=drift)
    p=probabilities(bundle,test); test_y=test.is_fraud
    result=metrics(test_y,p,review)
    model_rows=[]
    val_components=component_scores(bundle,policy)
    test_components=component_scores(bundle,test)
    for name in models:
        t,_=choose_threshold(policy.is_fraud,val_components[name].values,fp_cost,fn_cost,max_review_rate)
        row=metrics(test_y,test_components[name].values,t); row["model"]=name;model_rows.append(row)
    model_rows.append(dict(model="Stacked ensemble",**result))
    pr,re,_=precision_recall_curve(test_y,p)
    fpr,tpr,_=roc_curve(test_y,p)
    # Holdout permutation importance: perturb raw features; re-engineer consistently.
    rng=np.random.default_rng(seed)
    sample=test.sample(min(3000,len(test)),random_state=seed).copy()
    base=average_precision_score(sample.is_fraud,probabilities(bundle,sample))
    importance=[]
    for name in RAW:
        pert=sample.copy();pert[name]=rng.permutation(pert[name].values)
        if name=="txn_count_1h": pert[name]=np.minimum(pert[name],pert.txn_count_24h)
        if name=="txn_count_24h": pert[name]=np.maximum(pert[name],pert.txn_count_1h)
        delta=base-average_precision_score(sample.is_fraud,probabilities(bundle,pert))
        importance.append({"feature":name,"ap_drop":round(float(delta),5)})
    # Observed calibration by quantile bins on test (not reused for training).
    frame=pd.DataFrame({"prob":p,"actual":test_y.to_numpy()})
    frame["bin"]=pd.qcut(frame.prob,10,duplicates="drop")
    calib=frame.groupby("bin",observed=True).agg(prob=("prob","mean"),actual=("actual","mean"),count=("actual","size"))
    report={"source":source,"rows":n,"fraud_rate":float(df.is_fraud.mean()),"model_version":bundle["version"],
            "python":platform.python_version(),"sklearn":sklearn.__version__,"seed":seed,
            "splits":[{"name":name,"rows":len(s),"fraud":int(s.is_fraud.sum()),"start":str(s.timestamp.min()),"end":str(s.timestamp.max())} for name,s in zip(["Train","Stack calibration","Policy tuning","Final holdout"],splits)],
            "policy":{"review_threshold":review,"priority_threshold":high,"false_positive_cost":fp_cost,"false_negative_cost":fn_cost,"validation_cost":cost,"max_validation_review_rate":max_review_rate,"validation_review_rate":float((v>=review).mean()),"test_review_rate":float((p>=review).mean()),
                      "test_cost":result["fp"]*fp_cost+result["fn"]*fn_cost,"test_no_review_cost":int(test_y.sum())*fn_cost},
            "holdout":result,"models":model_rows,"curves":{"pr":compact_curve(re,pr),"roc":compact_curve(fpr,tpr)},
            "calibration":[{"predicted":float(r.prob),"observed":float(r.actual),"count":int(r["count"])} for _,r in calib.iterrows()],
            "importance":sorted(importance,key=lambda x:-x["ap_drop"]),"runtime_seconds":round(time.time()-started,1)}
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    joblib.dump(bundle,out/"model.joblib",compress=3)
    (out/"report.json").write_text(json.dumps(report,indent=2))
    # Example batch deliberately drawn from holdout; labels retained only for offline evaluation.
    test.sample(min(500,len(test)),random_state=seed).sort_values("timestamp").to_csv(out/"holdout_sample.csv",index=False)
    print(json.dumps(result,indent=2));print("Saved model, evaluation and holdout sample in",out)
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--csv",help="Optional validated labelled CSV with the supplied feature schema")
    p.add_argument("--rows",type=int,default=40000);p.add_argument("--seed",type=int,default=73)
    p.add_argument("--out",default="artifacts")
    p.add_argument("--fp-cost",type=float,default=8.);p.add_argument("--fn-cost",type=float,default=300.)
    p.add_argument("--max-review-rate",type=float,default=.15,help="Maximum review fraction on policy-validation split")
    a=p.parse_args()
    if not 0<a.max_review_rate<=1: p.error("Max review rate must be between 0 and 1")
    if a.fp_cost<=0 or a.fn_cost<=0:
        p.error("Costs must be positive illustrative units.")
    df=pd.read_csv(a.csv) if a.csv else generate(a.rows,a.seed)
    train(df,a.out,"custom CSV" if a.csv else "synthetic",a.fp_cost,a.fn_cost,a.seed,a.max_review_rate)

if __name__=="__main__": main()
