"""FastAPI service and dashboard. Bind to localhost for this educational demo."""
from __future__ import annotations
import io,json,os,hmac,secrets,hashlib,time,shutil,threading,re
from functools import lru_cache
from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI,HTTPException,Query,Request,Response,Header
from fastapi.responses import FileResponse,JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from .schema import RAW, SCHEMA, DEFAULT, validate
from .model import score, probabilities, decision, drift_report
from .store import Store, CaseLimitExceeded, EventConflict, EventRateLimit
from .live import LiveEvent, DemoEvent, synthetic_event, normalize_event, evaluate_live

ROOT=Path(__file__).resolve().parents[1]
ART=Path(os.environ.get("FRAUDSHIELD_ARTIFACTS",ROOT/"artifacts"))
DB=Path(os.environ.get("FRAUDSHIELD_DB",ROOT/"data"/"cases.sqlite3"))
app=FastAPI(title="FraudShield AI",version="1.1.0",description="Educational risk scoring, local explanations and analyst feedback. Not a payment authorization service.")
app.mount("/static",StaticFiles(directory=ROOT/"web"),name="static")
# Public portfolio mode: isolated, temporary visitor journals. Never share the
# original single-user SQLite journal with anonymous internet visitors.
PUBLIC_DEMO=os.environ.get("FRAUDSHIELD_PUBLIC_DEMO","0")=="1"
SESSION_ROOT=Path(os.environ.get("FRAUDSHIELD_SESSION_ROOT","/tmp/fraudshield-sessions"))
SESSION_KEY=secrets.token_bytes(32)
SESSION_COOKIE="fraudshield_demo"
SESSION_TTL=86400
SESSION_LOCK=threading.Lock()
# Disabled by default and never exposed by the anonymous public demo.
INGEST_KEY=os.environ.get("FRAUDSHIELD_INGEST_KEY", "")

def signed_session(ident):
    return ident+"."+hmac.new(SESSION_KEY,ident.encode(),hashlib.sha256).hexdigest()

def session_id(cookie):
    if not cookie: return None
    ident,sep,_=cookie.partition(".")
    if not sep or not re.fullmatch(r"[0-9a-f]{32}",ident): return None
    return ident if hmac.compare_digest(cookie,signed_session(ident)) else None

@app.middleware("http")
async def visitor_session(request: Request, call_next):
    if not PUBLIC_DEMO:
        return await call_next(request)
    if request.method=="POST":
        try:
            if int(request.headers.get("content-length","0"))>2_200_000:
                return JSONResponse({"detail":"Request is too large for this public demo."},status_code=413)
        except ValueError:
            return JSONResponse({"detail":"Invalid content length."},status_code=400)
    if not (request.url.path.startswith("/api/cases") or request.url.path in ("/api/predict","/api/batch","/api/live/demo","/api/live/events")):
        return await call_next(request)
    ident=session_id(request.cookies.get(SESSION_COOKIE))
    with SESSION_LOCK:
        SESSION_ROOT.mkdir(parents=True,exist_ok=True,mode=0o700)
        now=time.time()
        if ident is None or not (SESSION_ROOT/ident).is_dir():
            # Remove only expired, app-owned demo session directories.
            for item in SESSION_ROOT.iterdir():
                if item.is_dir() and re.fullmatch(r"[0-9a-f]{32}",item.name) and now-item.stat().st_mtime>SESSION_TTL:
                    shutil.rmtree(item)
            if sum(x.is_dir() for x in SESSION_ROOT.iterdir())>=512:
                return JSONResponse({"detail":"Demo workspace capacity reached. Try again later."},status_code=503)
            ident=secrets.token_hex(16)
            (SESSION_ROOT/ident).mkdir(mode=0o700)
        os.utime(SESSION_ROOT/ident,None)
    request.state.demo_session=ident
    response=await call_next(request)
    response.set_cookie(SESSION_COOKIE,signed_session(ident),max_age=SESSION_TTL,httponly=True,secure=True,samesite="strict")
    response.headers["Cache-Control"]="private, no-store"
    return response

@app.exception_handler(CaseLimitExceeded)
async def case_limit_handler(request: Request,exc):
    return JSONResponse({"detail":str(exc)},status_code=429)


@lru_cache
def load_model():
    p=ART/"model.joblib"
    if not p.exists(): raise HTTPException(503,"Train the model first: python -m fraudshield.train")
    # Load only locally generated or explicitly trusted model artifacts.
    return joblib.load(p)

@lru_cache
def store(): return Store(DB)

@lru_cache(maxsize=256)
def session_store(path):
    return Store(path,max_cases=2000,max_live_events=2000)

def case_store(request):
    return session_store(SESSION_ROOT/request.state.demo_session/"cases.sqlite3") if PUBLIC_DEMO else store()


def clean_rows(rows):
    try: return validate(rows)
    except (ValueError,TypeError) as e: raise HTTPException(422,str(e)) from e

def result_for_many(bundle,df):
    probs=probabilities(bundle,df)
    results=[]
    for p in probs:
        band,action=decision(p,bundle)
        results.append({"probability":round(float(p),6),"risk_score":round(float(p)*100,2),
                        "band":band,"action":action,"factors":[],
                        "ai_summary":f"Estimated fraud probability: {p:.1%}. {action}. Score is not proof of fraud.",
                        "model_version":bundle["version"]})
    return results

class PredictRequest(BaseModel):
    transaction: dict[str,float]
    save_case: bool=True

class BatchRequest(BaseModel):
    csv: str
    save_cases: bool=True

class ReviewRequest(BaseModel):
    status: str

@app.get("/",include_in_schema=False)
def dashboard(): return FileResponse(ROOT/"web"/"index.html")

@app.get("/api/health")
def health():
    if not (ART/"model.joblib").exists(): raise HTTPException(503,"Model artifact unavailable")
    return {"status":"ready","demo":True,"public_demo":PUBLIC_DEMO}

@app.get("/api/schema")
def schema():
    return {"fields":[dict(name=k,min=v[0],max=v[1],label=v[2],integer=v[3],default=DEFAULT[k]) for k,v in SCHEMA.items()]}

@app.get("/api/report")
def report():
    path=ART/"report.json"
    if not path.exists(): raise HTTPException(503,"No evaluation report. Train model first.")
    return json.loads(path.read_text())

@app.post("/api/predict")
def predict(req:PredictRequest,request:Request):
    if set(req.transaction)!=set(RAW): raise HTTPException(422,"Transaction must contain exactly the documented feature names; no personal data.")
    df=clean_rows([req.transaction]);bundle=load_model()
    r=score(bundle,df)
    if req.save_case: r["case_id"]=case_store(request).save(df.iloc[0].to_dict(),r)
    return r

@app.post("/api/batch")
def batch(req:BatchRequest,request:Request):
    if len(req.csv)>2_000_000: raise HTTPException(413,"CSV exceeds 2 MB demo limit")
    try: raw=pd.read_csv(io.StringIO(req.csv))
    except (ValueError,pd.errors.ParserError) as e: raise HTTPException(422,"Invalid CSV") from e
    if len(raw)==0 or len(raw)>1000: raise HTTPException(422,"Supply 1 to 1000 transactions")
    # Extra columns, including IDs and labels in a holdout sample, are not retained.
    df=clean_rows(raw);bundle=load_model()
    results=result_for_many(bundle,df)
    ids=case_store(request).save_many(list(zip(df.to_dict("records"),results))) if req.save_cases else [None]*len(results)
    return {"rows":[dict(row_number=i+1,case_id=ids[i],**r) for i,r in enumerate(results)],
            "drift":drift_report(bundle,df) if len(df)>=100 else [],
            "drift_note":"Descriptive PSI only; minimum 100 rows, small samples can be unstable."}

@app.get("/api/cases")
def cases(request:Request,limit:int=Query(200,ge=1,le=1000),band:str|None=None,status:str|None=None):
    journal=case_store(request)
    return {"cases":journal.list(limit,band,status),"stats":journal.stats()}

@app.get("/api/cases/{case_id}")
def case(case_id:str,request:Request):
    data=case_store(request).get(case_id)
    if data is None: raise HTTPException(404,"Case not found")
    # Explain a batch result on demand only when model versions agree.
    if not data["result"]["factors"] and data["model_version"]==load_model()["version"]:
        data["result"]=score(load_model(),pd.DataFrame([data["features"]]))
    return data

@app.post("/api/cases/{case_id}/review")
def review(case_id:str,req:ReviewRequest,request:Request):
    try: data=case_store(request).review(case_id,req.status)
    except ValueError as e: raise HTTPException(422,str(e)) from e
    if data is None: raise HTTPException(404,"Case not found")
    return data

@app.get("/api/sample")
def sample():
    path=ART/"holdout_sample.csv"
    if not path.exists(): raise HTTPException(404,"Train model first.")
    return FileResponse(path,filename="holdout_sample.csv",media_type="text/csv")


def process_live(event,request,source):
    try:
        ident,occurred,df=normalize_event(event)
    except (ValueError,TypeError) as e:
        raise HTTPException(422,str(e)) from e
    journal=case_store(request);features=df.iloc[0].to_dict()
    try:
        existing=journal.lookup_live(ident,occurred,features,source)
        if existing:
            return dict(existing,replayed=True),False
        result,latency=evaluate_live(load_model(),df)
        row,created=journal.record_live(ident,occurred,features,source,result,latency,rate_limit=PUBLIC_DEMO and source=="synthetic")
    except EventConflict as e:
        raise HTTPException(409,str(e)) from e
    except EventRateLimit as e:
        raise HTTPException(429,str(e)) from e
    return dict(row,replayed=not created),created

@app.post("/api/live/ingest",status_code=201)
def live_ingest(event:LiveEvent,request:Request,response:Response,authorization:str|None=Header(default=None)):
    """Optional authenticated local source; exact numeric feature schema, no cardholder data."""
    if PUBLIC_DEMO or len(INGEST_KEY)<32:
        raise HTTPException(503,"External ingestion disabled. Use the local demo or configure a private ingestion key.")
    expected="Bearer "+INGEST_KEY
    if authorization is None or not hmac.compare_digest(authorization.encode(),expected.encode()):
        raise HTTPException(401,"Invalid ingestion credentials",headers={"WWW-Authenticate":"Bearer"})
    row,created=process_live(event,request,"external")
    if not created: response.status_code=200
    return row

@app.post("/api/live/demo",status_code=201)
def live_demo(req:DemoEvent,request:Request):
    """Generate exactly one synthetic transaction and score it immediately."""
    row,_=process_live(synthetic_event(req.scenario),request,"synthetic")
    return row

@app.get("/api/live/events")
def live_events(request:Request,response:Response,after:int|None=Query(default=None,ge=0),limit:int=Query(50,ge=1,le=100)):
    """Cursor-paginated live feed. Latest 50 on first load; then poll incrementally."""
    response.headers["Cache-Control"]="private, no-store"
    return case_store(request).live_feed(after,limit)
