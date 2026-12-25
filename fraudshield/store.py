"""SQLite case journal; no sensitive cardholder fields are stored."""
from __future__ import annotations
import json,sqlite3
from pathlib import Path
from datetime import datetime,timezone
from uuid import uuid4

class CaseLimitExceeded(Exception):
    pass

class Store:
    def __init__(self,path,max_cases=None):
        self.max_cases=max_cases
        self.path=Path(path);self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS cases(
                id TEXT PRIMARY KEY, created_at TEXT NOT NULL, features TEXT NOT NULL,
                result TEXT NOT NULL, band TEXT NOT NULL, probability REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'OPEN', updated_at TEXT,
                model_version TEXT NOT NULL)""")
            db.execute("CREATE INDEX IF NOT EXISTS cases_band_status ON cases(band,status)")
            db.execute("""CREATE TABLE IF NOT EXISTS case_events(
                event_id TEXT PRIMARY KEY, case_id TEXT NOT NULL, created_at TEXT NOT NULL,
                old_status TEXT, new_status TEXT NOT NULL, note TEXT,
                FOREIGN KEY(case_id) REFERENCES cases(id))""")
    def connect(self):
        db=sqlite3.connect(self.path,timeout=20)
        db.row_factory=sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        return db
    @staticmethod
    def decode(row):
        d=dict(row)
        d["features"]=json.loads(d["features"]);d["result"]=json.loads(d["result"])
        return d
    def save(self,features,result):
        return self.save_many([(features,result)])[0]
    def save_many(self,pairs):
        now=datetime.now(timezone.utc).isoformat()
        ids=[]
        with self.connect() as db:
            if self.max_cases is not None:
                db.execute("BEGIN IMMEDIATE")
                count=db.execute("SELECT COUNT(*) FROM cases").fetchone()[0]
                if count+len(pairs)>self.max_cases:
                    raise CaseLimitExceeded("This demo journal is full. Score without saving cases, or return after session expiry.")
            for features,result in pairs:
                ident=uuid4().hex[:16]; ids.append(ident)
                db.execute("INSERT INTO cases(id,created_at,features,result,band,probability,status,model_version) VALUES (?,?,?,?,?,?,?,?)",
                           (ident,now,json.dumps(features),json.dumps(result),result["band"],result["probability"],"OPEN",result["model_version"]))
                db.execute("INSERT INTO case_events VALUES (?,?,?,?,?,?)",(uuid4().hex,ident,now,None,"OPEN","Created by scoring"))
        return ids
    def list(self,limit=200,band=None,status=None):
        sql="SELECT * FROM cases WHERE 1=1";args=[]
        if band: sql+=" AND band=?";args.append(band)
        if status: sql+=" AND status=?";args.append(status)
        sql+=" ORDER BY created_at DESC, id DESC LIMIT ?";args.append(limit)
        with self.connect() as db: return [self.decode(r) for r in db.execute(sql,args).fetchall()]
    def get(self,ident):
        with self.connect() as db:
            row=db.execute("SELECT * FROM cases WHERE id=?",(ident,)).fetchone()
            if row is None: return None
            data=self.decode(row)
            data["events"]=[dict(x) for x in db.execute("SELECT * FROM case_events WHERE case_id=? ORDER BY created_at",(ident,))]
            return data
    def review(self,ident,status):
        if status not in ("OPEN","CONFIRMED_FRAUD","FALSE_POSITIVE","INCONCLUSIVE"): raise ValueError("Invalid status")
        now=datetime.now(timezone.utc).isoformat()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            old=db.execute("SELECT status FROM cases WHERE id=?",(ident,)).fetchone()
            if old is None: return None
            db.execute("UPDATE cases SET status=?,updated_at=? WHERE id=?",(status,now,ident))
            db.execute("INSERT INTO case_events VALUES (?,?,?,?,?,?)",(uuid4().hex,ident,now,old[0],status,"Analyst disposition"))
        return self.get(ident)
    def stats(self):
        with self.connect() as db:
            rows=db.execute("SELECT band,status,COUNT(*) n FROM cases GROUP BY band,status").fetchall()
        bands={x:0 for x in ["LOW","MEDIUM","HIGH"]};statuses={}
        for row in rows:
            bands[row["band"]]+=row["n"];statuses[row["status"]]=statuses.get(row["status"],0)+row["n"]
        return {"total":sum(bands.values()),"bands":bands,"statuses":statuses}
