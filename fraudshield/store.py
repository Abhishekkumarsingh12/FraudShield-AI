"""SQLite case journal; no sensitive cardholder fields are stored."""
from __future__ import annotations
import json,sqlite3
from pathlib import Path
from datetime import datetime,timezone,timedelta
from uuid import uuid4

class CaseLimitExceeded(Exception):
    pass

class EventConflict(Exception):
    pass

class EventRateLimit(Exception):
    pass

class Store:
    def __init__(self,path,max_cases=None,max_live_events=None):
        self.max_cases=max_cases
        self.max_live_events=max_live_events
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
            db.execute("""CREATE TABLE IF NOT EXISTS live_events(
                seq INTEGER PRIMARY KEY AUTOINCREMENT, event_id TEXT UNIQUE NOT NULL,
                occurred_at TEXT NOT NULL, received_at TEXT NOT NULL, source TEXT NOT NULL,
                features TEXT NOT NULL, result TEXT NOT NULL, latency_ms REAL NOT NULL,
                band TEXT NOT NULL, case_id TEXT REFERENCES cases(id))""")
            db.execute("CREATE INDEX IF NOT EXISTS live_events_received ON live_events(received_at)")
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
                ids.append(self._insert_case(db,features,result,now,"Created by scoring"))
        return ids
    @staticmethod
    def _insert_case(db,features,result,now,note):
        ident=uuid4().hex[:16]
        db.execute("INSERT INTO cases(id,created_at,features,result,band,probability,status,model_version) VALUES (?,?,?,?,?,?,?,?)",
                   (ident,now,json.dumps(features),json.dumps(result),result["band"],result["probability"],"OPEN",result["model_version"]))
        db.execute("INSERT INTO case_events VALUES (?,?,?,?,?,?)",(uuid4().hex,ident,now,None,"OPEN",note))
        return ident

    @staticmethod
    def _event_view(row):
        features=json.loads(row["features"]);result=json.loads(row["result"])
        return dict(seq=row["seq"],event_id=row["event_id"],occurred_at=row["occurred_at"],
                    received_at=row["received_at"],source=row["source"],amount=features["amount"],
                    probability=result["probability"],band=result["band"],action=result["action"],
                    model_version=result["model_version"],latency_ms=row["latency_ms"],case_id=row["case_id"])

    @classmethod
    def _replay(cls,row,occurred_at,features,source):
        if row["occurred_at"]!=occurred_at or json.loads(row["features"])!=features or row["source"]!=source:
            raise EventConflict("Event ID already exists with different content.")
        return cls._event_view(row)

    def lookup_live(self,event_id,occurred_at,features,source):
        with self.connect() as db:
            row=db.execute("SELECT * FROM live_events WHERE event_id=?",(event_id,)).fetchone()
            return self._replay(row,occurred_at,features,source) if row else None

    def record_live(self,event_id,occurred_at,features,source,result,latency_ms,rate_limit=False):
        # Atomic event idempotency, case creation and audit entry, including concurrent retries.
        now=datetime.now(timezone.utc).isoformat()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row=db.execute("SELECT * FROM live_events WHERE event_id=?",(event_id,)).fetchone()
            if row:
                return self._replay(row,occurred_at,features,source),False
            if self.max_live_events is not None:
                n=db.execute("SELECT COUNT(*) FROM live_events").fetchone()[0]
                if n>=self.max_live_events:
                    raise CaseLimitExceeded("Live demo event limit reached for this workspace.")
            if rate_limit:
                last=db.execute("SELECT received_at FROM live_events WHERE source='synthetic' ORDER BY seq DESC LIMIT 1").fetchone()
                if last and (datetime.fromisoformat(now)-datetime.fromisoformat(last[0])).total_seconds()<.5:
                    raise EventRateLimit("Demo traffic is limited to two events per second per workspace.")
            cid=None
            if result["band"] in ("MEDIUM","HIGH"):
                if self.max_cases is not None and db.execute("SELECT COUNT(*) FROM cases").fetchone()[0]>=self.max_cases:
                    raise CaseLimitExceeded("Demo investigation queue is full.")
                cid=self._insert_case(db,features,result,now,"Created from live event "+event_id)
            db.execute("INSERT INTO live_events(event_id,occurred_at,received_at,source,features,result,latency_ms,band,case_id) VALUES (?,?,?,?,?,?,?,?,?)",
                       (event_id,occurred_at,now,source,json.dumps(features,sort_keys=True),json.dumps(result),latency_ms,result["band"],cid))
            row=db.execute("SELECT * FROM live_events WHERE event_id=?",(event_id,)).fetchone()
            return self._event_view(row),True

    def live_feed(self,after=None,limit=50):
        cutoff=(datetime.now(timezone.utc)-timedelta(minutes=1)).isoformat()
        with self.connect() as db:
            db.execute("BEGIN")
            stat=db.execute("""SELECT COUNT(*) total, COALESCE(MAX(seq),0) latest_sequence,
                COALESCE(SUM(band='HIGH'),0) high, COALESCE(SUM(band='MEDIUM'),0) medium,
                COALESCE(SUM(band='LOW'),0) low, COALESCE(SUM(received_at>=?),0) last_minute,
                COALESCE(AVG(latency_ms),0) avg_latency_ms FROM live_events""",(cutoff,)).fetchone()
            reset=after is not None and after>stat["latest_sequence"]
            if after is None or reset:
                rows=list(reversed(db.execute("SELECT * FROM live_events ORDER BY seq DESC LIMIT ?",(limit,)).fetchall()))
                more=False
            else:
                rows=db.execute("SELECT * FROM live_events WHERE seq>? ORDER BY seq LIMIT ?",(after,limit+1)).fetchall()
                more=len(rows)>limit;rows=rows[:limit]
            cursor=rows[-1]["seq"] if rows else (0 if reset or after is None else after)
            stats=dict(stat);stats["avg_latency_ms"]=round(stats["avg_latency_ms"],2)
            return dict(events=[self._event_view(r) for r in rows],cursor=cursor,has_more=more,reset=reset,stats=stats)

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
