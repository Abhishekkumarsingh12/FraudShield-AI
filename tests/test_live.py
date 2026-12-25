"""Integration tests against the actual trained model and SQLite live feed."""
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient
from fraudshield import api
from fraudshield.schema import DEFAULT
from fraudshield.live import synthetic_event


class LiveIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.old = (api.DB, api.PUBLIC_DEMO, api.SESSION_ROOT, api.INGEST_KEY)
        api.DB = Path(self.temp.name) / "local.sqlite3"
        api.PUBLIC_DEMO = False
        api.SESSION_ROOT = Path(self.temp.name) / "sessions"
        api.INGEST_KEY = "test-only-demo-key-" + "X" * 32
        api.store.cache_clear()
        api.session_store.cache_clear()
        self.client = TestClient(api.app)
        self.headers = {"Authorization": "Bearer " + api.INGEST_KEY}

    def tearDown(self):
        self.client.close()
        api.DB, api.PUBLIC_DEMO, api.SESSION_ROOT, api.INGEST_KEY = self.old
        api.store.cache_clear()
        api.session_store.cache_clear()
        self.temp.cleanup()

    def event(self, tx=None):
        return {"event_id": str(uuid4()), "occurred_at": datetime.now(timezone.utc).isoformat(),
                "transaction": tx or DEFAULT.copy()}

    def ingest(self, payload):
        return self.client.post("/api/live/ingest", json=payload, headers=self.headers)

    def test_authenticated_ingest_and_conflict(self):
        event = self.event(synthetic_event("stress").transaction)
        response = self.ingest(event)
        self.assertEqual(response.status_code, 201, response.text)
        r = response.json()
        self.assertIn(r["band"], ["MEDIUM", "HIGH"])
        self.assertTrue(r["case_id"])
        self.assertGreaterEqual(r["latency_ms"], 0)
        self.assertFalse(r["replayed"])
        retry = self.ingest(event)
        self.assertEqual(retry.status_code, 200, retry.text)
        self.assertTrue(retry.json()["replayed"])
        self.assertEqual(retry.json()["case_id"], r["case_id"])
        self.assertEqual(self.ingest(dict(event, transaction=dict(event["transaction"], amount=42))).status_code, 409)
        feed = self.client.get("/api/live/events").json()
        self.assertEqual(feed["stats"]["total"], 1)
        self.assertEqual(feed["stats"]["high"] + feed["stats"]["medium"], 1)
        self.assertEqual(feed["events"][0]["event_id"], event["event_id"])
        self.assertEqual(self.client.get("/api/cases").json()["stats"]["total"], 1)
        case = self.client.get("/api/cases/" + r["case_id"]).json()
        self.assertGreater(len(case["result"]["factors"]), 0)
        self.assertIn("Created from live event", case["events"][0]["note"])

    def test_concurrent_retries_are_atomic(self):
        event = self.event(synthetic_event("stress").transaction)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: self.ingest(event), range(2)))
        self.assertEqual(sorted(r.status_code for r in results), [200, 201])
        self.assertEqual(results[0].json()["case_id"], results[1].json()["case_id"])
        self.assertEqual(self.client.get("/api/live/events").json()["stats"]["total"], 1)
        self.assertEqual(self.client.get("/api/cases").json()["stats"]["total"], 1)

    def test_auth_and_validation(self):
        event = self.event()
        self.assertEqual(self.client.post("/api/live/ingest", json=event).status_code, 401)
        self.assertEqual(self.client.post("/api/live/ingest", json=event, headers={"Authorization":"Bearer wrong"}).status_code, 401)
        self.assertEqual(self.ingest(dict(event, transaction=dict(DEFAULT, cvv=123))).status_code, 422)
        self.assertEqual(self.ingest(dict(event, transaction=dict(DEFAULT, amount=-1))).status_code, 422)
        self.assertEqual(self.ingest(dict(event, occurred_at="2026-12-26T00:00:00")).status_code, 422)
        self.assertEqual(self.ingest(dict(event, card_number="demo-invalid")).status_code, 422)
        api.INGEST_KEY = ""
        self.assertEqual(self.ingest(event).status_code, 503)
        self.assertEqual(self.client.get("/api/live/events").json()["stats"]["total"], 0)

    def test_cursor_pagination_and_low_risk(self):
        before = self.client.get("/api/live/events").json()
        self.assertEqual(before["cursor"], 0)
        # The reference-like default should be low; compare serving score directly.
        payload = self.event()
        scored = self.ingest(payload).json()
        direct = self.client.post("/api/predict", json={"transaction": DEFAULT, "save_case": False}).json()
        self.assertEqual(scored["band"], direct["band"])
        self.assertAlmostEqual(scored["probability"], direct["probability"])
        if scored["band"] == "LOW":
            self.assertIsNone(scored["case_id"])
        for _ in range(2):
            self.assertEqual(self.ingest(self.event()).status_code, 201)
        page = self.client.get("/api/live/events?after=0&limit=2").json()
        self.assertTrue(page["has_more"])
        self.assertEqual(len(page["events"]), 2)
        last = self.client.get(f'/api/live/events?after={page["cursor"]}').json()
        self.assertEqual(len(last["events"]), 1)
        self.assertFalse(last["has_more"])
        self.assertEqual(last["stats"]["total"], 3)
        self.assertEqual(self.client.get(f'/api/live/events?after={last["cursor"]}').json()["events"], [])
        reset = self.client.get("/api/live/events?after=9999").json()
        self.assertTrue(reset["reset"])
        self.assertEqual(len(reset["events"]), 3)

    def test_public_demo_isolation_and_ingestion_disabled(self):
        api.PUBLIC_DEMO = True
        with TestClient(api.app,base_url="https://testserver") as a, TestClient(api.app,base_url="https://testserver") as b:
            self.assertEqual(a.get("/api/live/events").status_code, 200)
            r = a.post("/api/live/demo", json={"scenario":"stress"})
            self.assertEqual(r.status_code,201,r.text)
            self.assertEqual(r.json()["source"], "synthetic")
            self.assertTrue(r.json()["case_id"])
            self.assertEqual(a.get("/api/live/events").json()["stats"]["total"],1)
            self.assertEqual(b.get("/api/live/events").json()["stats"]["total"],0)
            self.assertEqual(b.get("/api/cases/"+r.json()["case_id"]).status_code,404)
            self.assertEqual(a.post("/api/live/ingest",json=self.event(),headers=self.headers).status_code,503)
            self.assertIn("no-store", a.get("/api/live/events").headers["cache-control"])

    def test_atomic_capacity_and_demo_rate_limits(self):
        from fraudshield.store import Store, CaseLimitExceeded, EventRateLimit
        from fraudshield.live import normalize_event, evaluate_live
        journal = Store(Path(self.temp.name)/"limited.sqlite3",max_live_events=1,max_cases=1)
        event = synthetic_event("stress")
        ident, occurred, df = normalize_event(event)
        result, latency = evaluate_live(api.load_model(),df)
        args = (ident,occurred,df.iloc[0].to_dict(),"synthetic",result,latency)
        saved,created = journal.record_live(*args,rate_limit=True)
        self.assertTrue(created)
        self.assertTrue(saved["case_id"])
        with self.assertRaises(CaseLimitExceeded):
            journal.record_live(str(uuid4()),*args[1:],rate_limit=True)
        self.assertEqual(journal.live_feed()["stats"]["total"],1)
        self.assertEqual(journal.stats()["total"],1)
        journal2 = Store(Path(self.temp.name)/"rate.sqlite3",max_live_events=3)
        journal2.record_live(*args,rate_limit=True)
        with self.assertRaises(EventRateLimit):
            journal2.record_live(str(uuid4()),*args[1:],rate_limit=True)
        self.assertEqual(journal2.live_feed()["stats"]["total"],1)
        self.assertEqual(journal2.stats()["total"],1)

    def test_simulator_invalid_scenario_and_ui(self):
        self.assertEqual(self.client.post("/api/live/demo",json={"scenario":"unknown"}).status_code,422)
        self.assertEqual(self.client.post("/api/live/demo",json={"scenario":"stress"}).status_code,201)
        html=self.client.get("/").text
        self.assertIn("Live fraud monitor",html)
        self.assertIn('id="live-start"',html)
        self.assertIn("/api/live/events",self.client.get("/static/app.js").text)


if __name__ == "__main__":
    unittest.main()
