import tempfile,unittest
from pathlib import Path
from fastapi.testclient import TestClient
from fraudshield import api
from fraudshield.schema import DEFAULT

class PublicDemoTest(unittest.TestCase):
    def test_two_visitors_are_isolated(self):
        with tempfile.TemporaryDirectory() as td:
            old_mode,old_root=api.PUBLIC_DEMO,api.SESSION_ROOT
            api.PUBLIC_DEMO=True;api.SESSION_ROOT=Path(td)
            api.session_store.cache_clear()
            try:
                with TestClient(api.app,base_url="https://testserver") as a, TestClient(api.app,base_url="https://testserver") as b:
                    r=a.post("/api/predict",json={"transaction":DEFAULT,"save_case":True})
                    self.assertEqual(r.status_code,200,r.text)
                    case_id=r.json()["case_id"]
                    self.assertEqual(a.get("/api/cases").json()["stats"]["total"],1)
                    self.assertEqual(b.get("/api/cases").json()["stats"]["total"],0)
                    self.assertEqual(b.get("/api/cases/"+case_id).status_code,404)
                    self.assertEqual(b.post("/api/cases/"+case_id+"/review",json={"status":"INCONCLUSIVE"}).status_code,404)
                    self.assertEqual(a.get("/api/cases/"+case_id).status_code,200)
                    self.assertIn("no-store",a.get("/api/cases").headers["cache-control"])
            finally:
                api.PUBLIC_DEMO=old_mode;api.SESSION_ROOT=old_root;api.session_store.cache_clear()

if __name__=="__main__": unittest.main()
