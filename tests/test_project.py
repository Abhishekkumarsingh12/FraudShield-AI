import os,tempfile,unittest
from pathlib import Path
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from fraudshield.schema import DEFAULT,RAW,engineer,validate
from fraudshield.data import generate,audit
from fraudshield.model import probabilities,score,drift_report
from fraudshield.train import choose_threshold
from fraudshield.store import Store

class SchemaTest(unittest.TestCase):
    def test_determinism(self):
        pd.testing.assert_frame_equal(generate(300,11),generate(300,11))
    def test_validation(self):
        for override in [{"amount":-1},{"hour":24},{"new_device":.4},{"txn_count_1h":20},{"amount":float("nan")}]:
            with self.assertRaises(ValueError): validate([dict(DEFAULT,**override)])
    def test_features_no_label(self):
        x=engineer([dict(DEFAULT,is_fraud=1,transaction_id="ID")])
        self.assertEqual(x.shape,(1,16)); self.assertNotIn("is_fraud",x)
    def test_audit_duplicates(self):
        df=generate(10);df.loc[1,"transaction_id"]=df.loc[0,"transaction_id"]
        with self.assertRaises(ValueError): audit(df)
    def test_threshold_capacity(self):
        y=np.array([0,1,0,1,0,0]);p=np.array([.1,.9,.8,.7,.4,.2])
        t,_=choose_threshold(y,p,1,20,.34)
        self.assertLessEqual((p>=t).mean(),.34)

class IntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        import fraudshield.api as api
        api.DB=Path(cls.temp.name)/"test.sqlite3"; api.store.cache_clear()
        cls.module=api;cls.client=TestClient(api.app);cls.model=api.load_model()
    @classmethod
    def tearDownClass(cls):
        cls.client.close();cls.module.store.cache_clear();cls.temp.cleanup()
    def test_end_to_end(self):
        res=self.client.post("/api/predict",json={"transaction":DEFAULT,"save_case":True})
        self.assertEqual(res.status_code,200,res.text);r=res.json()
        self.assertTrue(0<=r["probability"]<=1)
        self.assertIn(r["band"],["LOW","MEDIUM","HIGH"])
        self.assertIn("model estimate",r["ai_summary"])
        self.assertGreater(len(r["factors"]),0)
        cid=r["case_id"]
        reviewed=self.client.post(f"/api/cases/{cid}/review",json={"status":"INCONCLUSIVE"})
        self.assertEqual(reviewed.status_code,200,reviewed.text)
        self.assertEqual(reviewed.json()["status"],"INCONCLUSIVE")
        history=self.client.get(f"/api/cases/{cid}").json()["events"]
        self.assertEqual(len(history),2)
    def test_bad_requests(self):
        self.assertEqual(self.client.post("/api/predict",json={"transaction":{**DEFAULT,"cvv":123}}).status_code,422)
        self.assertEqual(self.client.post("/api/predict",json={"transaction":dict(DEFAULT,amount=-4)}).status_code,422)
        self.assertEqual(self.client.get("/api/cases/nope").status_code,404)
    def test_batch_and_drift(self):
        df=generate(110);res=self.client.post("/api/batch",json={"csv":df.to_csv(index=False),"save_cases":False})
        self.assertEqual(res.status_code,200,res.text)
        d=res.json();self.assertEqual(len(d["rows"]),110);self.assertEqual(len(d["drift"]),len(RAW))
        self.assertTrue(all(x["case_id"] is None for x in d["rows"]))
    def test_probabilities_and_report(self):
        x=generate(30)
        p=probabilities(self.model,x);self.assertTrue(np.isfinite(p).all());self.assertTrue(((p>=0)&(p<=1)).all())
        report=self.client.get("/api/report").json()
        self.assertEqual(report["model_version"],self.model["version"])
        self.assertEqual(sum(report["holdout"][x] for x in ("tp","fp","tn","fn")),report["splits"][-1]["rows"])
        self.assertLessEqual(report["policy"]["validation_review_rate"],report["policy"]["max_validation_review_rate"])
        for model in [report["holdout"],*report["models"]]:
            total=sum(model[k] for k in ("tp","tn","fp","fn"))
            self.assertAlmostEqual(model["accuracy"],(model["tp"]+model["tn"])/total)
            self.assertAlmostEqual(model["f1"],2*model["tp"]/max(1,2*model["tp"]+model["fp"]+model["fn"]))
    def test_ui_and_schema(self):
        root=self.client.get("/");self.assertEqual(root.status_code,200);self.assertIn("FraudShield",root.text)
        self.assertEqual(self.client.get("/static/app.js").status_code,200)
        self.assertEqual(len(self.client.get("/api/schema").json()["fields"]),12)
if __name__=="__main__": unittest.main()
