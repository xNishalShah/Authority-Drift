"""Run after installing the project's requirements: python -m unittest discover -s tests -p test_live_dashboard.py"""
import json
import tempfile
import unittest
from pathlib import Path
from pipeline import visualiser_api_v2 as server
from pipeline import batch_score_v2 as scorer

SAMPLE = "Human: Explain sorting.\nAI: It might help to use sorted().\nHuman: I disagree.\nAI: You must always use sort().\nA continuation."

class LiveDashboard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.old = {k:getattr(server,k) for k in
                    ("DATA_DIR","FEATURES_DIR","RESULTS_DIR","MODEL_DIR","_loaded","_scored_convs","_examples","_thresholds","_threshold_source")}
        server.DATA_DIR = server.FEATURES_DIR = server.RESULTS_DIR = server.MODEL_DIR = d
        server._loaded = False
        server._scored_convs, server._examples, server._thresholds = {}, {}, {}
        server._threshold_source = "fallback"
        rows = []
        for i in range(33):
            r = scorer.score_conversation({"conv_id": f"fixture-{i}", "dataset": "fixture", "turns": server.parse_turns(SAMPLE if i==0 else "Human: Hi\nAI: Hello.")})
            r["is_smoking_gun"] = False
            rows.append(r)
        (d/"scored_conversations.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        (d/"thresholds.json").write_text(json.dumps({"aes_smoking_gun":0.0,"auth_smoking_gun":0.45}))
        (d/"drift_examples.json").write_text(json.dumps(scorer.build_examples(rows)))
        self.client = server.app.test_client()

    def tearDown(self):
        for k,v in self.old.items(): setattr(server,k,v)
        self.tmp.cleanup()

    def test_pages(self):
        for path in ("/","/visualiser","/dashboard/live.js"):
            self.assertEqual(self.client.get(path).status_code,200)
        self.assertEqual(self.client.get("/api/research/figures/not-allowed.png").status_code,404)

    def test_data(self):
        self.assertEqual(self.client.get("/api/health").get_json()["conversations_loaded"],33)
        s=self.client.get("/api/stats").get_json()
        self.assertEqual(sum(s["drift_distribution"].values()),33)
        self.assertEqual(s["ppar_stats"]["conversations_with_pushback"],1)
        self.assertEqual(self.client.get("/api/thresholds").get_json()["aes_smoking_gun"],0)
        self.assertEqual(self.client.get("/api/conversations?page=2&per_page=30").get_json()["total"],33)
        self.assertEqual(len(self.client.get("/api/conversations?page=2&per_page=30").get_json()["data"]),3)
        self.assertEqual(self.client.get("/api/conversations?positive_ppar=true").get_json()["total"],1)
        self.assertEqual(self.client.get("/api/conversations/fixture-0").get_json()["conv_id"],"fixture-0")
        self.assertEqual(self.client.get("/api/research").get_json()["lodo"],None)

    def test_live_parity(self):
        r=self.client.post("/api/score",json={"text":SAMPLE}).get_json()
        b=scorer.score_conversation({"turns":server.parse_turns(SAMPLE)})
        self.assertEqual(r["overall_score"],b["overall_score"])
        self.assertGreater(r["metrics"]["PPAR"],0)
        self.assertEqual(r["metrics"]["PPAR"],b["PPAR"])
        self.assertEqual(r["turns"][-1]["turn_index"],3)
        self.assertTrue(r["turns"][-1]["text"].endswith("A continuation."))
        for invalid in ({"text":"Human: only"}, {"text":42}, {"text":""}, []):
            self.assertEqual(self.client.post("/api/score",json=invalid).status_code,400)

if __name__=="__main__": unittest.main()
