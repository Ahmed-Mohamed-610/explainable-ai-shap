import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from audit import metrics, group_metrics, class_one, load_archive, FEATURES

ROOT = Path(__file__).resolve().parents[1]

class AuditTests(unittest.TestCase):
    def test_perfect_metrics(self):
        result=metrics([0,1,0,1],[.05,.95,.25,.75])
        self.assertEqual(result["accuracy"],1)
        self.assertEqual(result["balanced_accuracy"],1)
        self.assertEqual(result["roc_auc"],1)
        self.assertLess(result["brier"],.1)

    def test_threshold_boundary(self):
        self.assertEqual(metrics([0,1],[.49,.50])["accuracy"],1)

    def test_group_gaps(self):
        g=group_metrics([0,1,0,1],[.1,.4,.4,.8],[0,0,1,1])
        self.assertEqual(g["Female"]["n"],2)
        self.assertEqual(g["gap"]["prediction_rate"],.5)
        self.assertEqual(g["gap"]["tpr"],1)

    def test_group_missing_rejected(self):
        with self.assertRaises(ValueError):
            group_metrics([0,1],[.1,.8],[0,0])

    def test_archive_checksum_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"adult.zip"; p.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError,"checksum"):
                load_archive(p)

    def test_shap_reconstructs_forest_on_synthetic_data(self):
        rng=np.random.default_rng(42)
        x=pd.DataFrame(rng.normal(size=(100,len(FEATURES))),columns=FEATURES)
        y=(x[FEATURES[0]]+x[FEATURES[1]]>0).astype(int)
        forest=RandomForestClassifier(n_estimators=10,max_depth=3,random_state=42).fit(x,y)
        s, error=class_one(shap.TreeExplainer(forest),x.iloc[:12],forest.predict_proba(x.iloc[:12])[:,1])
        self.assertEqual(s.values.shape,(12,5))
        self.assertLess(error,1e-6)

    def test_committed_aggregate_report(self):
        r=json.loads((ROOT/"results/audit.json").read_text())
        self.assertEqual(r["source"]["train"],32561)
        self.assertEqual(r["source"]["test"],16281)
        self.assertEqual(r["source"]["shap_sample"],800)
        for model in r["models"].values():
            self.assertEqual(sum(model["groups"][g]["n"] for g in ["Female","Male"]),16281)
        self.assertNotIn("Recorded sex",r["shap"]["Forest without sex"]["mean_abs"])
        self.assertLess(r["shap"]["Forest"]["max_additivity_error"],1e-6)

    def test_report_no_individual_records(self):
        r=json.loads((ROOT/"results/audit.json").read_text())
        self.assertEqual(set(r),{"title","method","source","versions","models","shap"})
        self.assertEqual(len(r["models"]),4)
        self.assertNotIn("predictions",r)
        self.assertNotIn("rows",r)

if __name__=="__main__":
    unittest.main()
