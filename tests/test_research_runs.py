from __future__ import annotations
import unittest
import tempfile
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from doh_detection.schema import FEATURE_COLUMNS
from doh_detection.research_runs import add_validation_roles, save_shared_splits, diagnostic_candidates
from doh_detection.train import train_model
from doh_detection.evaluate import evaluate_model
from doh_detection.preprocess import fit_preprocessor, transform_features, FlowPreprocessor, transform_bundle

ROOT=Path(__file__).resolve().parents[1]

def fixture():
    n=18
    data=pd.DataFrame({c:np.arange(n,dtype=float)+1 for c in FEATURE_COLUMNS})
    data["binary_label"]=[0]*10+[1]*8
    data["family"]=["normal"]*10+["dns2tcp"]*4+["iodine"]*4
    data["dataset"]="CIRA"
    data["attack_status"]=["benign"]*10+["known"]*8
    data["split"]=["train"]*4+["validation"]*4+["test"]*2+["train"]*2+["test"]*2+["train"]*2+["test"]*2
    data["session_id"]=[f"s{i}" for i in range(n)]
    data["SourceIP"]="192.0.2.1";data["DestinationIP"]="192.0.2.2"
    data["SourcePort"]=range(20000,20000+n);data["DestinationPort"]=443
    data["TimeStamp"]=[f"2020/1/1 00:{i:02d}" for i in range(n)]
    data["FlowBytesSent"]=data.Duration*100
    data["FlowBytesReceived"]=data.Duration*200
    data["FlowSentRate"]=100.;data["FlowReceivedRate"]=200.
    return data

class ResearchRunTests(unittest.TestCase):
    def test_shared_test_and_disjoint_validation_roles(self):
        with tempfile.TemporaryDirectory(dir=ROOT/".runtime/tmp") as t:
            supervised,anomaly=save_shared_splits(fixture(),Path(t)/"splits",42)
            pd.testing.assert_series_equal(supervised.loc[supervised.split.eq("test"),"canonical_row_id"],
                                           anomaly.loc[anomaly.split.eq("test"),"canonical_row_id"])
            self.assertTrue(anomaly.loc[anomaly.split.ne("test"),"binary_label"].eq(0).all())
            self.assertEqual(set(supervised.loc[supervised.split.eq("validation"),"validation_role"]),{"selection","calibration"})
    def test_model_v2_roundtrip_and_no_overwrite(self):
        with tempfile.TemporaryDirectory(dir=ROOT/".runtime/tmp") as t:
            root=Path(t);save_shared_splits(fixture(),root/"splits",42)
            split=root/"splits/supervised_baseline_splits.parquet"
            artifact=train_model("random_forest",split_path=split,output_dir=root/"models",
                config={"models":{"random_forest":{"n_estimators":3}}})
            report=evaluate_model(artifact,split_path=split,output_dir=root/"evaluation")
            self.assertEqual(report["metrics"]["overall"]["rows"],6)
            with self.assertRaises(FileExistsError):
                train_model("random_forest",split_path=split,output_dir=root/"models",config={})
            with self.assertRaises(FileExistsError):
                evaluate_model(artifact,split_path=split,output_dir=root/"evaluation")
    def test_legacy_preprocessing_compatible(self):
        data=fixture();imputer,scaler=fit_preprocessor(data,scale=True)
        old=transform_features(data,imputer,scaler)
        new=FlowPreprocessor("baseline",scale=True).fit(data).transform(data)
        np.testing.assert_allclose(old,new)
        np.testing.assert_allclose(old,transform_bundle(data,{"format_version":1,"imputer":imputer,"scaler":scaler}))
    def test_diagnostic_controls_and_grid(self):
        candidates=diagnostic_candidates({})
        self.assertEqual(len(candidates),17)
        baseline=[x for x in candidates if x[0].startswith("baseline_lr")]
        self.assertEqual(len(baseline),3)
        self.assertEqual({x[2]["batch_size"] for x in baseline},{256})
        self.assertEqual({tuple(x[2]["embedding_dims"]) for x in baseline},{(8,)})
if __name__=="__main__":unittest.main()
