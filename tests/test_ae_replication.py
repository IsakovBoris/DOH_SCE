from __future__ import annotations
import sys,unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from doh_detection.ae_replication import ReplicationPreprocessor,partition_inputs,input_equality_audit,endpoint_candidate
from doh_detection.schema import FEATURE_COLUMNS

def frame(n=8):
    data=pd.DataFrame({c:np.arange(n,dtype=float)+1 for c in FEATURE_COLUMNS})
    data["SourceIP"]="192.168.1.2";data["DestinationIP"]="8.8.8.8"
    data["family"]="normal";data["dataset"]="CIRA";data["binary_label"]=0
    data["split"]="train";data["validation_role"]="not_validation"
    return data

class ReplicationPreprocessorTests(unittest.TestCase):
    def test_minmax_is_train_only_and_unclipped(self):
        train=frame();test=frame(2);test.loc[1,"Duration"]=1e9
        prep=ReplicationPreprocessor("minmax").fit(train)
        minimum=prep.scaler_.data_min_.copy();maximum=prep.scaler_.data_max_.copy()
        result=prep.transform(test)
        self.assertGreater(result.loc[1,"Duration"],1)
        np.testing.assert_array_equal(prep.scaler_.data_min_,minimum)
        np.testing.assert_array_equal(prep.scaler_.data_max_,maximum)
        self.assertEqual(prep.range_report(test)["rows_outside_training_range"],1)
    def test_clipping_is_explicit_separate_variant(self):
        train=frame();test=frame(2);test.loc[1,"Duration"]=1e9
        prep=ReplicationPreprocessor("minmax",clip=True).fit(train)
        self.assertEqual(prep.transform(test).loc[1,"Duration"],1)
        self.assertEqual(prep.range_report(test)["rows_outside_training_range"],1)
    def test_undefined_statistics_and_legitimate_skew(self):
        train=frame();train.loc[0,"ResponseTimeTimeVariance"]=-1
        train.loc[0,"PacketLengthSkewFromMedian"]=-1
        before=train.copy(deep=True)
        prep=ReplicationPreprocessor(undefined_indicators=True).fit(train)
        represented=prep._represent(train)
        self.assertTrue(pd.isna(represented.loc[0,"ResponseTimeTimeVariance"]))
        self.assertEqual(represented.loc[0,"ResponseTimeTimeVariance_undefined"],1)
        self.assertEqual(represented.loc[0,"PacketLengthSkewFromMedian"],-1)
        self.assertTrue(np.isfinite(prep.transform(train).to_numpy()).all())
        pd.testing.assert_frame_equal(train,before)
    def test_constant_columns_finite(self):
        train=frame();train["Duration"]=1
        for scaling in ("standard","minmax"):
            prep=ReplicationPreprocessor(scaling).fit(train)
            self.assertTrue(np.isfinite(prep.transform(train).to_numpy()).all())
    def test_transformed_identity_cross_partition_rejected(self):
        train=frame(2);prep=ReplicationPreprocessor().fit(train)
        with self.assertRaisesRegex(ValueError,"cross development"):
            input_equality_audit({"train":train,"selection":train.copy()},prep)
    def test_endpoints_include_reverse_direction_and_ambiguity(self):
        data=frame(3);data.loc[1,["SourceIP","DestinationIP"]]=["8.8.8.8","192.168.1.2"]
        data.loc[2,["SourceIP","DestinationIP"]]=["192.168.1.2","192.168.1.3"]
        self.assertEqual(endpoint_candidate(data).tolist(),["8.8.8.8","8.8.8.8","ambiguous"])

class DevelopmentGateTests(unittest.TestCase):
    def _parts(self):
        benign=frame(5)
        benign["split"]=["train","validation","validation","rate_validation","train"]
        benign["validation_role"]=["not_validation","selection","calibration","not_validation","not_validation"]
        attacks=frame(3);attacks["split"]="validation";attacks["family"]=["dns2tcp","dnscat2","iodine"];attacks["binary_label"]=1
        return benign,attacks
    def test_development_roles_have_required_rows(self):
        benign,attacks=self._parts();parts=partition_inputs(benign,attacks)
        self.assertEqual(len(parts["train"]),2)
        self.assertEqual(len(parts["known_attack_development"]),3)
    def test_final_test_is_forbidden(self):
        benign,attacks=self._parts();benign.loc[0,"split"]="test"
        with self.assertRaisesRegex(ValueError,"Final test"):
            partition_inputs(benign,attacks)
    def test_external_unseen_attack_is_forbidden(self):
        benign,attacks=self._parts();attacks.loc[0,"family"]="dnstt"
        with self.assertRaisesRegex(ValueError,"known CIRA"):
            partition_inputs(benign,attacks)
    def test_attack_test_row_is_forbidden(self):
        benign,attacks=self._parts();attacks.loc[0,"split"]="test"
        with self.assertRaisesRegex(ValueError,"validation"):
            partition_inputs(benign,attacks)

if __name__=="__main__":unittest.main()
