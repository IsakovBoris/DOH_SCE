from pathlib import Path
import sys,unittest
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import numpy as np
import pandas as pd
from doh_detection.author16 import (FEATURES,AuthorPreprocessor,frame_groups,
 cohort_plan,bootstrap_rate,metric_row,oracle_f1_threshold,exact_input_overlap,attack_score_index)

def normal(n=100):
    rng=np.random.default_rng(7)
    frame=pd.DataFrame(rng.uniform(1,10,(n,16)),columns=FEATURES)
    frame["group16"]=frame_groups(frame)
    frame["kind"]="benign";frame["missing_input"]=False
    frame["row_id"]=[f"n:{i}" for i in range(n)]
    return frame

class Author16Tests(unittest.TestCase):
    def test_train_only_preprocessing_retains_schema(self):
        train=normal(30);held=normal(10)
        held.loc[0,"bytes_out"]=1e12;held.loc[1,"av_pkt_size_in"]=np.nan
        original=train.copy(deep=True)
        prep=AuthorPreprocessor().fit(train)
        low=prep.scaler_.data_min_.copy();med=prep.imputer_.statistics_.copy()
        result=prep.transform(held)
        self.assertEqual(result.shape,(10,16));self.assertTrue(np.isfinite(result).all())
        self.assertGreater(result[0,0],1)
        np.testing.assert_array_equal(low,prep.scaler_.data_min_)
        np.testing.assert_array_equal(med,prep.imputer_.statistics_)
        pd.testing.assert_frame_equal(original,train)
    def test_unique_folds_have_exact_sizes_and_no_groups_cross(self):
        data=pd.concat([normal(100),normal(100).iloc[:20]],ignore_index=True)
        plans=cohort_plan(data,42,"unique16",50,10,5)
        tests=[]
        for part in plans:
            self.assertEqual(len(part["train"]),40);self.assertEqual(len(part["test"]),10)
            tests.extend(part["test"])
            a,b,c=[set(data.loc[part[k],"group16"]) for k in ["train","test","calibration"]]
            self.assertFalse(a&b or a&c or b&c)
        self.assertEqual(len(set(tests)),50)
    def test_row_protocol_admits_but_reports_duplicate_groups(self):
        data=pd.concat([normal(100)]*4,ignore_index=True)
        parts=cohort_plan(data,42,"paper_rows",100,10,5)
        self.assertTrue(any(p["raw32_train_test_shared_groups"]>0 for p in parts))
    def test_small_source_refused(self):
        with self.assertRaises(ValueError):cohort_plan(normal(20),42,"unique16",20,10,5)
    def test_repeated_attack_groups_keep_flow_weighting(self):
        result=bootstrap_rate([1,1,1,0],["a","a","a","b"],500,42)
        self.assertEqual(result["estimate"],.75);self.assertEqual(result["groups"],2)
        self.assertGreaterEqual(result["low"],0);self.assertLessEqual(result["high"],1)
    def test_degenerate_interval_flagged(self):
        self.assertTrue(bootstrap_rate([0,0],["a","b"],100,42)["degenerate"])
    def test_oracle_threshold_ties_respect_strict_comparison(self):
        b=np.array([0.,.1,.4]);a=np.array([.4,.5,.5])
        t=oracle_f1_threshold(b,a)
        row=metric_row(b,a,t,np.arange(3),np.arange(3))
        scores=np.r_[b,a]
        candidates=[np.nextafter(v,-np.inf) for v in np.unique(scores)]+[scores.max()]
        self.assertAlmostEqual(row["f1"],max(metric_row(b,a,v,np.arange(3),np.arange(3))["f1"] for v in candidates))
    def test_model_input_overlap_is_exact(self):
        a=np.array([[0.,1.],[-0.,2.]])
        b=np.array([[0.,2.],[1.,1.]])
        self.assertEqual(exact_input_overlap(a,b),1)
    def test_attack_score_lookup_retains_distinctions_exposed_by_scaling(self):
        train=normal(3)
        train.loc[:,"bytes_out"]=[1e9,1e9+1,1e9+2]
        frame=train.iloc[[0,1,1]].copy().reset_index(drop=True)
        frame.loc[:,FEATURES[1:]]=train.iloc[0][FEATURES[1:]].to_numpy()
        frame["group16"]=frame_groups(frame)
        frame["exact_group16"]=frame_groups(frame,dtype=np.float64)
        self.assertEqual(frame.group16.nunique(),1)
        unique,indices=attack_score_index(frame)
        self.assertEqual(len(unique),2)
        prep=AuthorPreprocessor().fit(train)
        self.assertFalse(np.array_equal(prep.transform(frame)[0],prep.transform(frame)[1]))
        np.testing.assert_array_equal(prep.transform(frame),prep.transform(unique)[indices])

    def test_raw_float32_groups_conservative(self):
        frame=normal(3)
        frame.loc[1,FEATURES]=frame.loc[0,FEATURES]
        frame.loc[1,"bytes_out"]+=1e-12
        groups=frame_groups(frame)
        self.assertEqual(groups[0],groups[1])
if __name__=="__main__":unittest.main()
