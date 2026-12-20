from __future__ import annotations
import unittest,sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from doh_detection.research_metrics import cluster_bootstrap_rate,research_metrics
class BootstrapTests(unittest.TestCase):
    def test_group_sizes_and_augmentation(self):
        values=np.array([1]+[0]*9);groups=np.array([0]+[1]*9)
        result=cluster_bootstrap_rate(values,groups,bootstrap_repetitions=2000,seed=7)
        self.assertEqual(result["estimate"],.1);self.assertEqual(result["clusters"],2)
        self.assertEqual((result["ci_lower"],result["ci_upper"]),(0,1))
        repeated=cluster_bootstrap_rate(np.repeat(values,20),np.repeat(groups,20),bootstrap_repetitions=2000,seed=7)
        self.assertEqual((result["estimate"],result["ci_lower"],result["ci_upper"]),(repeated["estimate"],repeated["ci_lower"],repeated["ci_upper"]))
    def test_reproducible_small_and_absent(self):
        args=([0,1,0,1],[0,1,1,2])
        self.assertEqual(cluster_bootstrap_rate(*args,seed=11),cluster_bootstrap_rate(*args,seed=11))
        self.assertIsNone(cluster_bootstrap_rate([1,1],[1,1])["ci_lower"])
        self.assertIsNone(cluster_bootstrap_rate([],[])["estimate"])
        self.assertTrue(cluster_bootstrap_rate([1,1],[0,1])["notes"])
    def test_invalid_inputs(self):
        for values,groups in [([np.nan],[1]),([2],[0]),([1],[np.nan]),([1,0],[1])]:
            with self.assertRaises(ValueError):cluster_bootstrap_rate(values,groups)
class EndpointTests(unittest.TestCase):
    def setUp(self):
        self.frame=pd.DataFrame({"binary_label":[0,0,0,1,1,1],"family":["normal"]*3+["dns2tcp","dns2tcp","dnstt"],"dataset":["CIRA"]*5+["Tunnel-HKD"]})
        self.scores=np.array([.1,.9,.5,.9,.1,.8])
    def test_counts_and_common_reference(self):
        report=research_metrics(self.frame,self.scores,.5,groups=np.arange(6),bootstrap_repetitions=100)
        known=report["by_family"]["dns2tcp"];unseen=report["by_family"]["dnstt"]
        self.assertEqual((known["tp"],known["fn"],known["fp"],known["tn"]),(1,1,1,2))
        self.assertEqual(known["recall"],.5);self.assertEqual(known["false_positive_rate"],1/3)
        self.assertEqual(known["benign_fpr_uncertainty"],unseen["benign_fpr_uncertainty"])
        self.assertIsNone(unseen["target_dataset_benign_fpr"])
        self.assertEqual(report["benign_reference"]["datasets"],{"CIRA":3})
        self.assertIsNone(report["endpoints"]["DGA"]["recall"]);self.assertIsNone(report["by_family"]["normal"]["recall"])
    def test_loto_has_explicit_seen_and_held_out_endpoints(self):
        self.frame["held_out_family"]="dns2tcp"
        report=research_metrics(self.frame,self.scores,.5,groups=np.arange(6),bootstrap_repetitions=10)
        self.assertEqual(report["endpoints"]["fold_held_out_tool"]["attack_rows"],2)
        self.assertEqual(report["endpoints"]["fold_held_out_tool"]["recall"],.5)
        self.assertEqual(report["endpoints"]["fold_seen_tools"]["attack_rows"],0)

    def test_invalid_scores(self):
        scores=self.scores.copy();scores[0]=np.nan
        with self.assertRaises(ValueError):research_metrics(self.frame,scores,.5,groups=np.arange(6))
        with self.assertRaises(ValueError):research_metrics(self.frame,self.scores[:-1],.5,groups=np.arange(6))
if __name__=="__main__":unittest.main()
