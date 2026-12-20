"""Synthetic protocol checks for compact canonical RF development experiments.

These fixtures establish isolation/selection behavior, not research performance.
"""
from __future__ import annotations
import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from doh_detection.rf_improvement import (
    candidate_plan, development_rows, make_inner_folds,
    select_candidate, paired_rate_delta,
)
from doh_detection.schema import FEATURE_COLUMNS

FAMILIES=("dns2tcp","dnscat2","iodine")


def synthetic_frame():
    families=["normal"]*20+["dns2tcp"]*20+["dnscat2"]*20+["iodine"]*20
    n=len(families)
    frame=pd.DataFrame({name:np.arange(1,n+1,dtype=float) for name in FEATURE_COLUMNS})
    frame["family"]=families
    frame["binary_label"]=(frame.family!="normal").astype("uint8")
    frame["dataset"]="CIRA"
    frame["session_id"]=[f"synthetic_session_{index}" for index in range(n)]
    frame["synthetic_row_id"]=np.arange(n)
    frame["attack_status"]=np.where(frame.binary_label.eq(0),"benign","known")
    frame["split"]="train"
    frame["validation_role"]=""
    return frame


def candidate_rows(candidate, recalls=(.8,.8,.8), fprs=(.005,.005,.005), *, seconds=1.0):
    return [{"candidate_id":candidate,"held_family":family,"held_recall":float(recall),
        "benign_fpr":float(fpr),"seconds":seconds,"status":"complete"}
        for family,recall,fpr in zip(FAMILIES,recalls,fprs)]


class CandidatePlanTests(unittest.TestCase):
    def test_plan_is_fixed_eight_unique_candidates(self):
        first=candidate_plan();second=candidate_plan()
        self.assertEqual(first,second)
        self.assertEqual(len(first),8)
        self.assertEqual(len({item["id"] for item in first}),8)
        self.assertTrue(all({"id","sampling","variant","min_samples_leaf","max_depth"}<=set(item) for item in first))

    def test_six_baseline_and_two_relative_candidates_share_sampling_grid(self):
        plan=pd.DataFrame(candidate_plan())
        self.assertEqual(sorted(plan.groupby("variant").size().tolist()),[2,6])
        self.assertEqual(plan.sampling.nunique(),2)
        for _,group in plan.groupby("variant"):
            self.assertEqual(set(group.sampling),set(plan.sampling))
        expanded=plan.groupby("variant").filter(lambda group:len(group)==6)
        for _,group in expanded.groupby("sampling"):
            self.assertEqual(set(group.min_samples_leaf),{1,5,20})


class DevelopmentIsolationTests(unittest.TestCase):
    def test_development_pool_excludes_outer_calibration_test_and_challenge(self):
        frame=synthetic_frame()
        frame.loc[1,"split"]="validation";frame.loc[1,"validation_role"]="selection"
        frame.loc[2,"split"]="validation";frame.loc[2,"validation_role"]="calibration"
        frame.loc[3,"split"]="test"
        frame.loc[4,"split"]="rate_validation"
        original=frame.copy(deep=True)
        selected=development_rows(frame)
        self.assertEqual(set(selected.synthetic_row_id),set(range(80))-{2,3,4})
        pd.testing.assert_frame_equal(frame,original)

    def test_foreign_test_rows_can_remain_outside_development(self):
        frame=synthetic_frame()
        frame.loc[20,["split","dataset","family","attack_status"]]=["test","HKD","dnstt","unseen"]
        selected=development_rows(frame)
        self.assertNotIn(20,set(selected.synthetic_row_id))
        self.assertTrue(selected.dataset.eq("CIRA").all())

    def test_foreign_development_rows_rejected(self):
        frame=synthetic_frame();frame.loc[20,"dataset"]="HKD"
        with self.assertRaises(ValueError):development_rows(frame)

    def test_unseen_tool_development_rows_rejected(self):
        frame=synthetic_frame()
        frame.loc[20,["family","attack_status"]]=["dnstt","unseen"]
        with self.assertRaises(ValueError):development_rows(frame)


class InnerGroupingTests(unittest.TestCase):
    def test_three_folds_keep_held_tool_entirely_out_of_fit_and_calibration(self):
        dev=development_rows(synthetic_frame())
        original=dev.copy(deep=True)
        folds=make_inner_folds(dev,seed=42)
        self.assertEqual(set(folds),set(FAMILIES))
        for held,frame in folds.items():
            self.assertTrue(frame.loc[frame.family.eq(held),"split"].eq("test").all())
            self.assertTrue(frame.held_out_family.eq(held).all())
            self.assertEqual(set(frame.split),{"train","validation","test"})
            for split in ("train","validation","test"):
                self.assertTrue(((frame.split==split)&frame.binary_label.eq(0)).any())
        pd.testing.assert_frame_equal(dev,original)

    def test_transitive_held_component_promotes_linked_benign_and_other_attack(self):
        frame=synthetic_frame()
        frame.loc[20,FEATURE_COLUMNS]=frame.loc[0,FEATURE_COLUMNS].to_numpy()
        frame.loc[40,"session_id"]=frame.loc[20,"session_id"]
        fold=make_inner_folds(development_rows(frame),seed=42)["dns2tcp"]
        linked=fold.loc[fold.synthetic_row_id.isin([0,20,40])]
        self.assertEqual(len(linked),3)
        self.assertTrue(linked.split.eq("test").all())
        self.assertEqual(set(linked.family),{"normal","dns2tcp","dnscat2"})

    def test_float32_equivalent_inputs_group_together_without_rounding_originals(self):
        frame=synthetic_frame()
        frame.loc[0,FEATURE_COLUMNS]=1.00000001
        frame.loc[20,FEATURE_COLUMNS]=1.00000002
        self.assertNotEqual(frame.loc[0,"Duration"],frame.loc[20,"Duration"])
        self.assertEqual(np.float32(frame.loc[0,"Duration"]),np.float32(frame.loc[20,"Duration"]))
        fold=make_inner_folds(development_rows(frame),seed=42)["dns2tcp"]
        linked=fold.set_index("synthetic_row_id").loc[[0,20]]
        self.assertTrue(linked.split.eq("test").all())
        self.assertEqual(linked.loc[0,"Duration"],frame.loc[0,"Duration"])
        self.assertEqual(linked.loc[20,"Duration"],frame.loc[20,"Duration"])

    def test_inner_assignments_repeat_for_same_seed(self):
        dev=development_rows(synthetic_frame())
        first=make_inner_folds(dev,seed=42);second=make_inner_folds(dev,seed=42)
        for held in FAMILIES:
            self.assertEqual(first[held].set_index("synthetic_row_id").split.to_dict(),
                             second[held].set_index("synthetic_row_id").split.to_dict())


class CandidateSelectionTests(unittest.TestCase):
    def test_high_recall_cannot_reward_over_budget_candidate(self):
        rows=candidate_rows("over_budget",(.99,.99,.99),(.02,.02,.02))
        rows+=candidate_rows("acceptable",(.7,.8,.9),(.005,.005,.005))
        winner,summary,met=select_candidate(rows,max_mean_fpr=.01)
        self.assertEqual(winner,"acceptable");self.assertTrue(met)
        self.assertEqual(len(summary),2)

    def test_worst_family_recall_has_priority_over_macro_recall(self):
        rows=candidate_rows("high_macro",(.7,.99,.99))+candidate_rows("robust",(.8,.8,.8))
        winner,_,met=select_candidate(rows,max_mean_fpr=.01)
        self.assertEqual(winner,"robust");self.assertTrue(met)

    def test_macro_recall_breaks_worst_recall_tie(self):
        rows=candidate_rows("lower_macro",(.8,.8,.9))+candidate_rows("higher_macro",(.8,.9,.9))
        self.assertEqual(select_candidate(rows,max_mean_fpr=.01)[0],"higher_macro")

    def test_fpr_breaks_recall_ties(self):
        rows=candidate_rows("higher_fpr",fprs=(.009,.009,.009))
        rows+=candidate_rows("lower_fpr",fprs=(.005,.005,.005))
        self.assertEqual(select_candidate(rows,max_mean_fpr=.01)[0],"lower_fpr")

    def test_no_eligible_candidate_selects_lowest_fpr_and_marks_constraint_unmet(self):
        rows=candidate_rows("higher_recall",(.99,.99,.99),(.02,.02,.02))
        rows+=candidate_rows("lowest_fpr",(.4,.4,.4),(.015,.015,.015))
        winner,_,met=select_candidate(rows,max_mean_fpr=.01)
        self.assertEqual(winner,"lowest_fpr");self.assertFalse(met)

    def test_incomplete_fold_candidate_cannot_win(self):
        rows=candidate_rows("complete",(.4,.4,.4))
        rows+=candidate_rows("incomplete",(.99,.99,.99))[:2]
        winner,_,_=select_candidate(rows,max_mean_fpr=.01)
        self.assertEqual(winner,"complete")

    def test_candidate_name_breaks_exact_tie_deterministically(self):
        rows=candidate_rows("z_last",seconds=.01)+candidate_rows("a_first",seconds=100)
        self.assertEqual(select_candidate(rows,max_mean_fpr=.01)[0],"a_first")
        self.assertEqual(select_candidate(list(reversed(rows)),max_mean_fpr=.01)[0],"a_first")


class PairedRateTests(unittest.TestCase):
    def test_negative_effect_is_preserved_in_point_estimate_and_interval(self):
        change=np.array([-1,-1,-1,0],dtype=float)
        groups=np.array(["one","two","three","four"])
        result=paired_rate_delta(change,groups,repetitions=500,seed=42)
        self.assertAlmostEqual(result["estimate"],-.75)
        self.assertLessEqual(result["ci_lower"],0)
        self.assertLessEqual(result["ci_upper"],0)
        self.assertEqual(result["clusters"],4)

    def test_one_cluster_has_no_confidence_interval(self):
        result=paired_rate_delta(np.array([-1,0,1]),np.array(["same"]*3),repetitions=500,seed=42)
        self.assertEqual(result["clusters"],1)
        self.assertIsNone(result["ci_lower"]);self.assertIsNone(result["ci_upper"])

    def test_point_estimate_is_row_rate_even_when_cluster_sizes_differ(self):
        result=paired_rate_delta(np.array([-1,-1,-1,1]),np.array(["large"]*3+["small"]),repetitions=500,seed=42)
        self.assertAlmostEqual(result["estimate"],-.5)
        self.assertEqual(result["clusters"],2)

    def test_bootstrap_repeats_for_same_seed(self):
        changes=np.array([-1,0,1,0,-1,1]);groups=np.array(["a","a","b","c","c","d"])
        first=paired_rate_delta(changes,groups,repetitions=200,seed=42)
        second=paired_rate_delta(changes,groups,repetitions=200,seed=42)
        self.assertEqual(first,second)


if __name__=="__main__":unittest.main()
