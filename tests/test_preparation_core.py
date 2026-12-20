from __future__ import annotations
import unittest
import tempfile
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from doh_detection.preprocess import FlowPreprocessor
from doh_detection.models.autoencoder import AutoencoderDetector
from doh_detection.train import balanced_random_forest_rows
from doh_detection.research_io import checked_output
from doh_detection.schema import FEATURE_COLUMNS


def frame(n=8):
    data=pd.DataFrame({c:np.arange(n,dtype=float)+1 for c in FEATURE_COLUMNS})
    return data

class PreprocessingTests(unittest.TestCase):
    def test_train_only_imputation_and_scaling(self):
        train=frame(); test=frame(2)
        train.loc[0,"ResponseTimeTimeMedian"]=np.nan
        prep=FlowPreprocessor("baseline",scale=True).fit(train)
        med=prep.imputer_.statistics_.copy();mean=prep.scaler_.mean_.copy()
        test.loc[0,"ResponseTimeTimeMedian"]=np.nan
        test.loc[1,"Duration"]=1e12
        values=prep.transform(test)
        np.testing.assert_array_equal(med,prep.imputer_.statistics_)
        np.testing.assert_array_equal(mean,prep.scaler_.mean_)
        self.assertTrue(np.isfinite(values.to_numpy()).all())
    def test_sentinel_log_and_no_source_mutation(self):
        data=frame(); data.loc[0,["Duration","FlowSentRate","FlowReceivedRate"]]=[0,-1,-1]
        original=data.copy(deep=True)
        prep=FlowPreprocessor("log_rates",scale=True).fit(data)
        result=prep.transform(data)
        self.assertEqual(result.shape[1],31)
        self.assertTrue(np.isfinite(result.to_numpy()).all())
        pd.testing.assert_frame_equal(original,data)
    def test_drop_rates_changes_dimension(self):
        prep=FlowPreprocessor("drop_rates").fit(frame())
        self.assertEqual(prep.transform(frame()).shape[1],27)
    def test_unexpected_negative_rate_rejected(self):
        data=frame();data.loc[0,"FlowSentRate"]=-2
        with self.assertRaises(ValueError):FlowPreprocessor("log_rates").fit(data)
    def test_outputs_cannot_enter_sources(self):
        root=Path(__file__).resolve().parents[1]
        with self.assertRaises(ValueError):checked_output(root/"sources"/"forbidden")
    def test_autoencoder_curves_and_finite_scores(self):
        x=np.random.default_rng(42).normal(size=(32,5)).astype("float32")
        model=AutoencoderDetector(embedding_dim=2,max_epochs=3,patience=2,random_state=42).fit(x,x[:8])
        self.assertGreaterEqual(len(model.training_history_),1)
        self.assertIsNotNone(model.best_epoch_)
        self.assertTrue(np.isfinite(model.score_samples(x)).all())
    def test_rf_two_family_training_balances_without_unseen(self):
        data=frame(30);data["binary_label"]=[0]*10+[1]*20
        data["family"]=["normal"]*10+["dns2tcp"]*10+["iodine"]*10
        chosen=balanced_random_forest_rows(data,42)
        self.assertEqual(chosen["binary_label"].value_counts().to_dict(),{0:10,1:10})
        self.assertNotIn("dnscat2",chosen["family"].unique())
if __name__=="__main__":unittest.main()
