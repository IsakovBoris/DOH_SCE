"""Optional TensorFlow model tests; skip backend tests when not installed."""
from __future__ import annotations
import importlib.util,tempfile,unittest,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from doh_detection.models.paper_autoencoder import TensorflowAutoencoder
class ParameterTests(unittest.TestCase):
    def test_invalid_configuration(self):
        for settings in ({'hidden_layers':()},{'hidden_layers':(0,)},{'learning_rate':0},{'batch_size':0},{'max_epochs':0},{'patience':0},{'min_delta':-1},{'alpha':-1},{'adam_epsilon':0},{'checkpoint':'invalid'}):
            with self.subTest(settings=settings),self.assertRaises(ValueError):TensorflowAutoencoder(**settings)
    def test_shape_validation_precedes_backend(self):
        model=TensorflowAutoencoder()
        for train,selection in ((np.ones(3),np.ones((2,3))),(np.ones((0,3)),np.ones((2,3))),(np.ones((3,3)),np.ones((2,4))),(np.full((3,3),np.nan),np.ones((2,3)))):
            with self.subTest(shape=np.shape(train)),self.assertRaises(ValueError):model.fit(train,selection)
@unittest.skipUnless(importlib.util.find_spec('tensorflow') is not None,'Optional TensorFlow runtime absent')
class TensorflowModelTests(unittest.TestCase):
    @staticmethod
    def data():
        rng=np.random.default_rng(17)
        return rng.normal(size=(48,4)).astype(np.float32),rng.normal(size=(16,4)).astype(np.float32)
    def model(self,**patch):return TensorflowAutoencoder(**dict({'hidden_layers':(7,2,7),'batch_size':8,'max_epochs':3,'seed':42},**patch))
    def test_fixed_seed_repeats_training(self):
        train,selection=self.data();first=self.model().fit(train,selection);second=self.model().fit(train,selection)
        np.testing.assert_allclose(first.score_samples(selection),second.score_samples(selection),rtol=1e-7,atol=1e-9)
        self.assertEqual(first.training_history_,second.training_history_)
    def test_bn_inference_batching_and_no_updates(self):
        train,selection=self.data();model=self.model(batch_normalization=True).fit(train,selection)
        before=[w.copy() for w in model.model_.get_weights()];reference=model.reconstruct(selection)
        model.inference_batch_size_=1
        np.testing.assert_allclose(reference,model.reconstruct(selection),rtol=2e-5,atol=2e-6)
        for original,current in zip(before,model.model_.get_weights()):np.testing.assert_array_equal(original,current)
        repeated=np.repeat(selection[:1],9,axis=0)
        np.testing.assert_allclose(model.score_samples(repeated),np.repeat(model.score_samples(selection[:1]),9),rtol=1e-6,atol=1e-8)
    def test_save_load_roundtrip(self):
        train,selection=self.data();model=self.model(batch_normalization=True,checkpoint='best').fit(train,selection)
        with tempfile.TemporaryDirectory(dir=ROOT/'.runtime/tmp') as temporary:
            path=Path(temporary)/'model';model.save(path);restored=TensorflowAutoencoder.load(path)
            np.testing.assert_array_equal(model.score_samples(selection),restored.score_samples(selection))
            self.assertEqual(model.training_history_,restored.training_history_);self.assertEqual(model.selected_epoch_,restored.selected_epoch_)
            with self.assertRaises(FileExistsError):model.save(path)
    def test_constant_empty_and_invalid_inference(self):
        train=np.zeros((32,4),dtype=np.float32);selection=np.zeros((8,4),dtype=np.float32)
        model=self.model(batch_normalization=True).fit(train,selection)
        self.assertTrue(np.isfinite(model.score_samples(selection)).all());self.assertEqual(model.reconstruct(np.zeros((0,4))).shape,(0,4))
        self.assertEqual(model.score_samples(np.zeros((0,4))).shape,(0,))
        with self.assertRaises(ValueError):model.score_samples(np.ones((3,5)))
        with self.assertRaises(ValueError):model.score_samples(np.full((3,4),np.inf))
    def test_best_and_final_tracking(self):
        train,selection=self.data();last=self.model(checkpoint='last').fit(train,selection);best=self.model(checkpoint='best').fit(train,selection)
        self.assertEqual(last.selected_epoch_,last.epochs_trained_);self.assertEqual(last.selected_validation_mse_,last.training_history_[-1]['selection_validation_mse'])
        expected=min(r['selection_validation_mse'] for r in best.training_history_)
        self.assertEqual(best.best_validation_mse_,expected);self.assertEqual(best.selected_epoch_,best.best_epoch_)
        self.assertAlmostEqual(float(np.mean(best.score_samples(selection))),expected,places=12)
        self.assertLessEqual(best.best_validation_mse_,best.last_validation_mse_)
if __name__=='__main__':unittest.main()
