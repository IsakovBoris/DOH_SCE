"""Source fidelity and duplicate matching on synthetic data."""
from pathlib import Path
import sys,unittest
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from doh_detection.schema import FEATURE_COLUMNS,METADATA_COLUMNS
from doh_detection.canonical_verification import compare_canonical,expected_from_sources,match_numeric_rows,source_consistency,sentinel_inventory,repeated_profiles

def rows(values,labels=None):
    n=len(values);frame=pd.DataFrame({c:np.asarray(values,dtype=float) for c in FEATURE_COLUMNS})
    frame['SourceIP'],frame['DestinationIP']='client','resolver';frame['SourcePort'],frame['DestinationPort']=1234,443
    frame['TimeStamp']='2020/1/1 0:00';frame['Label']=labels or ['dns2tcp']*n
    return frame[METADATA_COLUMNS+FEATURE_COLUMNS+['Label']]
class CanonicalVerificationTests(unittest.TestCase):
    def expected(self):return expected_from_sources(rows([1],['Benign']),rows([2],['iodine']),rows([3],['padcrypt']))
    def test_exact_nan_and_annotations(self):
        wanted=self.expected();wanted.loc[1,'ResponseTimeTimeMedian']=np.nan
        self.assertTrue(compare_canonical(wanted.copy(),wanted)['passed'])
        changed=wanted.copy();changed.loc[1,'family']='dns2tcp';result=compare_canonical(changed,wanted)
        self.assertFalse(result['passed']);self.assertEqual(result['different_cells_by_column'],{'family':1})
    def test_numeric_change_and_order_detected(self):
        wanted=self.expected();changed=wanted.copy();changed.loc[0,'Duration']=1.0000000001
        self.assertFalse(compare_canonical(changed,wanted)['passed']);self.assertFalse(compare_canonical(wanted.iloc[::-1].reset_index(drop=True),wanted)['passed'])
    def test_mapping_and_unknown_family(self):
        wanted=self.expected();self.assertEqual(wanted.family.tolist(),['normal','iodine','PadCrypt'])
        self.assertEqual(wanted.binary_label.tolist(),[0,1,1]);self.assertEqual(wanted.dataset.tolist(),['CIRA','CIRA','DGA-HKD'])
        with self.assertRaises(ValueError):expected_from_sources(rows([1],['Benign']),rows([2],['unknown']),rows([3],['padcrypt']))
    def test_duplicate_metadata_reordered(self):
        left=rows([1,3,1,3]);right=left.iloc[[1,3,0,2]].reset_index(drop=True);before=right.copy(deep=True)
        result=source_consistency(left,right,left_name='L2',right_name='L3')
        self.assertTrue(result['metadata_multisets_equal']);self.assertEqual(result['duplicate_metadata_rows_beyond_first_left'],3)
        self.assertEqual(result['rows_with_any_exact_numeric_difference'],0);pd.testing.assert_frame_equal(right,before)
    def test_metadata_multiplicity_mismatch(self):
        result=source_consistency(rows([1,1]),rows([1]),left_name='L2',right_name='L3')
        self.assertFalse(result['metadata_multisets_equal']);self.assertEqual(result['metadata_mismatch_examples'][0]['left_count'],2)
    def test_residual_rounding_pairing(self):
        left=np.array([[1,np.nan],[3,7],[1,np.nan]]);right=np.array([[3.000001,7],[1,np.nan],[1.000001,np.nan]])
        pairs=match_numeric_rows(left,right);self.assertEqual(len(pairs),3);self.assertEqual(len({j for _,j in pairs}),3)
        self.assertTrue(all(abs(left[i,0]-right[j,0])<.00001 for i,j in pairs))
    def test_negative_skew_not_missing(self):
        wanted=self.expected();wanted.loc[0,['ResponseTimeTimeVariance','ResponseTimeTimeStandardDeviation','ResponseTimeTimeMean']]=-1
        wanted.loc[0,['ResponseTimeTimeMedian','ResponseTimeTimeSkewFromMedian']]=np.nan;wanted.loc[1,'PacketLengthSkewFromMedian']=-1
        result=sentinel_inventory(wanted);self.assertEqual(result['response_variance_std_mean_all_minus_one_rows'],1)
        self.assertTrue(result['response_block_and_paired_median_nan_masks_equal'])
        self.assertIn('mathematically legitimate',result['negative_feature_inventory']['PacketLengthSkewFromMedian']['interpretation'])
    def test_conflicting_labels_detected(self):
        wanted=self.expected();wanted.loc[1,FEATURE_COLUMNS]=wanted.loc[0,FEATURE_COLUMNS].to_numpy()
        result=repeated_profiles(wanted);self.assertEqual(result['groups_crossing_binary_classes'],1);self.assertEqual(result['rows_in_groups_crossing_binary_classes'],2)
if __name__=='__main__':unittest.main()
