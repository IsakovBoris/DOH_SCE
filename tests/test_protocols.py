from __future__ import annotations
import unittest,sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from doh_detection.schema import FEATURE_COLUMNS,KNOWN_FAMILIES
from doh_detection.protocols import audit_split_dataframe,make_cira_leave_one_tool_out

def fixture():
    families=["normal"]*30+[name for name in KNOWN_FAMILIES for _ in range(12)];n=len(families)
    data=pd.DataFrame({name:np.arange(n,dtype=float)+offset+1 for offset,name in enumerate(FEATURE_COLUMNS)})
    data["family"]=families;data["binary_label"]=[int(f!="normal") for f in families]
    data["dataset"]="CIRA";data["session_id"]=["s"+str(i) for i in range(n)]
    data["split"]=["train","validation","test"]*(n//3)
    return data
class AuditTests(unittest.TestCase):
    def test_valid_no_mutation(self):
        data=fixture();original=data.copy(deep=True)
        self.assertTrue(audit_split_dataframe(data,mode="supervised")["valid"])
        pd.testing.assert_frame_equal(data,original)
    def test_feature_and_session_crossing(self):
        for link in ["feature","session"]:
            data=fixture()
            if link=="feature":data.loc[1,FEATURE_COLUMNS]=data.loc[0,FEATURE_COLUMNS].to_numpy()
            else:data.loc[1,"session_id"]=data.loc[0,"session_id"]
            with self.assertRaisesRegex(ValueError,"cross splits"):audit_split_dataframe(data)
            self.assertFalse(audit_split_dataframe(data,strict=False)["valid"])
    def test_augmentation_lineage(self):
        data=fixture();data["augmentation_parent_id"]=np.arange(len(data))
        data.loc[1,"augmentation_parent_id"]=data.loc[0,"augmentation_parent_id"]
        with self.assertRaisesRegex(ValueError,"provenance"):
            audit_split_dataframe(data,provenance_group_columns=["augmentation_parent_id"])
    def test_nan_allowed_infinity_not(self):
        data=fixture();data.loc[0,FEATURE_COLUMNS[2]]=np.nan
        self.assertTrue(audit_split_dataframe(data)["valid"])
        data.loc[0,FEATURE_COLUMNS[2]]=np.inf
        with self.assertRaisesRegex(ValueError,"infinities"):audit_split_dataframe(data)
    def test_validation_roles_keep_groups(self):
        data=fixture();data["validation_role"]="not_validation";mask=data.split.eq("validation")
        data.loc[mask,"validation_role"]="selection";rows=data.index[mask][:2]
        data.loc[rows[1],"session_id"]=data.loc[rows[0],"session_id"];data.loc[rows[1],"validation_role"]="calibration"
        with self.assertRaisesRegex(ValueError,"validation selection/calibration"):audit_split_dataframe(data)
    def test_anomaly_cannot_train_attacks(self):
        with self.assertRaisesRegex(ValueError,"benign only"):audit_split_dataframe(fixture(),mode="anomaly")
class LotoTests(unittest.TestCase):
    def test_tool_and_transitive_links_test_only(self):
        data=fixture();held=data.index[data.family.eq("dns2tcp")][0]
        linked=data.index[data.family.eq("dnscat2")][0];third=data.index[data.family.eq("iodine")][0]
        data.loc[linked,FEATURE_COLUMNS]=data.loc[held,FEATURE_COLUMNS].to_numpy();data.loc[third,"session_id"]=data.loc[linked,"session_id"]
        original=data.copy(deep=True);ratios={"train":.6,"validation":.2,"test":.2}
        result=make_cira_leave_one_tool_out(data,"dns2tcp",ratios=ratios,seed=9)
        self.assertTrue(result.loc[result.family.eq("dns2tcp"),"split"].eq("test").all())
        self.assertTrue(result.loc[[linked,third],"split"].eq("test").all())
        self.assertEqual(set(result.loc[result.split.eq("train"),"family"]),{"normal","dnscat2","iodine"})
        pd.testing.assert_frame_equal(data,original)
        pd.testing.assert_frame_equal(result,make_cira_leave_one_tool_out(data,"dns2tcp",ratios=ratios,seed=9))
    def test_foreign_rejected(self):
        data=fixture();data.loc[0,"dataset"]="DGA-HKD"
        with self.assertRaisesRegex(ValueError,"CIRA-only"):make_cira_leave_one_tool_out(data,"dns2tcp",ratios={"train":.6,"validation":.2,"test":.2})
if __name__=="__main__":unittest.main()
