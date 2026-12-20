import unittest,sys
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from doh_detection.attack_development import select_known_validation_attacks,assert_no_development_overlap
from doh_detection.schema import FEATURE_COLUMNS

class AttackDevelopmentTests(unittest.TestCase):
    def test_only_known_cira_validation_selected(self):
        frame=pd.DataFrame({"family":["dns2tcp","dnscat2","iodine","dnstt","dns2tcp"],"dataset":["CIRA"]*3+["Tunnel-HKD","CIRA"],"binary_label":[1]*5,"split":["validation"]*4+["test"]})
        chosen=select_known_validation_attacks(frame)
        self.assertEqual(chosen.index.tolist(),[0,1,2])
    def test_related_attack_development_is_rejected(self):
        left=pd.DataFrame({c:[1.] for c in FEATURE_COLUMNS});left["session_id"]="training-session";left["split"]="train"
        right=left.copy();right["session_id"]="attack-session";right["split"]="validation"
        with self.assertRaisesRegex(ValueError,"overlaps"):
            assert_no_development_overlap(left,right)
        right[FEATURE_COLUMNS]=2.
        self.assertEqual(assert_no_development_overlap(left,right)["crossing_groups"],0)
if __name__=="__main__":unittest.main()
