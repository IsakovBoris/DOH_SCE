#!/usr/bin/env python3
"""Evaluate frozen diagnostic models on known CIRA validation attacks only."""
from __future__ import annotations
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ.setdefault(name,"1")
import argparse,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from doh_detection.attack_development import score_known_attack_development
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--diagnostic-dir",type=Path,required=True)
p.add_argument("--source-split",type=Path,default=ROOT/"data/splits/supervised_baseline_splits.parquet")
p.add_argument("--output-dir",type=Path,required=True)
p.add_argument("--bootstrap-repetitions",type=int,default=500)
a=p.parse_args()
print(score_known_attack_development(a.diagnostic_dir,a.source_split,a.output_dir,bootstrap_repetitions=a.bootstrap_repetitions))
