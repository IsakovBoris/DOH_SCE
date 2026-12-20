#!/usr/bin/env python3
"""Lock historical baseline, run shared flow holdout, or CIRA leave-one-tool-out."""
from __future__ import annotations
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ.setdefault(name,"1")
os.environ.setdefault("MPLBACKEND","Agg")
import argparse
from pathlib import Path
import sys
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from doh_detection.research_runs import lock_historical,run_flow,run_loto

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["lock-baseline","flow","loto"])
    p.add_argument("--config",type=Path,default=ROOT/"configs/research.yaml")
    p.add_argument("--input",type=Path,default=ROOT/"data/splits/supervised_baseline_splits.parquet")
    p.add_argument("--output-dir",type=Path,required=True,help="New project directory; existing directories are refused")
    p.add_argument("--models",nargs="+",choices=["autoencoder","isolation_forest","random_forest"],default=None)
    p.add_argument("--families",nargs="+",choices=["dns2tcp","dnscat2","iodine"],default=["dns2tcp","dnscat2","iodine"])
    a=p.parse_args(); config=yaml.safe_load(a.config.read_text())
    if a.mode=="lock-baseline":out=lock_historical(ROOT,a.output_dir,config)
    elif a.mode=="flow":out=run_flow(a.input,a.output_dir,config,a.models or ["autoencoder","isolation_forest","random_forest"])
    else:out=run_loto(a.input,a.output_dir,config,a.models or ["random_forest"],a.families)
    print(f"Research run complete: {out}")
if __name__=="__main__":main()
