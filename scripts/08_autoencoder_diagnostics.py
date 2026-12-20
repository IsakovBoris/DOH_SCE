#!/usr/bin/env python3
"""Paired-seed learning-rate, regularization, batch, patience, embedding and rate study."""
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
from doh_detection.research_runs import run_diagnostics

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,default=ROOT/"configs/research.yaml")
    p.add_argument("--input",type=Path,default=ROOT/"data/splits/rate_experiment/anomaly_detection_splits.parquet")
    p.add_argument("--output-dir",type=Path,required=True)
    p.add_argument("--smoke",action="store_true",help="3 candidates x 1 seed x 5 epochs, wiring check only")
    a=p.parse_args();out=run_diagnostics(a.input,a.output_dir,yaml.safe_load(a.config.read_text()),a.smoke)
    print(f"Diagnostic run complete: {out}")
if __name__=="__main__":main()
