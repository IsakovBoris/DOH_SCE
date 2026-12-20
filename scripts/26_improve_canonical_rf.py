#!/usr/bin/env python3
"""Run eight fixed RF candidates with CIRA-only internal selection."""
import argparse
from pathlib import Path
import sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from doh_detection.rf_improvement import run_study
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--output-dir",type=Path,required=True)
a=p.parse_args()
run_study(a.output_dir)
