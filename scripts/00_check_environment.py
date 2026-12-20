#!/usr/bin/env python3
"""Print runtime versions and verify numerical dependencies before an experiment."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import json
from doh_detection.research_io import environment
if sys.version_info < (3,10):
    raise SystemExit("Python >=3.10 required; 3.12 recommended")
import numpy,pandas,pyarrow,sklearn,yaml,matplotlib,joblib
print(json.dumps(environment(),indent=2))
print("Numerical imports: PASS")
