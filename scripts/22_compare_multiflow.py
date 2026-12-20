#!/usr/bin/env python3
"""Run the gated capture-disjoint comparison, or an explicitly synthetic check."""
import argparse
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from doh_detection.multiflow_experiment import run_comparison
p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--config", type=Path, default=ROOT / "configs/multiflow_experiment.json")
p.add_argument("--manifest", type=Path)
p.add_argument("--records", type=Path)
p.add_argument("--output-dir", type=Path, required=True)
p.add_argument("--allow-pilot", action="store_true")
p.add_argument("--synthetic-self-check", action="store_true")
a = p.parse_args()
report = run_comparison(output_dir=a.output_dir, config_path=a.config, manifest_path=a.manifest,
                        records_path=a.records, allow_pilot=a.allow_pilot,
                        synthetic_self_check=a.synthetic_self_check)
print(json.dumps({key: report[key] for key in ("status", "research_data", "fitting_performed") if key in report}, indent=2))
if report["status"] == "blocked":
    print("\n".join(report["reasons"]))
    raise SystemExit(2)
