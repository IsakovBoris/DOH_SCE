#!/usr/bin/env python3
"""Verify protected sources, existing data and saved results against the initial snapshot."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from doh_detection.research_io import sha256,write_json
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--manifest",type=Path,default=ROOT/"reports/preparation_20261017/original_manifest.json")
p.add_argument("--output",type=Path,required=True)
a=p.parse_args()
original=json.loads(a.manifest.read_text())
protected={k:v for k,v in original["files"].items() if k.split("/")[0] in {"sources","data","results","results_v0"}}
changes=[]
for name,metadata in protected.items():
    path=ROOT/name
    if not path.is_file() or sha256(path)!=metadata["sha256"]:
        changes.append(name)
report={"protected_files_checked":len(protected),"unchanged":not changes,"changed_or_missing":changes}
write_json(a.output,report)
print(json.dumps(report,indent=2))
raise SystemExit(1 if changes else 0)
