#!/usr/bin/env python3
"""Download an authorized direct PCAP/archive URL with explicit disk/size bounds."""
import argparse,json,sys
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
from doh_detection.capture_acquisition import acquire
p=argparse.ArgumentParser()
p.add_argument("--url",help="Actual URL obtained after the official dataset form; no form is submitted")
p.add_argument("--output-dir",type=Path,required=True)
p.add_argument("--max-gib",type=float,default=4)
p.add_argument("--reserve-gib",type=float,default=5)
p.add_argument("--filename")
a=p.parse_args()
r=acquire(a.url,a.output_dir,max_bytes=int(a.max_gib*1024**3),reserve_bytes=int(a.reserve_gib*1024**3),filename=a.filename)
print(json.dumps(r,indent=2))
raise SystemExit(0 if r["complete"] else 2)
