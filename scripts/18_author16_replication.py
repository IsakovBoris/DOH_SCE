#!/usr/bin/env python3
"""Audit or run author16 subset replication without modifying source data."""
import argparse
from pathlib import Path
import sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from doh_detection.author16 import audit_archive,run_study
parser=argparse.ArgumentParser()
parser.add_argument("action",choices=["audit","run","smoke"])
parser.add_argument("--archive",type=Path,default=ROOT/"data/external/monroy_arxiv2310_v6/author_dataset_v6.zip")
parser.add_argument("--config",type=Path,default=ROOT/"configs/author16_replication.json")
parser.add_argument("--output",type=Path,required=True)
args=parser.parse_args()
if args.action=="audit":
    report=audit_archive(args.archive,args.output)
    print("Archive audit PASS:",report["total_rows"],"rows;",report["archive_sha256"])
else:
    print(run_study(args.archive,args.output,args.config,smoke=args.action=="smoke"))
