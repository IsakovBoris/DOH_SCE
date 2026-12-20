#!/usr/bin/env python3
"""Verify canonical against immutable ZIP CSVs and save a new audit."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from doh_detection.canonical_verification import verify_project,render_markdown
from doh_detection.research_io import checked_output

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'data/processed/canonical_flows.parquet')
    p.add_argument('--summary',type=Path,default=ROOT/'data/processed/canonical_flows.summary.json')
    p.add_argument('--source-dir',type=Path,default=ROOT/'sources')
    p.add_argument('--output-dir',type=Path,required=True)
    args=p.parse_args();out=checked_output(args.output_dir)
    if out.exists():raise FileExistsError('Output directory must be new')
    if any(not value.resolve().is_relative_to(ROOT) for value in (args.input,args.summary,args.source_dir)):raise ValueError('All inputs must remain inside selected project')
    print('Comparing source rows, annotations, hashes and related CSV tables...',flush=True)
    report=verify_project(args.input,args.source_dir,args.summary);out.mkdir(parents=True,exist_ok=False)
    with (out/'canonical_verification.json').open('x') as f:json.dump(report,f,indent=2,ensure_ascii=False,allow_nan=False)
    with (out/'canonical_verification.md').open('x') as f:f.write(render_markdown(report))
    print('Saved',out,'source fidelity',report['verified_against_supplied_sources'],flush=True)
    if report['errors']:raise SystemExit(1)
if __name__=='__main__':main()
