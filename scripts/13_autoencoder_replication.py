#!/usr/bin/env python3
"""Paper-aligned AE adaptations with fixed development rows; final test forbidden."""
from pathlib import Path
import argparse,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

def main():
    import yaml
    from doh_detection.ae_replication import run_study
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'configs/ae_replication.yaml')
    parser.add_argument('--development',type=Path,default=ROOT/'results/research/preparation_ae_diagnostics_20261017/splits/anomaly_detection_splits.parquet')
    parser.add_argument('--source-split',type=Path,default=ROOT/'data/splits/supervised_baseline_splits.parquet')
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--candidate',action='append',help='Repeat to select predeclared candidates')
    parser.add_argument('--smoke',action='store_true',help='One seed, two epochs; never a scientific result')
    args=parser.parse_args()
    with args.config.open() as f:config=yaml.safe_load(f)
    print(run_study(args.development,args.source_split,args.output_dir,config,smoke=args.smoke,candidates=args.candidate))

if __name__=='__main__':main()
