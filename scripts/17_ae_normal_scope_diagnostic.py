#!/usr/bin/env python3
"""Exploratory normal-endpoint cohorts; NOT verified provider/cross-provider test.
Uses the same designated development rows and no external unseen/final test.
"""
from pathlib import Path
import argparse,sys,json,time
import numpy as np,pandas as pd,joblib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from doh_detection.ae_replication import ReplicationPreprocessor,partition_inputs,input_equality_audit,endpoint_candidate
from doh_detection.attack_development import select_known_validation_attacks,assert_no_development_overlap
from doh_detection.models.paper_autoencoder import TensorflowAutoencoder
from doh_detection.metrics import threshold_at_max_fpr
from doh_detection.research_metrics import cluster_bootstrap_rate
from doh_detection.split_data import leakage_group_ids
from doh_detection.research_io import checked_output,write_json,sha256,environment,code_manifest
from doh_detection.schema import KNOWN_FAMILIES

def report(attacks,scores,selection,threshold,groups):
    predicted=scores>threshold
    return {'threshold':float(threshold),'attack_rows':len(scores),'known_attack_recall':float(predicted.mean()),
        'selection_benign_rows':len(selection),'selection_benign_fpr':float(np.mean(selection>threshold)),
        'recall_uncertainty':cluster_bootstrap_rate(predicted.astype('uint8'),groups,bootstrap_repetitions=200,seed=20261018),
        'by_family':{f:{'rows':int(attacks.family.eq(f).sum()),'recall':float(predicted[attacks.family.eq(f).to_numpy()].mean())} for f in KNOWN_FAMILIES}}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=ROOT/'results/research/ae_replication_20261018')
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();study=args.study.resolve()
    if not study.is_relative_to(ROOT):raise ValueError('Study must remain inside project')
    dev_path=ROOT/'results/research/preparation_ae_diagnostics_20261017/splits/anomaly_detection_splits.parquet'
    source=ROOT/'data/splits/supervised_baseline_splits.parquet'
    dev=pd.read_parquet(dev_path);attacks=select_known_validation_attacks(pd.read_parquet(source))
    assert_no_development_overlap(dev,attacks)
    parts=partition_inputs(dev,attacks);attacks=parts['known_attack_development']
    endpoints={k:endpoint_candidate(frame) for k,frame in parts.items()}
    attack_groups=leakage_group_ids(pd.concat(parts.values(),ignore_index=True)).to_numpy()[-len(attacks):]
    out=checked_output(args.output_dir,create=True)
    counts={phase:{str(k):int(v) for k,v in tokens.value_counts().items()} for phase,tokens in endpoints.items()}
    write_json(out/'provenance.json',{'study_input_sha256':sha256(study/'summary.json'),
        'development_sha256':sha256(dev_path),'source_split_sha256':sha256(source),'environment':environment(),
        'code_sha256':code_manifest(),'endpoint_counts':counts,'final_test_scored':False,'external_unseen_scored':False,
        'verified_provider_identity':False,'exact_paper_replication':False,
        'hypothesis':'Pooled normal versus endpoint-specific normal; global model recalibrated on identical local calibration rows separates threshold effect.',
        'limitations':['Post-hoc diagnostic after main development study, not preregistered final evaluation.',
            'Six public endpoint candidates are not verified five provider datasets from the paper.',
            'Every cohort model is scored on the same known CIRA attacks, including attacks from other endpoints; this is not a routed production detector.',
            'No normal9.9.9.11 exists; no benignFPR at that attack endpoint is estimable.',
            'Small local calibration samples cannot resolve1% populationFPR; zero calibrationFP is not zero populationFPR.',
            'Model+scaler training scope changes together; selection/calibration groups remain fixed.']})
    rows=[];endpoint_attack=[]
    for seed in (42,43,44):
        global_folder=study/f'tf_paper_batch32_30_seed{seed}'
        with np.load(global_folder/'scores.npz') as saved:global_scores={k:saved[k].copy() for k in saved.files}
        global_threshold=json.loads((global_folder/'operating_points.json').read_text())['calibration_fpr_0.01']['threshold']
        for endpoint in sorted(endpoints['train'].unique()):
            masks={phase:tokens.eq(endpoint).to_numpy() for phase,tokens in endpoints.items()}
            sizes={phase:int(mask.sum()) for phase,mask in masks.items()}
            if endpoint=='ambiguous' or sizes['train']<64 or sizes['selection']<10 or sizes['calibration']<10:
                rows.append({'endpoint':str(endpoint),'seed':seed,'status':'insufficient_data','counts':sizes});continue
            print('Fitting endpoint',endpoint,'seed',seed,'counts',sizes,flush=True)
            started=time.perf_counter();folder=out/f'endpoint_{endpoint}_seed{seed}';folder.mkdir()
            local={phase:frame.loc[masks[phase]].reset_index(drop=True) for phase,frame in parts.items() if phase!='known_attack_development' and masks[phase].any()}
            local['known_attack_development']=attacks
            prep=ReplicationPreprocessor('minmax').fit(local['train']);audit=input_equality_audit(local,prep)
            values={phase:prep.transform(frame).to_numpy('float32') for phase,frame in local.items()}
            model=TensorflowAutoencoder(hidden_layers=(62,9,62),batch_normalization=True,batch_size=32,max_epochs=30,seed=seed).fit(values['train'],values['selection'])
            scores={phase:model.score_samples(value) for phase,value in values.items()}
            threshold=threshold_at_max_fpr(scores['calibration'],.01)
            global_local_threshold=threshold_at_max_fpr(global_scores['calibration'][masks['calibration']],.01)
            comparisons={'global_global_calibration':report(attacks,global_scores['known_attack_development'],global_scores['selection'][masks['selection']],global_threshold,attack_groups),
                'global_local_calibration':report(attacks,global_scores['known_attack_development'],global_scores['selection'][masks['selection']],global_local_threshold,attack_groups),
                'local_model_local_calibration':report(attacks,scores['known_attack_development'],scores['selection'],threshold,attack_groups)}
            for approach in comparisons:
                score=scores['calibration'] if approach=='local_model_local_calibration' else global_scores['calibration'][masks['calibration']]
                comparisons[approach]['calibration_benign_rows']=sizes['calibration']
                comparisons[approach]['calibration_fpr']=float(np.mean(score>comparisons[approach]['threshold']))
            write_json(folder/'comparisons.json',comparisons)
            write_json(folder/'representation_audit.json',audit)
            write_json(folder/'learning_curve.json',model.training_history_)
            model.save(folder/'model');joblib.dump(prep,folder/'preprocessor.joblib',compress=3)
            np.savez_compressed(folder/'scores.npz',**scores)
            for approach,metric in comparisons.items():
                rows.append({'endpoint':str(endpoint),'seed':seed,'status':'complete','approach':approach,
                    'train_rows':sizes['train'],'selection_rows':sizes['selection'],'calibration_rows':sizes['calibration'],
                    'known_attack_recall':metric['known_attack_recall'],'selection_fpr':metric['selection_benign_fpr'],
                    'calibration_fpr':metric['calibration_fpr'],**{f'recall_{f}':metric['by_family'][f]['recall'] for f in KNOWN_FAMILIES},
                    'seconds':time.perf_counter()-started})
            predicted=scores['known_attack_development']>threshold
            for attack_endpoint in endpoints['known_attack_development'].unique():
                for family in KNOWN_FAMILIES:
                    mask=endpoints['known_attack_development'].eq(attack_endpoint).to_numpy()&attacks.family.eq(family).to_numpy()
                    if mask.any():endpoint_attack.append({'normal_endpoint':str(endpoint),'attack_endpoint':str(attack_endpoint),'family':family,'seed':seed,'rows':int(mask.sum()),'recall':float(predicted[mask].mean())})
            pd.DataFrame(rows).to_csv(out/'progress.csv',index=False)
    pd.DataFrame(rows).to_csv(out/'summary.csv',index=False)
    pd.DataFrame(endpoint_attack).to_csv(out/'attack_endpoint_metrics.csv',index=False)
    write_json(out/'summary.json',{'rows':rows,'fits':sum(r.get('approach')=='local_model_local_calibration' for r in rows),
        'final_test_scored':False,'verified_provider_identity':False,'exact_paper_replication':False})
    print(out,flush=True)
if __name__=='__main__':main()
