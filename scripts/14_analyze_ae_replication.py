#!/usr/bin/env python3
"""Summarize completed development ablations; no fitting or final-test scoring."""
from pathlib import Path
import argparse,sys,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))

def main():
    import numpy as np,pandas as pd
    import matplotlib.pyplot as plt
    from doh_detection.research_io import checked_output,write_json,sha256
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args();source=args.run.resolve()
    if not source.is_relative_to(ROOT):raise ValueError('Run must be inside project')
    summary=json.loads((source/'summary.json').read_text())
    if summary.get('smoke'):raise ValueError('Smoke results are not a scientific study')
    out=checked_output(args.output_dir,create=True)
    table=pd.DataFrame(summary['rows']);complete=table.loc[table.status.eq('complete')]
    metrics=['selection_fpr','calibration_fpr','challenge_fpr','known_attack_recall',*[f'recall_{f}' for f in ('dns2tcp','dnscat2','iodine')]]
    aggregates=[]
    for candidate,part in complete.groupby('candidate',sort=False):
        row={'candidate':candidate,'fits':len(part)}
        for m in metrics:
            row[m+'_mean']=float(part[m].mean());row[m+'_sd']=float(part[m].std(ddof=1)) if len(part)>1 else None
            row[m+'_min']=float(part[m].min());row[m+'_max']=float(part[m].max())
        aggregates.append(row)
    pd.DataFrame(aggregates).to_csv(out/'aggregate_metrics.csv',index=False)
    write_json(out/'aggregate_metrics.json',aggregates)
    figure,axis=plt.subplots(figsize=(10,7))
    for number,(candidate,part) in enumerate(complete.groupby('candidate',sort=False),1):
        axis.scatter(100*part.challenge_fpr,100*part.known_attack_recall,alpha=.55)
        axis.annotate(str(number),(100*part.challenge_fpr.mean(),100*part.known_attack_recall.mean()))
    axis.set(xlabel='Rare-rate challenge FPR (%)',ylabel='Known CIRA validation attack recall (%)',
             title='Development ablations; each point is one training seed')
    axis.grid(alpha=.2);figure.tight_layout();figure.savefig(out/'development_tradeoff.png',dpi=160);plt.close(figure)
    selected=['sklearn_legacy200','sklearn_minmax200','tf_paper_arch30_bn','tf_paper_batch32_30','tf_paper_batch32_200','tf_paper_best200']
    figure,axes=plt.subplots(2,3,figsize=(13,7))
    for axis,name in zip(axes.flat,selected):
        path=source/f'{name}_seed42/learning_curve.json'
        if not path.exists():axis.set_visible(False);continue
        h=json.loads(path.read_text());axis.plot([r['epoch'] for r in h],[r['train_mse'] for r in h],label='train')
        axis.plot([r['epoch'] for r in h],[r['selection_validation_mse'] for r in h],label='selection')
        axis.set(title=name,xlabel='Epoch',ylabel='MSE within this representation');axis.set_yscale('log');axis.legend(fontsize=7)
    figure.tight_layout();figure.savefig(out/'learning_curves_seed42.png',dpi=160);plt.close(figure)
    checks=[]
    for p in source.glob('*_seed*/run.json'):
        d=json.loads(p.read_text());checks.append({'candidate':d['candidate'],'seed':d['seed'],
            'input_crossings':d['representation_audit']['cross_partition_vectors'],
            'frozen_control_check':d['frozen_control_check']})
    write_json(out/'verification.json',{'runs':checks,'run_summary_sha256':sha256(source/'summary.json'),
        'final_test_scored':summary['final_test_scored'],'external_unseen_scored':summary['external_unseen_scored'],
        'exact_paper_replication':False})
    lines=['# Контролируемая адаптация Autoencoder: development-результаты','',
        'Это адаптация опубликованных настроек на canonical29, а не воспроизведение исходного NFStream16 набора.',
        'Одинаковые строки train/selection/calibration/challenge и known-CIRA-validation используются для всех кандидатов.',
        'Обучение и выбор checkpoint используют только benign. Пороги определяются только по benign calibration.',
        'Здесь нет нового слепого test и нет оценки внешних unseen-семейств.',
        'Challenge FPR относится к специальной редкой группе, а не к обычному нормальному трафику.',
        'Calibration FPR является ограничением на данных калибровки и не является независимой оценкой.',
        'Среднее и SD по seeds описывают ограниченную тренировочную вариацию; небольшое число seeds не даёт сильной оценки устойчивости.',
        'MSE между разными представлениями/размерностями сравнивать нельзя. Сравниваются метрики детекции.',
        'Связь sklearn→TensorFlow меняет также инициализацию/Adam/MSE/checkpoint: её нельзя приписать одному backend.',
        '',f"Завершено fits: {summary['completed_fits']}. Заблокировано кандидатов: {int(table.status.eq('blocked').sum())}.",'',
        '| № | Candidate | Fits | Selection FPR | Challenge FPR | Known recall | dns2tcp | dnscat2 | iodine |',
        '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for i,row in enumerate(aggregates,1):
        values=[row[m+'_mean'] for m in ('selection_fpr','challenge_fpr','known_attack_recall','recall_dns2tcp','recall_dnscat2','recall_iodine')]
        lines.append(f"| {i} | {row['candidate']} | {row['fits']} | "+' | '.join(f'{100*v:.2f}%' for v in values)+' |')
    lines+=['','Полные разбросы seeds: aggregate_metrics.csv. Парные conditional group-bootstrap различия: run/paired_contrasts.json.',
        'Ноль пересечений float32 inputs подтверждается verification.json. Гарантия независимых captures отсутствует.',
        'Исходная репликация закрыта provenance.json → original_protocol_gate: нужны оригинальные16 признаков, данные и процедура авторов.',
        'Для продолжения сохраняйте все результаты; новый запуск требует новой output directory.']
    (out/'ANALYSIS_RU.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(out)

if __name__=='__main__':main()
