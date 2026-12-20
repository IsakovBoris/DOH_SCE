#!/usr/bin/env python3
"""Prepare a compact, portable supervisor handoff without environments or PCAPs."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import shutil
import zipfile
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
STAGE=ROOT/"reports/supervisor_package_20261018/staging/DoH_Research"
DELIVERY=ROOT/"deliverables/supervisor_20261018"

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(4194304),b""):h.update(b)
    return h.hexdigest()

def read(rel):return json.loads((ROOT/rel).read_text())
def save(rel,value):
    p=STAGE/rel;p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+"\n")
def copy(source,target):
    p=STAGE/target;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/source,p)

def stage(include_data):
    STAGE.mkdir(parents=True,exist_ok=False)
    for folder,pattern in [("src","*.py"),("scripts","*.py"),("configs","*"),("tests","*.py")]:
        for p in (ROOT/folder).rglob(pattern):
            if not p.is_file() or "__pycache__" in p.parts or p.name.startswith(("27_","28_")):continue
            copy(str(p.relative_to(ROOT)),str(p.relative_to(ROOT)))
    for p in (ROOT/"scripts").glob("*.sh"):copy(str(p.relative_to(ROOT)),str(p.relative_to(ROOT)))
    copy("pyproject.toml","pyproject.toml")
    for rel in ["requirements.research.lock.txt","requirements.ae-replication.txt","requirements.ae-replication.lock.txt"]:copy(rel,rel)
    requirements="""# Python 3.12 recommended; measured research runtime.
numpy==1.26.4
pandas==2.2.0
pyarrow==15.0.0
scikit-learn==1.9.1
scipy==1.17.1
joblib==1.6.0
threadpoolctl==3.7.0
PyYAML==6.0.3
matplotlib==3.11.2
"""
    (STAGE/"requirements.txt").write_text(requirements)
    copy("requirements.ae-replication.txt","requirements-author16.txt")
    evidence={}
    for model in ("random_forest","autoencoder","isolation_forest"):
        evidence[model]=read(f"results/main_canonical_20261018/shared_flow/metrics/{model}_research_metrics.json")
    save("evidence/main_metrics.json",evidence)
    save("evidence/loto_metrics.json",{f:read(f"results/main_canonical_20261018/held_out_{f}/metrics/random_forest_research_metrics.json") for f in ("dns2tcp","dnscat2","iodine")})
    rf_test=read("results/main_canonical_20261018/shared_flow/metrics/random_forest_test_metrics.json")
    sensitivity={name:dict(threshold=item["overall"]["threshold"],benign_fpr=item["by_family"]["normal"]["false_positive_rate"],recall={family:row.get("recall") for family,row in item["by_family"].items() if family!="normal"}) for name,item in rf_test["sensitivity"].items()}
    save("evidence/threshold_sensitivity.json",sensitivity)
    verification=read("reports/ae_replication_20261018/canonical_audit/canonical_verification.json")
    save("evidence/canonical_verification.json",{key:verification[key] for key in ("created_at_utc","errors","verified_against_supplied_sources","canonical_validation","source_to_canonical_exact","source_archive_sha256","canonical_sha256_matches_build_summary","inputs_unchanged_during_audit","limitations")})
    copy("data/processed/canonical_flows.summary.json","data/processed/canonical_flows.summary.json")
    for src,name in [("reports/author16_replication_20261018/analysis/main_provider_table.csv","author16_provider.csv"),("reports/author16_replication_20261018/analysis/seed_macro.csv","author16_seed_macro.csv"),("reports/author16_replication_20261018/analysis/sensitivity_summary.csv","author16_sensitivity.csv"),("reports/author16_replication_20261018/analysis/exact_unique_recall.csv","author16_unique_recall.csv"),("results/rf_improvement_20261018/candidate_summary.csv","rf_optimization_candidates.csv"),("results/rf_improvement_20261018/comparison.csv","rf_optimization_comparison.csv")]:copy(src,"evidence/"+name)
    save("evidence/author16_verification.json",read("reports/author16_replication_20261018/analysis/verification.json"))
    save("evidence/rf_optimization_summary.json",read("results/rf_improvement_20261018/execution_summary.json"))
    save("evidence/rf_optimization_recommendation.json",read("results/rf_improvement_20261018/recommendation.json"))
    save("evidence/benign_shift_diagnostic.json",read("results/rf_improvement_20261018/benign_shift_diagnostic.json"))
    save("evidence/main_verification.json",read("results/main_canonical_20261018/verification.json"))
    save("evidence/rf_optimization_verification.json",read("results/rf_improvement_20261018/verification.json"))
    for source,name in [("reports/preparation_20261017/REPORT_RU.md","initial_research_report.md"),("reports/ae_replication_20261018/REPORT_RU.md","canonical_ae_diagnostics.md"),("reports/author16_replication_20261018/REPORT_RU.md","author16_report.md"),("results/main_canonical_20261018/REPORT_RU.md","main_experiment_report.md"),("results/rf_improvement_20261018/REPORT_RU.md","rf_optimization_report.md"),("reports/multiflow_preparation_20261018/cira_pcap_inventory/REPORT_RU.md","pcap_inventory_report.md")]:copy(source,"evidence/original_reports/"+name)
    save("evidence/project_summary.json",dict(date="2026-10-18",canonical_rows=379015,canonical_features=29,benign_rows=19807,attack_rows=359208,main_test_rows=149825,author16_f1_median=.9840125,author16_auc_median=.99926255,author_article_f1=.99359,author16_pairs=8,article_pairs=30,author16_primary_fits=60,author16_total_fits=92,unit_tests_passed=191,multiflow_real_experiment_run=False,multiflow_synthetic_software_check_passed=True,dnstt_adaptation_run=False,baseline_retained=True,source_archives_missing_now=["CIRA-CIC-DoHBrw-2020-and-DoH-DGA-Malware-Traffic-HKD.zip","CIRA-CIC-DoHBrw-2020-and-DoH-Tunnel-Traffic-HKD.zip","DoH-Tunnel-Traffic-HKD.zip"],canonical_data_included=include_data))
    # Compact memberships preserve exact original sessions, roles and row order.
    source=ROOT/"results/research/preparation_flow_20261017/splits/supervised_baseline_splits.parquet"
    full=pd.read_parquet(source)
    members=full[["canonical_row_id","session_id","split","validation_role"]]
    (STAGE/"data").mkdir(exist_ok=True)
    members.to_parquet(STAGE/"data/shared_membership.parquet",index=False,compression="zstd")
    save("evidence/shared_source_identity.json",dict(canonical_sha256=digest(ROOT/"data/processed/canonical_flows.parquet"),membership_sha256=digest(STAGE/"data/shared_membership.parquet"),original_prepared_split_sha256=digest(source),rows=len(full),rule="exact canonical row identities + original session/split/validation roles; reconstructed Parquet can have a different binary hash"))
    if include_data:
        # Symlinks are staging-only. ZIP stores regular file bytes, never symlinks.
        for rel in ["data/processed/canonical_flows.parquet","data/external/monroy_arxiv2310_v6/author_dataset_v6.zip"]:
            target=STAGE/rel;target.parent.mkdir(parents=True,exist_ok=True);target.symlink_to(ROOT/rel)
    (STAGE/"run.py").write_text(RUNNER)
    (STAGE/"README.md").write_text(README)
    (STAGE/"evidence/REFERENCES.md").write_text(REFERENCES)
    files=[dict(path=str(p.relative_to(STAGE)),bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(STAGE.rglob("*")) if p.is_file()]
    save("MANIFEST.json",dict(files=files,note="Manifest self hash omitted. Dataset symlinks used only during preparation; final ZIP contains regular data bytes."))
    print(json.dumps(dict(staging=str(STAGE),files=len(files),data_included=include_data,logical_bytes=sum(f['bytes'] for f in files)),indent=2))

RUNNER=r'''#!/usr/bin/env python3
"""Single entry point for the portable supervisor package."""
from pathlib import Path
import argparse,json,hashlib,os,sys,time,subprocess
ROOT=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT/"src"))
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):os.environ.setdefault(key,"1")
os.environ.setdefault("MPLBACKEND","Agg")
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/".runtime/matplotlib"))
os.environ.setdefault("TMPDIR",str(ROOT/".runtime/tmp"))

def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(4194304),b""):h.update(b)
 return h.hexdigest()

def setup():
 for name in ("tmp","matplotlib"):(ROOT/".runtime"/name).mkdir(parents=True,exist_ok=True)

def verify():
 manifest=json.loads((ROOT/"MANIFEST.json").read_text())
 bad=[]
 for row in manifest['files']:
  p=ROOT/row['path']
  if not p.is_file() or sha(p)!=row['sha256']:bad.append(row['path'])
 print(json.dumps(dict(files_checked=len(manifest['files']),status='PASS' if not bad else 'FAIL',mismatches=bad),ensure_ascii=False,indent=2))
 if bad:raise SystemExit(1)

def splits():
 import pandas as pd
 import numpy as np
 from doh_detection.research_io import write_json
 canonical=ROOT/'data/processed/canonical_flows.parquet'
 membership=ROOT/'data/shared_membership.parquet'
 if not canonical.is_file():raise SystemExit('Canonical not bundled. Place the original table at data/processed/canonical_flows.parquet; see README.')
 identity=json.loads((ROOT/'evidence/shared_source_identity.json').read_text())
 if sha(canonical)!=identity['canonical_sha256'] or sha(membership)!=identity['membership_sha256']:raise ValueError('Input identity differs from the reviewed data')
 target=ROOT/'results/research/preparation_flow_20261017/splits'
 marker=target/'materialization.json'
 if target.exists():
  if not marker.is_file():raise FileExistsError('Existing split folder has no verified materialization record')
  record=json.loads(marker.read_text())
  if any(sha(target/name)!=checksum for name,checksum in record['files'].items()):raise ValueError('Materialized splits changed')
  return target
 raw=pd.read_parquet(canonical);m=pd.read_parquet(membership)
 ids=m.canonical_row_id.to_numpy()
 np.testing.assert_array_equal(ids,np.arange(len(raw)))
 frame=raw.iloc[ids].reset_index(drop=True)
 for name in ('session_id','split','validation_role','canonical_row_id'):frame[name]=m[name].to_numpy()
 from doh_detection.protocols import audit_split_dataframe
 audit_split_dataframe(frame,mode='supervised')
 target.mkdir(parents=True,exist_ok=False)
 frame.to_parquet(target/'supervised_baseline_splits.parquet',index=False,compression='zstd')
 anomaly=frame.loc[frame.binary_label.eq(0)|frame.split.eq('test')]
 audit_split_dataframe(anomaly,mode='anomaly')
 anomaly.to_parquet(target/'anomaly_detection_splits.parquet',index=False,compression='zstd')
 write_json(marker,dict(canonical_sha256=sha(canonical),membership_sha256=sha(membership),rows=len(frame),files={p.name:sha(p) for p in target.glob('*.parquet')}))
 return target

def reproduce(output_dir,models,require_reference=False):
 import contextlib
 import pandas as pd
 import numpy as np
 import yaml
 from doh_detection.train import train_model
 from doh_detection.evaluate import evaluate_model
 from doh_detection.research_runs import new_run,enriched_report
 from doh_detection.research_io import write_json
 source=splits(); config=yaml.safe_load((ROOT/'configs/research.yaml').read_text())
 out=new_run(output_dir,config,[ROOT/'data/processed/canonical_flows.parquet',ROOT/'data/shared_membership.parquet',source/'supervised_baseline_splits.parquet'])
 target=out/'shared_flow';target.mkdir()
 started=time.perf_counter();reports={}
 with (out/'run.log').open('w') as log,contextlib.redirect_stdout(log):
  for model in models:
   path=source/('supervised_baseline_splits.parquet' if model=='random_forest' else 'anomaly_detection_splits.parquet')
   artifact=train_model(model,split_path=path,output_dir=target/'models',config=config,seed=42)
   result=evaluate_model(artifact,split_path=path,output_dir=target,split_name='test')
   frame=pd.read_parquet(path);test=frame.loc[frame.split.eq('test')].reset_index(drop=True)
   pred=pd.read_parquet(result['predictions_file'])
   report=enriched_report(test,pred.anomaly_score.to_numpy(),result['metrics']['overall']['threshold'],config)
   write_json(target/'metrics'/(model+'_research_metrics.json'),report)
   reports[model]=dict(known_recall=report['endpoints']['known_CIRA']['recall'],unseen_tunnel_recall=report['endpoints']['unseen_tunnel_tools']['recall'],dga_recall=report['endpoints']['DGA']['recall'],benign_fpr=report['benign_reference']['false_positive_rate'],test_rows=len(test))
 reference=json.loads((ROOT/'evidence/main_metrics.json').read_text())
 matches={}
 for name,row in reports.items():
  expected=reference[name]
  values=[expected['endpoints'][key]['recall'] for key in ('known_CIRA','unseen_tunnel_tools','DGA')]+[expected['benign_reference']['false_positive_rate']]
  matches[name]=bool(np.allclose([row[k] for k in ('known_recall','unseen_tunnel_recall','dga_recall','benign_fpr')],values,rtol=0,atol=1e-12))
 summary=dict(status='complete',seconds=time.perf_counter()-started,models=reports,reference_metrics_match=matches,test_rows_preserved=149825)
 write_json(out/'portable_verification.json',summary)
 print(json.dumps(summary,indent=2,ensure_ascii=False))
 if require_reference and not all(matches.values()):raise SystemExit(1)
 return out

def main():
 p=argparse.ArgumentParser(description=__doc__)
 sub=p.add_subparsers(dest='command',required=True)
 sub.add_parser('overview');sub.add_parser('verify');sub.add_parser('tests')
 rep=sub.add_parser('reproduce');rep.add_argument('--models',nargs='+',choices=['random_forest','autoencoder','isolation_forest'],default=['random_forest']);rep.add_argument('--output-dir',type=Path,default=ROOT/'results/main_canonical_20261018');rep.add_argument('--require-reference',action='store_true')
 opt=sub.add_parser('optimize');opt.add_argument('--output-dir',type=Path,default=ROOT/'results/rf_improvement_20261018')
 loto=sub.add_parser('loto');loto.add_argument('--output-dir',type=Path,default=ROOT/'results/cira_loto')
 author=sub.add_parser('author16');author.add_argument('mode',choices=['audit','smoke','run']);author.add_argument('--output-dir',type=Path,required=True)
 args=p.parse_args();os.chdir(ROOT)
 if args.command=='overview':
  print((ROOT/'evidence/project_summary.json').read_text());return
 if args.command=='verify':verify();return
 setup()
 if args.command=='reproduce':reproduce(args.output_dir,args.models,args.require_reference)
 elif args.command=='optimize':
  if not (ROOT/'results/main_canonical_20261018/provenance.json').is_file():reproduce(ROOT/'results/main_canonical_20261018',['random_forest'],True)
  from doh_detection.rf_improvement import run_study
  run_study(args.output_dir)
 elif args.command=='loto':
  from doh_detection.research_runs import run_loto
  import yaml
  source=splits();config=yaml.safe_load((ROOT/'configs/research.yaml').read_text())
  run_loto(source/'supervised_baseline_splits.parquet',args.output_dir,config,['random_forest'])
 elif args.command=='author16':
  path=ROOT/'data/external/monroy_arxiv2310_v6/author_dataset_v6.zip'
  if not path.is_file():raise SystemExit('Optional author dataset missing; see README.')
  subprocess.run([sys.executable,str(ROOT/'scripts/18_author16_replication.py'),args.mode,'--output',str(args.output_dir)],check=True)
 elif args.command=='tests':
  import unittest
  loader=unittest.TestLoader();suite=loader.discover(str(ROOT/'tests'),pattern='test_rf*.py');suite.addTests(loader.discover(str(ROOT/'tests'),pattern='test_relative_features.py'))
  result=unittest.TextTestRunner(verbosity=2).run(suite)
  raise SystemExit(0 if result.wasSuccessful() else 1)
if __name__=='__main__':main()
'''

README=r'''# DoH Research - пакет для научного руководителя

Дата среза: 18 октября 2026. Основной документ передаётся отдельным PDF.

## Начать здесь

- `python run.py overview` - краткое состояние проекта, без дополнительных библиотек.
- `python run.py verify` - SHA256 всех входящих файлов, без дополнительных библиотек.
- `src/` - полный исследовательский код; `configs/` - настройки; `tests/` - проверки.
- `evidence/` - реальные сводные метрики, исходные отчёты и provenance excerpts.
- `data/` - один canonical Parquet, compact row memberships и небольшой author16 ZIP, если выбрана версия с данными. PCAP и исходные многогигабайтные архивы исключены.

## Воспроизвести главный RF

Откройте терминал В ЭТОЙ папке (рядом с run.py). Python 3.12 рекомендуется.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py verify
python run.py reproduce --require-reference
```

Для Windows активация: `.venv\Scripts\activate`. Это команды для компьютера получателя; окружение не включается в передачу. `python run.py verify` и `overview` работают до установки научных библиотек.

Результат: `results/main_canonical_20261018/`. Код обучает НОВУЮ модель, сохраняет preprocessing, threshold, predictions, metrics, run.log и portable_verification.json. Проверяются все 149825 test rows, включая 2817 benign; test не уменьшается. Ожидаемые RF recall: known99.9734%, HKD tunnels67.0787%, DGA93.9459%, benign FPR0.7100%. На измеренной среде обучение/оценка занимает десятки секунд, около1-2 GB RAM. Восстановление двух полных split tables добавляет около65 MB только на компьютере, где запускают повторение. Дальнейшие команды переиспользуют их.

Числа в PDF относятся к исходным уже выполненным запускам. portable_verification.json сравнивает фактически повторенные метрики с ними; при иных версиях библиотек возможны отличия. `--require-reference` завершает команду с ошибкой при несовпадении.

Все три модели на одинаковом test:

```bash
python run.py reproduce --models random_forest autoencoder isolation_forest --output-dir results/three_models
```

Целевой calibration FPR1% не гарантирует test FPR1%. Historical test уже исследовался; это воспроизводимый development benchmark.

## Дополнительные серии - запускать только при необходимости

```bash
python run.py tests
python run.py loto --output-dir results/loto_repeat
python run.py optimize --output-dir results/rf_optimization_repeat
```

`tests`: 46 новых focused tests RF/relative features, секунды. Полный проект прошёл191test; часть полной suite использует optional TensorFlow.
`loto`: три RF с полностью исключённым CIRA tool; минуты, может создать200-300 MB восстановленных splits/результатов.
`optimize`: восемь кандидатов×три внутренних folds+один final fit; измерено11.5минут и около5 MB результатов;1-3 GB RAM. Candidate forests сохраняются только в памяти. При отсутствии стандартного baseline он сначала воспроизводится автоматически. В исходной серии ни один кандидат не выполнил внутренний FPR criterion; incumbent сохранён.

Для author16 нужен optional ZIP в `data/external/monroy_arxiv2310_v6/author_dataset_v6.zip` и TensorFlow:

```bash
python -m pip install -r requirements-author16.txt
python run.py author16 audit --output-dir reports/author16_audit
python run.py author16 smoke --output-dir results/author16_smoke
python run.py author16 run --output-dir results/author16_repeat
```

Author16 run:92fits, около3минут на исходном Mac,1-2 GB RAM, около150 MB новых результатов. Smoke - только software check. Это отдельная схема16features, не canonical29. Доступно8из30сочетаний статьи.

Старые scripts/01-26 сохранены как код всего проекта. Некоторые исторические команды требуют omitted raw archives/PCAP и прежних путей результатов; переносимые команды перечислены ВЫШЕ в run.py. Не запускать массово всю папку scripts.

## Научные границы

- Canonical исторически точно сопоставлен предоставленным CSV; upstream labels и независимость captures не доказаны. Три исходных ZIP позднее отсутствуют в рабочем проекте; пакет не позволяет повторить source-to-canonical comparison без их получения.
- Полное source data происхождение указано в canonical summary/evidence; raw PCAP и extraction settings не подменяются готовой таблицей.
- HKD attacks меняют и family, и dataset. CIRA benign reference не является HKD benign FPR.
- Связанные профили/session groups изолированы. Повторы HKD сохранены с исходными весами; это не независимые clients/captures.
- Author16 partial replication с явными предположениями; отсутствие остальных22сочетаний не исправляется переименованием canonical columns.
- Реального multi-flow результата нет. Causal exporter/windows/модели реализованы и проверены программно; synthetic results не научные результаты.
- Добавление DNSTT в train - следующий ПЛАН, ещё не выполнено. После включения в train его нельзя называть unknown.

Исходные научные данные и прошлые результаты в рабочем проекте не изменялись при подготовке этого handoff. Архив не содержит venv, caches, PCAP, сотни старых моделей или символические ссылки. Закреплённые output guards ограничивают запись папкой пакета; для повторного запуска укажите новый output-dir.
'''

REFERENCES='''# Основные источники

1. S. A. Salinas Monroy, A. Kumar Gupta, G. Wahlstedt. Detection of Malicious DNS-over-HTTPS Traffic: An Anomaly Detection Approach using Autoencoders. arXiv:2310.11325, 2023. https://arxiv.org/abs/2310.11325
2. Canadian Institute for Cybersecurity, UNB. CIRA-CIC-DoHBrw-2020: описание сценариев, адресов и данных. https://www.unb.ca/cic/datasets/dohbrw-2020.html
3. M. MontazeriShatoori, L. Davidson, G. Kaur, A. H. Lashkari. Detection of DoH Tunnels using Time-series Classification of Encrypted Traffic. IEEE Cyber Science and Technology Congress, 2020. Citation required by CIRA data source; see official dataset page.
4. Authors' DNS-over-HTTPS Traffic Data, Kaggle version6. https://www.kaggle.com/datasets/c476aa5f595a6534dacc6da7765f4330a9cff48f317836b89d4551f86ec0f1f7

CIRA/HKD source CSV archive identities and author16 ZIP SHA256 are recorded in data summaries/evidence. Inclusion establishes continuity with the local reviewed inputs, not independent verification of original generation labels.
'''

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--no-data',action='store_true');p.add_argument('--zip',action='store_true');a=p.parse_args()
    if not a.zip:stage(not a.no_data)
    else:
        DELIVERY.mkdir(parents=True,exist_ok=True);dest=DELIVERY/'DoH_Code_and_Data.zip'
        if dest.exists():raise FileExistsError(dest)
        with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
            for path in sorted(STAGE.rglob('*')):
                if path.is_file():archive.write(path,arcname='DoH_Research/'+str(path.relative_to(STAGE)))
        with zipfile.ZipFile(dest) as archive:
            bad=archive.testzip()
            if bad:raise ValueError('ZIP CRC failed: '+bad)
        print(json.dumps(dict(path=str(dest),bytes=dest.stat().st_size,sha256=digest(dest)),indent=2))
