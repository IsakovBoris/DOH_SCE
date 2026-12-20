#!/usr/bin/env python3
"""Build a code-and-summary-only handoff; scientific datasets stay external."""
from pathlib import Path
import hashlib,json,shutil,zipfile
ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'reports/supervisor_package_20261018/staging/DoH_Research'
WORK=ROOT/'reports/supervisor_code_only_20261020'
STAGE=WORK/'staging/DoH_Research'
OUT=ROOT/'deliverables/supervisor_code_only_20261020'

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for chunk in iter(lambda:f.read(4194304),b''):h.update(chunk)
 return h.hexdigest()

def save(p,value):
 p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')

EXTERNAL=r"""
def data_spec(mode):
 spec=json.loads((ROOT/'DATA_REQUIREMENTS.json').read_text())
 return [row for row in spec['inputs'] if row['group']==mode]

def verify_data(mode='main',fatal=True):
 rows=[]
 for item in data_spec(mode):
  path=ROOT/item['path']
  status='MISSING' if not path.is_file() else ('PASS' if sha(path)==item['sha256'] else 'HASH_MISMATCH')
  rows.append(dict(path=item['path'],status=status,required_for=item['required_for']))
 valid=all(row['status']=='PASS' for row in rows)
 if not valid or not fatal:
  print(json.dumps(dict(status='PASS' if valid else 'FAIL',group=mode,inputs=rows,instruction='See README.md and DATA_REQUIREMENTS.json; use python run.py attach-data to copy reviewed inputs.'),indent=2))
 if not valid and fatal:raise SystemExit(2)
 return valid

def attach_data(args):
 import shutil
 supplied={key:getattr(args,key) for key in ('canonical','membership','author16') if getattr(args,key) is not None}
 if not supplied:raise SystemExit('Supply --canonical, --membership and/or --author16; see README.md.')
 spec=json.loads((ROOT/'DATA_REQUIREMENTS.json').read_text())
 plan=[]
 for item in spec['inputs']:
  if item['id'] not in supplied:continue
  source=supplied[item['id']].expanduser().resolve()
  target=ROOT/item['path']
  if not source.is_file():raise SystemExit('Input file does not exist: '+str(source))
  if sha(source)!=item['sha256']:raise SystemExit('Input SHA256 mismatch: '+item['id'])
  if target.exists() and (not target.is_file() or sha(target)!=item['sha256']):raise SystemExit('Refusing to replace a different existing input: '+str(target))
  plan.append((source,target,item))
 attached=[]
 for source,target,item in plan:
  if not target.exists():
   target.parent.mkdir(parents=True,exist_ok=True)
   with source.open('rb') as reader,target.open('xb') as writer:shutil.copyfileobj(reader,writer,4194304)
   if sha(target)!=item['sha256']:raise SystemExit('Copied input did not pass SHA256: '+item['id'])
  attached.append(dict(id=item['id'],path=item['path'],status='PASS'))
 print(json.dumps(dict(status='PASS',operation='copy reviewed external inputs into this extracted package',inputs=attached),indent=2))
"""

README=r"""# DoH Research - code and summary results only

Research snapshot: 18 October 2026. Code-only handoff: 20 October 2026.
The English overview PDF is supplied separately.

## What this package contains

- `run.py`: one entry point for the supported portable commands.
- `src/`, `configs/`, `scripts/`, `tests/`: research implementation, settings and software checks.
- `evidence/`: saved aggregate metrics, diagnostic summaries, figures and historical reports.
- `DATA_REQUIREMENTS.json`: exact identities and destination paths of the separately supplied inputs.
- `data/processed/canonical_flows.summary.json`: aggregate dataset description, not the row-level table.

No canonical rows, row-level split memberships, author dataset ZIP, PCAPs, prediction tables,
trained models, environments or caches are included. The original project and its data remain unchanged.

## Inspect without datasets or scientific dependencies

Open a terminal in this extracted directory, next to `run.py`:

```bash
python run.py overview
python run.py verify
```

`verify` checks the package manifest only. It does not claim that external datasets are present.
Saved scientific results are in `evidence/main_metrics.json`, `loto_metrics.json`,
`author16_provider.csv`, `rf_optimization_candidates.csv` and the accompanying summaries.
The historical reports describe the original project, and may refer to paths omitted from this handoff.

## Install the numerical environment

Python 3.12 is recommended. macOS/Linux:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py tests
```

Windows activation: `.venv\Scripts\activate`.
The focused suite has 46 RF/relative-feature tests and needs no external datasets.
The full original project passed 191 tests; optional TensorFlow is needed for parts of that full suite.

## Connect separately supplied data

Two exact reviewed files are needed for the main experiment:

| Input | Destination inside this extracted directory | Purpose |
|---|---|---|
| Canonical flow table | `data/processed/canonical_flows.parquet` | 379,015 flows, including all original multiplicities |
| Compact split membership | `data/shared_membership.parquet` | Exact row order, session groups, train/validation/test and selection/calibration roles |

File sizes and SHA256 values are listed in `DATA_REQUIREMENTS.json`.
The membership file is required for exact replay; it is not a feature table and is not bundled here.
Do not randomly regenerate it or rename another split file to replace it.

Use the two files supplied separately by the project owner:

```bash
python run.py attach-data \
  --canonical "/path/to/canonical_flows.parquet" \
  --membership "/path/to/shared_membership.parquet"
python run.py verify-data
```

`attach-data` checks every supplied source checksum before copying. It copies the reviewed files
into the paths above, leaves the original files untouched and refuses to overwrite a different
existing file. It creates about 52 MB locally for the two main inputs; it does not modify this ZIP.
Repeated attachment of identical inputs is allowed.

For Boris's current project, the sources already exist at:

- `/Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project/data/processed/canonical_flows.parquet`
- `/Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project/reports/supervisor_package_20261018/staging/DoH_Research/data/shared_membership.parquet`

These paths locate existing reviewed files; a recipient uses their own separately supplied copies.
`DATA_REQUIREMENTS.json` also records their paths relative to the original project.

## Reproduce the main results after attachment

```bash
python run.py reproduce --require-reference
```

This trains a new RF and evaluates all 149,825 test rows, including 2,817 benign rows.
Expected recall: known CIRA 99.9734%, unseen HKD tunnels 67.0787%, DGA 93.9459%;
benign FPR 0.7100%. Results go to `results/main_canonical_20261018/`, including models,
predictions, metrics, `run.log` and `portable_verification.json`.
The measured environment takes seconds to tens of seconds and about 1-2 GB RAM.
Materializing the original split tables adds about 65 MB locally; subsequent commands reuse them.
Library versions or platforms can affect exact reproducibility. `--require-reference` fails when
the principal reference metrics do not match. Use a new output directory for each new run.

To repeat all three models:

```bash
python run.py reproduce --models random_forest autoencoder isolation_forest \
  --output-dir results/three_models --require-reference
```

## Optional studies

All commands below run from this extracted directory.

```bash
python run.py loto --output-dir results/loto_repeat
python run.py optimize --output-dir results/rf_optimization_repeat
```

Both require the two main inputs. LOTO fits three RF models with an entire CIRA tool held out:
minutes of runtime and potentially 200-300 MB of local split/results files.
Optimization fits eight candidates on three inner folds, then one final model: originally
11.5 minutes, 1-3 GB RAM and about 5 MB of results. Candidate forests are not saved.
The standard baseline is reproduced first if absent. None of the original candidates met the
internal FPR constraint; the incumbent baseline was retained.

Author16 is separate and requires the original 7.79 MB author dataset ZIP plus TensorFlow:

```bash
python run.py attach-data --author16 "/path/to/author_dataset_v6.zip"
python run.py verify-data --group author16
python -m pip install -r requirements-author16.txt
python run.py author16 audit --output-dir reports/author16_audit
python run.py author16 smoke --output-dir results/author16_smoke
python run.py author16 run --output-dir results/author16_repeat
```

The archive is copied to `data/external/monroy_arxiv2310_v6/author_dataset_v6.zip`.
A reference to a ZIP outside this tree is insufficient: the author16 loader requires an internal file.
Original source location:
`/Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project/data/external/monroy_arxiv2310_v6/author_dataset_v6.zip`.
Author16 run: 92 research fits, approximately 3 minutes on the original Mac, 1-2 GB RAM and
150 MB of local results. Smoke checks software only. This is the separate 16-feature setting,
covering 8 of 30 paper combinations, rather than canonical29.

The historical `scripts/01-26` entry points are retained for review. Some require omitted raw
archives/PCAPs or original result paths. Use the `run.py` commands above for this portable package;
do not execute the entire scripts directory indiscriminately.

## Scientific limits

- The canonical assembly historically matched the supplied CSVs exactly. That does not independently
  validate upstream labels or capture independence. Three historical source ZIPs are now missing;
  this package cannot repeat source-to-canonical comparison without them.
- External HKD evaluation changes both attack family and dataset. CIRA benign FPR is not HKD benign FPR.
- Related profiles/session groups are isolated, but they are not verified independent acquisition runs.
  Original HKD multiplicities remain weighted; conditional intervals are not population guarantees.
- The historical test has already been explored. This is a reproducible development benchmark,
  not a newly blinded test. A calibration target of 1% does not guarantee a test FPR of 1%.
- Author16 is a partial replication with explicit training assumptions; 22 unavailable combinations
  cannot be recreated by renaming canonical columns.
- Multi-flow code passed synthetic checks, but the main real-sequence experiment has not been run.
- Adding dnstt to training is planned, not completed. Once included, dnstt must be evaluated as known.

Package integrity (`verify`), external input identity (`verify-data`) and scientific validity are
separate checks. Scientific outputs and external source files were not modified to build this handoff.
"""

def build():
 STAGE.mkdir(parents=True,exist_ok=False)
 excluded={'MANIFEST.json','data/processed/canonical_flows.parquet','data/shared_membership.parquet','data/external/monroy_arxiv2310_v6/author_dataset_v6.zip'}
 copied=[]
 for path in sorted(SOURCE.rglob('*')):
  if not path.is_file():continue
  rel=path.relative_to(SOURCE)
  if str(rel) in excluded or '__pycache__' in rel.parts:continue
  if path.suffix in ('.parquet','.pcap','.pcapng','.zip','.joblib','.pkl','.h5','.keras'):raise ValueError('Unexpected binary/row-level payload: '+str(rel))
  target=STAGE/rel;target.parent.mkdir(parents=True,exist_ok=True)
  shutil.copy2(path,target);copied.append(str(rel))
 identity=json.loads((SOURCE/'evidence/shared_source_identity.json').read_text())
 inputs=[]
 for ident,group,rel,source,purpose in [
  ('canonical','main','data/processed/canonical_flows.parquet',ROOT/'data/processed/canonical_flows.parquet','Training and evaluation feature rows; required by reproduce, loto and optimize'),
  ('membership','main','data/shared_membership.parquet',SOURCE/'data/shared_membership.parquet','Exact canonical row identities, session groups, split and validation roles; required by reproduce, loto and optimize'),
  ('author16','author16','data/external/monroy_arxiv2310_v6/author_dataset_v6.zip',ROOT/'data/external/monroy_arxiv2310_v6/author_dataset_v6.zip','Optional separate author16 audit and replication')]:
  inputs.append(dict(id=ident,group=group,path=rel,source_project_relative_path=str(source.relative_to(ROOT)),bytes=source.stat().st_size,sha256=sha(source),required_for=purpose,bundled=False))
 assert inputs[0]['sha256']==identity['canonical_sha256'] and inputs[1]['sha256']==identity['membership_sha256']
 save(STAGE/'DATA_REQUIREMENTS.json',dict(package='code and aggregate results only',inputs=inputs,note='Datasets and row-level memberships are supplied separately. verify checks package files; verify-data checks external inputs.'))
 overview=json.loads((STAGE/'evidence/project_summary.json').read_text())
 overview.update(canonical_data_included=False,membership_data_included=False,author16_data_included=False,handoff_date='2026-10-20',handoff_mode='code_and_summary_only')
 save(STAGE/'evidence/project_summary.json',overview)
 runner=(STAGE/'run.py').read_text()
 runner=runner.replace('\ndef splits():',EXTERNAL+'\ndef splits():',1)
 old=" if not canonical.is_file():raise SystemExit('Canonical not bundled. Place the original table at data/processed/canonical_flows.parquet; see README.')"
 assert old in runner
 runner=runner.replace(old," verify_data('main')",1)
 old=" sub.add_parser('overview');sub.add_parser('verify');sub.add_parser('tests')"
 new=old+"\n vd=sub.add_parser('verify-data');vd.add_argument('--group',choices=['main','author16'],default='main')\n attach=sub.add_parser('attach-data');attach.add_argument('--canonical',type=Path);attach.add_argument('--membership',type=Path);attach.add_argument('--author16',type=Path)"
 assert old in runner;runner=runner.replace(old,new,1)
 old=" if args.command=='verify':verify();return\n setup()"
 new=" if args.command=='verify':verify();return\n if args.command=='verify-data':raise SystemExit(0 if verify_data(args.group,fatal=False) else 2)\n if args.command=='attach-data':attach_data(args);return\n if args.command in ('reproduce','loto','optimize'):verify_data('main')\n if args.command=='author16':verify_data('author16')\n setup()"
 assert old in runner;runner=runner.replace(old,new,1)
 compile(runner,'run.py','exec')
 (STAGE/'run.py').write_text(runner)
 (STAGE/'README.md').write_text(README)
 (STAGE/'scripts').mkdir(exist_ok=True)
 shutil.copy2(Path(__file__),STAGE/'scripts'/Path(__file__).name)
 figure_source=ROOT/'reports/supervisor_package_20261018/figures'
 for file in figure_source.glob('*.png'):
  target=STAGE/'evidence/figures'/file.name;target.parent.mkdir(exist_ok=True);shutil.copy2(file,target)
 files=[dict(path=str(p.relative_to(STAGE)),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(STAGE.rglob('*')) if p.is_file()]
 save(STAGE/'MANIFEST.json',dict(files=files,note='Manifest self hash omitted. External scientific inputs are not included in this manifest or archive.'))
 OUT.mkdir(parents=True,exist_ok=True)
 dest=OUT/'DoH_Code_and_Results.zip'
 with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for file in sorted(STAGE.rglob('*')):
   if file.is_file():z.write(file,arcname='DoH_Research/'+str(file.relative_to(STAGE)))
 with zipfile.ZipFile(dest) as z:
  assert z.testzip() is None
  assert not any(name.endswith(('.parquet','.pcap','.pcapng','.zip','.joblib','.pkl','.h5','.keras')) for name in z.namelist())
 result=dict(path=str(dest),bytes=dest.stat().st_size,sha256=sha(dest),files=len(files)+1,dataset_payloads_included=False,crc='PASS')
 save(WORK/'build_verification.json',result)
 print(json.dumps(result,indent=2))
if __name__=='__main__':build()
