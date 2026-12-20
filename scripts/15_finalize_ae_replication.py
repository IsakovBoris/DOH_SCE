#!/usr/bin/env python3
"""Verify immutable inputs/results and inventory newly created research files."""
from pathlib import Path
import argparse,json,hashlib,zipfile
ROOT=Path(__file__).resolve().parents[1]

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-dir',type=Path,required=True)
    parser.add_argument('--run',type=Path)
    parser.add_argument('--analysis',type=Path)
    parser.add_argument('--snapshot',action='store_true',help='Create immutable before-manifest before a new study')
    parser.add_argument('--additional-run',type=Path,action='append',default=[])
    args=parser.parse_args();report=args.report_dir.resolve()
    if not report.is_relative_to(ROOT) or report.is_relative_to(ROOT/'sources'):raise ValueError('Report must be inside selected project, outside sources')
    if args.snapshot:
        report.mkdir(parents=True,exist_ok=True)
        before={}
        for folder in ('sources','data','results','results_v0','reports'):
            for p in (ROOT/folder).rglob('*'):
                if p.is_file() and p.name!='.DS_Store' and not p.is_relative_to(report):
                    before[str(p.relative_to(ROOT))]={'bytes':p.stat().st_size,'sha256':digest(p)}
        with (report/'preservation_before.json').open('x') as f:json.dump(before,f,indent=2)
        print('Protected snapshot files:',len(before));return
    if args.run is None or args.analysis is None:parser.error('--run and --analysis required unless --snapshot')
    run=args.run.resolve();analysis=args.analysis.resolve()
    directories=(report,run,analysis,*(p.resolve() for p in args.additional_run))
    if any(not p.is_relative_to(ROOT) or p.is_relative_to(ROOT/'sources') for p in directories):
        raise ValueError('All outputs must remain inside selected project, outside sources')
    before=json.loads((report/'preservation_before.json').read_text());changed=[]
    for name,old in before.items():
        p=ROOT/name
        if not p.is_file() or p.stat().st_size!=old['bytes'] or digest(p)!=old['sha256']:changed.append(name)
    preservation={'protected_files_checked':len(before),'unchanged':not changed,'changed_or_missing':changed}
    with (report/'preservation_after.json').open('x') as f:json.dump(preservation,f,indent=2)
    if changed:raise SystemExit('Immutable input/result verification FAILED')
    names=[
        'src/doh_detection/ae_replication.py','src/doh_detection/canonical_verification.py',
        'src/doh_detection/models/paper_autoencoder.py','scripts/12_verify_canonical_sources.py',
        'scripts/13_autoencoder_replication.py','scripts/14_analyze_ae_replication.py',
        'scripts/15_finalize_ae_replication.py','scripts/17_ae_normal_scope_diagnostic.py','scripts/python_replication.sh',
        'configs/ae_replication.yaml','requirements.ae-replication.txt','requirements.ae-replication.lock.txt',
        'tests/test_ae_replication.py','tests/test_canonical_verification.py','tests/test_paper_autoencoder.py',
        'docs/AUTOENCODER_PAPER_PROTOCOL_RU.md','docs/AUTOENCODER_REPLICATION_RU.md']
    implementation=[ROOT/n for n in names if (ROOT/n).is_file()]
    outputs=[p for directory in directories for p in directory.rglob('*')
        if p.is_file() and p.name not in {'files_manifest.json','analysis_bundle.zip'}]
    manifest={'implementation':[{'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':digest(p)} for p in implementation],
        'outputs':[{'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':digest(p)} for p in sorted(set(outputs))],
        'excluded_technical':['.venv-ae-replication/','.venv-ae-replication-arm64/','.runtime/pip-cache/','.runtime/tmp/','.runtime/keras/']}
    with (report/'files_manifest.json').open('x') as f:json.dump(manifest,f,indent=2)
    # Compact analysis bundle intentionally omits original data and fitted models.
    selected=implementation+[report/'files_manifest.json']
    selected += [p for p in outputs if p.suffix in ('.json','.md','.csv','.log','.png')]
    with zipfile.ZipFile(report/'analysis_bundle.zip','x',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(set(selected)):z.write(p,p.relative_to(ROOT))
    with zipfile.ZipFile(report/'analysis_bundle.zip') as z:
        if z.testzip() is not None:raise RuntimeError('Bundle CRC verification failed')
    print(json.dumps({'preservation':preservation,'implementation_files':len(implementation),
        'output_files':len(outputs),'bundle_bytes':(report/'analysis_bundle.zip').stat().st_size},indent=2))

if __name__=='__main__':main()
