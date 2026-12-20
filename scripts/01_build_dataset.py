#!/usr/bin/env python3
"""Build the canonical DoH dataset without modifying source archives.

Requires: numpy, pandas, pyarrow. NaN is deliberately preserved; no imputation.
Run: python scripts/01_build_dataset.py
     python scripts/01_build_dataset.py [--sources PATH] [--output PATH]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / 'src'))
from doh_detection.schema import FEATURE_COLUMNS as FEATURES
from doh_detection.schema import METADATA_COLUMNS as METADATA
from doh_detection.clean_data import flow_rate_diagnostics

SCHEMA = METADATA + FEATURES + ['Label']
TUNNEL_COUNTS = {'dns2tcp': 167486, 'dnscat2': 35770, 'iodine': 46580,
                 'dnstt': 46080, 'tcp-over-dns': 30040, 'tuns': 29040}
DGA_COUNTS = {'padcrypt': 840, 'sisron': 744, 'tinba': 1808, 'zloader': 820}
FAMILY_COUNTS = {'normal': 19807, **TUNNEL_COUNTS,
                 **{k.title() if k != 'padcrypt' else 'PadCrypt': v for k, v in DGA_COUNTS.items()}}
NAN_ROWS = {'normal': 61, 'dns2tcp': 199, 'dnscat2': 28, 'iodine': 56,
            'dnstt': 0, 'tcp-over-dns': 0, 'tuns': 0,
            'PadCrypt': 0, 'Sisron': 0, 'Tinba': 0, 'Zloader': 1}
NAN_FEATURES = ['ResponseTimeTimeMedian', 'ResponseTimeTimeSkewFromMedian']
KNOWN = {'dns2tcp', 'dnscat2', 'iodine'}
TUNNEL_ZIP = 'CIRA-CIC-DoHBrw-2020-and-DoH-Tunnel-Traffic-HKD.zip'
DGA_ZIP = 'CIRA-CIC-DoHBrw-2020-and-DoH-DGA-Malware-Traffic-HKD.zip'


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def check_counts(series: pd.Series, expected: dict, context: str) -> None:
    actual = series.value_counts(dropna=False).to_dict()
    require(actual == expected, f'{context}: counts mismatch: {actual}; expected {expected}')


def read_csv(archive: Path, basename: str) -> pd.DataFrame:
    with zipfile.ZipFile(archive) as z:
        matches = [n for n in z.namelist() if Path(n).name == basename]
        require(len(matches) == 1, f'{archive}: expected exactly one {basename}')
        with z.open(matches[0]) as f:
            df = pd.read_csv(f, encoding='utf-8-sig', dtype={
                'SourceIP': 'string', 'DestinationIP': 'string',
                'TimeStamp': 'string', 'Label': 'string'})
    require(list(df.columns) == SCHEMA, f'{basename}: unexpected schema {list(df.columns)}')
    require(not df[METADATA + ['Label']].isna().any().any(), f'{basename}: missing metadata/label')
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors='raise').astype('float64')
    require(not np.isinf(df[FEATURES].to_numpy()).any(), f'{basename}: infinite feature values')
    for col in ['SourcePort', 'DestinationPort']:
        values = pd.to_numeric(df[col], errors='raise')
        require(bool(((values >= 0) & (values <= 65535) & (values % 1 == 0)).all()),
                f'{basename}: invalid {col}')
        df[col] = values.astype('uint16')
    require(not df[['SourceIP', 'DestinationIP', 'TimeStamp', 'Label']].apply(
        lambda s: s.str.strip().eq('')).any().any(), f'{basename}: blank metadata/label')
    return df


def check_missing(df: pd.DataFrame) -> dict:
    require(not np.isinf(df[FEATURES].to_numpy()).any(), 'Canonical features contain Inf')
    mask = df[FEATURES].isna()
    require(set(mask.columns[mask.any()]) == set(NAN_FEATURES), 'Unexpected NaN columns')
    require(mask[NAN_FEATURES[0]].equals(mask[NAN_FEATURES[1]]), 'NaN masks differ')
    actual = {family: int(mask.loc[df.family.eq(family)].any(axis=1).sum())
              for family in NAN_ROWS}
    require(actual == NAN_ROWS, f'Unexpected NaN counts: {actual}')
    require(not df[METADATA + ['family', 'binary_label', 'dataset', 'attack_status']].isna().any().any(),
            'Missing canonical metadata or labels')
    return {'policy': 'preserve; fit imputation only on the training partition later',
            'cells': int(mask.sum().sum()), 'rows': int(mask.any(axis=1).sum()),
            'by_feature': {k: int(v) for k, v in mask.sum().items() if v},
            'rows_by_family': actual, 'infinite_cells': 0}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def build(sources: Path, output: Path) -> dict:
    require(not output.resolve().is_relative_to(sources.resolve()),
            'Output must be outside the read-only source directory')
    tunnel_path, dga_path = sources / TUNNEL_ZIP, sources / DGA_ZIP
    t2 = read_csv(tunnel_path, 'l2-total-add.csv')
    t3 = read_csv(tunnel_path, 'l3-total-add.csv')
    d2 = read_csv(dga_path, 'l2-total-malware.csv')
    d3 = read_csv(dga_path, 'l3-malware.csv')
    check_counts(t2.Label, {'Benign': 19807, 'Malicious': 354996}, 'Tunnel L2')
    check_counts(d2.Label, {'Benign': 19807, 'Malicious': 4212}, 'DGA L2')
    check_counts(t3.Label, TUNNEL_COUNTS, 'Tunnel L3')
    check_counts(d3.Label, DGA_COUNTS, 'DGA L3')
    normal = t2.loc[t2.Label.eq('Benign')].reset_index(drop=True).copy()
    other_normal = d2.loc[d2.Label.eq('Benign')].reset_index(drop=True)
    # Metadata matches row-for-row, including multiplicity. Numerical precision
    # differs between archives, so never concatenate or blindly drop_duplicates.
    require(normal[METADATA].equals(other_normal[METADATA]), 'Normal metadata/order mismatch')
    require(normal[FEATURES].isna().equals(other_normal[FEATURES].isna()), 'Normal NaN masks mismatch')
    duplicate_count = int(normal.duplicated().sum())
    require(duplicate_count == 1, f'Unexpected within-source normal duplicates: {duplicate_count}')
    normal_close = np.isclose(normal[FEATURES], other_normal[FEATURES],
                              rtol=1e-7, atol=1e-8, equal_nan=True)
    normal['family'], normal['binary_label'] = 'normal', 0
    normal['dataset'], normal['attack_status'] = 'CIRA', 'benign'
    t3 = t3.copy()
    t3['family'], t3['binary_label'] = t3.Label, 1
    t3['dataset'] = np.where(t3.Label.isin(KNOWN), 'CIRA', 'Tunnel-HKD')
    t3['attack_status'] = np.where(t3.Label.isin(KNOWN), 'known', 'unseen')
    d3 = d3.copy()
    d3['family'] = d3.Label.map({'padcrypt': 'PadCrypt', 'sisron': 'Sisron',
                               'tinba': 'Tinba', 'zloader': 'Zloader'})
    d3['binary_label'], d3['dataset'], d3['attack_status'] = 1, 'DGA-HKD', 'unseen'
    columns = METADATA + FEATURES + ['family', 'binary_label', 'dataset', 'attack_status']
    canonical = pd.concat([normal[columns], t3[columns], d3[columns]], ignore_index=True)
    canonical['binary_label'] = canonical.binary_label.astype('uint8')
    for col in ['family', 'dataset', 'attack_status']:
        canonical[col] = canonical[col].astype('string')
    check_counts(canonical.family, FAMILY_COUNTS, 'Canonical families')
    require(len(canonical) == 379015, 'Unexpected canonical total')
    check_counts(canonical.binary_label, {0: 19807, 1: 359208}, 'Binary labels')
    check_counts(canonical.attack_status, {'benign': 19807, 'known': 249836, 'unseen': 109372}, 'Status')
    check_counts(canonical.dataset, {'CIRA': 269643, 'Tunnel-HKD': 105160, 'DGA-HKD': 4212}, 'Dataset')
    missing = check_missing(canonical)
    rate_checks = flow_rate_diagnostics(canonical)
    report = {
        'rows': len(canonical), 'columns': len(columns), 'ml_features': FEATURES,
        'metadata_columns': METADATA, 'binary_label_mapping': {'benign': 0, 'malicious': 1},
        'family_counts': FAMILY_COUNTS,
        'group_summary': canonical.groupby(['dataset', 'attack_status', 'family'], sort=True).size()
            .reset_index(name='flows').to_dict(orient='records'),
        'missing_values': missing,
        'flow_rate_checks': rate_checks,
        'normal_handling': {'selected_source': f'{TUNNEL_ZIP}/l2-total-add.csv: Label=Benign',
            'excluded_dga_normal_rows': len(other_normal), 'metadata_match_including_order': True,
            'within_source_duplicate_rows_preserved': duplicate_count,
            'comparison_rtol': 1e-7, 'comparison_atol': 1e-8,
            'feature_cells_differing_beyond_tolerance': int((~normal_close).sum()),
            'feature_rows_differing_beyond_tolerance': int((~normal_close).any(axis=1).sum()),
            'max_absolute_feature_difference': float(np.nanmax(np.abs(
                normal[FEATURES].to_numpy() - other_normal[FEATURES].to_numpy()))),
            'note': 'Archives are not numerically identical; Tunnel normal is authoritative. '
                    'Preserve original 19807 rows, including the one internal duplicate.'},
        'source_sha256': {p.name: sha256(p) for p in [tunnel_path, dga_path]},
        'duplicates_all_columns': int(canonical.duplicated().sum()),
        'dependencies': {'numpy': np.__version__, 'pandas': pd.__version__, 'pyarrow': pa.__version__},
    }
    table = pa.Table.from_pandas(canonical, preserve_index=False)
    metadata = dict(table.schema.metadata or {})
    metadata[b'ml_feature_columns'] = json.dumps(FEATURES).encode()
    metadata[b'canonical_build_summary'] = json.dumps(report).encode()
    table = table.replace_schema_metadata(metadata)
    from doh_detection.research_io import checked_output
    checked_output(output)
    if output.exists() or output.with_suffix('.summary.json').exists() or output.with_suffix(output.suffix + '.tmp').exists():
        raise FileExistsError('Refusing to overwrite canonical outputs; use --output with a new path')
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(output.suffix + '.tmp')
    try:
        pq.write_table(table, temp, compression='zstd')
        restored = pq.read_table(temp).to_pandas()
        pd.testing.assert_frame_equal(canonical, restored, check_exact=True)
        require(pq.read_schema(temp).metadata[b'ml_feature_columns'] == metadata[b'ml_feature_columns'],
                'Parquet feature metadata mismatch')
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    report['output_sha256'] = sha256(output)
    report['parquet_round_trip_verified'] = True
    report_path = output.with_suffix('.summary.json')
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(canonical.groupby(['dataset', 'attack_status', 'family']).size().to_string())
    print(f'\nTOTAL: {len(canonical):,} flows; {len(FEATURES)} ML features; {len(columns)} columns')
    print(f'NaN preserved: {missing["cells"]} cells in {missing["rows"]} rows; Inf: 0')
    print('Flow-rate arithmetic: PASS; '
          f'sent >1e6: {rate_checks["directions"]["sent"]["above_high_rate_threshold"]:,}; '
          f'received >1e6: {rate_checks["directions"]["received"]["above_high_rate_threshold"]:,}; '
          f'zero-duration sentinel rows: {rate_checks["zero_duration_sentinel_rows"]:,}')
    print(f'Normal copies excluded: {len(other_normal)}; internal duplicate preserved: {duplicate_count}')
    print(f'Normal feature rows differing between archives: {report["normal_handling"]["feature_rows_differing_beyond_tolerance"]}')
    print(f'Parquet round-trip: PASS\nSaved: {output.resolve()}\nReport: {report_path.resolve()}')
    return report


def main() -> None:
    root = PROJECT_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', type=Path, default=root / 'sources')
    parser.add_argument('--output', type=Path,
                        default=root / 'data' / 'processed' / 'canonical_flows.parquet')
    args = parser.parse_args()
    build(args.sources, args.output)


if __name__ == '__main__':
    main()
