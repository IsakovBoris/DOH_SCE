"""Independent CSV-to-canonical verification; inputs are never rewritten.
Passing establishes supplied-CSV fidelity, not external label/capture truth.
"""
from __future__ import annotations
from collections import defaultdict,deque
from datetime import datetime,timezone
import json,zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from .clean_data import validate_canonical,flow_rate_diagnostics
from .research_io import sha256,environment
from .schema import CANONICAL_COLUMNS,FEATURE_COLUMNS,METADATA_COLUMNS
TUNNEL_ARCHIVE='CIRA-CIC-DoHBrw-2020-and-DoH-Tunnel-Traffic-HKD.zip'
DGA_ARCHIVE='CIRA-CIC-DoHBrw-2020-and-DoH-DGA-Malware-Traffic-HKD.zip'
KNOWN={'dns2tcp','dnscat2','iodine'}
DGA_NAMES={'padcrypt':'PadCrypt','sisron':'Sisron','tinba':'Tinba','zloader':'Zloader'}
def _counts(series):return {str(k):int(v) for k,v in series.value_counts(dropna=False).items()}
def _json_scalar(value):
    if pd.isna(value):return None
    return value.item() if hasattr(value,'item') else value

def read_source(archive,basename):
    with zipfile.ZipFile(archive) as zipped:
        matches=[n for n in zipped.namelist() if Path(n).name==basename]
        if len(matches)!=1:raise ValueError(f'Expected one {basename} in {archive}')
        with zipped.open(matches[0]) as stream:
            frame=pd.read_csv(stream,encoding='utf-8-sig',dtype={c:'string' for c in ('SourceIP','DestinationIP','TimeStamp','Label')})
    if list(frame)!=METADATA_COLUMNS+FEATURE_COLUMNS+['Label']:raise ValueError('Unexpected source schema')
    if frame[METADATA_COLUMNS+['Label']].isna().any().any():raise ValueError('Missing source metadata/label')
    for c in FEATURE_COLUMNS:frame[c]=pd.to_numeric(frame[c],errors='raise').astype('float64')
    for c in ('SourcePort','DestinationPort'):
        value=pd.to_numeric(frame[c],errors='raise')
        if not ((value>=0)&(value<=65535)&(value%1==0)).all():raise ValueError('Invalid source port')
        frame[c]=value.astype('uint16')
    return frame

def expected_from_sources(tunnel_l2,tunnel_l3,dga_l3):
    normal=tunnel_l2.loc[tunnel_l2.Label.eq('Benign')].copy()
    normal['family'],normal['binary_label']='normal',0
    normal['dataset'],normal['attack_status']='CIRA','benign'
    tunnel=tunnel_l3.copy()
    if not tunnel.Label.isin(KNOWN|{'dnstt','tcp-over-dns','tuns'}).all():raise ValueError('Unexpected tunnel family label')
    tunnel['family'],tunnel['binary_label']=tunnel.Label,1
    tunnel['dataset']=np.where(tunnel.Label.isin(KNOWN),'CIRA','Tunnel-HKD')
    tunnel['attack_status']=np.where(tunnel.Label.isin(KNOWN),'known','unseen')
    dga=dga_l3.copy()
    if not dga.Label.isin(DGA_NAMES).all():raise ValueError('Unexpected DGA family label')
    dga['family'],dga['binary_label']=dga.Label.map(DGA_NAMES),1
    dga['dataset'],dga['attack_status']='DGA-HKD','unseen'
    return pd.concat([normal[CANONICAL_COLUMNS],tunnel[CANONICAL_COLUMNS],dga[CANONICAL_COLUMNS]],ignore_index=True)

def compare_canonical(canonical,expected):
    result={'rows':len(canonical),'expected_rows':len(expected),'schema_matches':list(canonical)==CANONICAL_COLUMNS,
            'row_count_matches':len(canonical)==len(expected),'different_cells_by_column':{},'examples':[]}
    if not result['schema_matches'] or not result['row_count_matches']:result['passed']=False;return result
    for c in CANONICAL_COLUMNS:
        a=canonical[c].reset_index(drop=True);b=expected[c].reset_index(drop=True)
        if c in FEATURE_COLUMNS:
            x,y=a.to_numpy(float),b.to_numpy(float);equal=(x==y)|(np.isnan(x)&np.isnan(y))
        else:equal=a.eq(b).fillna(False).to_numpy(bool)
        if not equal.all():
            result['different_cells_by_column'][c]=int((~equal).sum())
            for row in np.flatnonzero(~equal)[:2]:result['examples'].append({'row':int(row),'column':c,'canonical':_json_scalar(a.iloc[row]),'expected':_json_scalar(b.iloc[row])})
    result['passed']=not result['different_cells_by_column'];return result

def match_numeric_rows(left,right):
    """One-to-one matching for repeated metadata: exact first, optimal residuals."""
    left,right=np.asarray(left,dtype=float),np.asarray(right,dtype=float)
    if left.shape!=right.shape or left.ndim!=2:raise ValueError('Equal numeric group shapes required')
    def token(row):return tuple(None if np.isnan(x) else float(x) for x in row)
    available=defaultdict(deque)
    for index,row in enumerate(right):available[token(row)].append(index)
    pairs=[];remaining_left=[]
    for index,row in enumerate(left):
        candidates=available[token(row)]
        if candidates:pairs.append((index,candidates.popleft()))
        else:remaining_left.append(index)
    remaining_right=[index for queue in available.values() for index in queue]
    if remaining_left:
        if len(remaining_left)>1024:raise ValueError('More than 1024 ambiguous residuals in one metadata group')
        from scipy.optimize import linear_sum_assignment
        a,b=left[remaining_left],right[remaining_right];cost=np.zeros((len(a),len(b)))
        for feature in range(left.shape[1]):
            x,y=a[:,feature,None],b[None,:,feature];nx,ny=np.isnan(x),np.isnan(y)
            delta=np.abs(np.nan_to_num(x)-np.nan_to_num(y));denominator=1+np.abs(np.nan_to_num(x))+np.abs(np.nan_to_num(y))
            cost+=np.where(nx!=ny,1e6,np.where(nx&ny,0.,delta/denominator))
        li,ri=linear_sum_assignment(cost)
        pairs.extend((remaining_left[i],remaining_right[j]) for i,j in zip(li,ri))
    return sorted(pairs)

def source_consistency(left,right,*,left_name,right_name,relative_tolerance=1e-7,absolute_tolerance=1e-8):
    a=left.sort_values(METADATA_COLUMNS,kind='stable').reset_index(drop=True)
    b=right.sort_values(METADATA_COLUMNS,kind='stable').reset_index(drop=True)
    ca,cb=a.value_counts(METADATA_COLUMNS,dropna=False),b.value_counts(METADATA_COLUMNS,dropna=False)
    counts=pd.concat([ca.rename('left'),cb.rename('right')],axis=1).fillna(0);mismatch=counts.left.ne(counts.right)
    result={'left':left_name,'right':right_name,'left_rows':len(a),'right_rows':len(b),
        'metadata_multisets_equal':bool(not mismatch.any()),'metadata_keys_with_different_multiplicity':int(mismatch.sum()),
        'duplicate_metadata_rows_beyond_first_left':int(a.duplicated(METADATA_COLUMNS).sum()),
        'duplicate_metadata_rows_beyond_first_right':int(b.duplicated(METADATA_COLUMNS).sum()),
        'comparison_tolerance':{'rtol':relative_tolerance,'atol':absolute_tolerance},
        'matching':'metadata; exact vectors then minimum-cost residual pairing','field_differences':{}}
    if mismatch.any():
        result['metadata_mismatch_examples']=[{'metadata':[_json_scalar(x) for x in key],'left_count':int(row.left),'right_count':int(row.right)} for key,row in counts.loc[mismatch].head(5).iterrows()]
        return result
    av,bv=a[FEATURE_COLUMNS].to_numpy(float),b[FEATURE_COLUMNS].to_numpy(float);mapping=np.arange(len(b))
    duplicate=a.duplicated(METADATA_COLUMNS,keep=False)
    for positions in a.loc[duplicate].groupby(METADATA_COLUMNS,sort=False,dropna=False).groups.values():
        positions=np.asarray(positions,dtype=np.int64)
        for ai,bi in match_numeric_rows(av[positions],bv[positions]):mapping[positions[ai]]=positions[bi]
    bv,b=bv[mapping],b.iloc[mapping].reset_index(drop=True)
    strict=np.isclose(av,bv,rtol=relative_tolerance,atol=absolute_tolerance,equal_nan=True)
    exact=(av==bv)|(np.isnan(av)&np.isnan(bv))
    result['rows_with_any_exact_numeric_difference']=int((~exact).any(axis=1).sum())
    result['rows_outside_comparison_tolerance']=int((~strict).any(axis=1).sum());result['cells_outside_comparison_tolerance']=int((~strict).sum())
    for i,c in enumerate(FEATURE_COLUMNS):
        different=~exact[:,i]
        if not different.any():continue
        x,y=av[:,i],bv[:,i];finite=np.isfinite(x)&np.isfinite(y)
        delta=np.abs(x[finite]-y[finite]);relative=delta/np.maximum(np.abs(y[finite]),1e-12);outside=~strict[:,i]
        screening=np.isclose(x,y,rtol=1e-3,atol=5.1e-8,equal_nan=True)
        examples=[{'metadata':[_json_scalar(v) for v in a.loc[int(row),METADATA_COLUMNS]],'left_value':_json_scalar(x[row]),'right_value':_json_scalar(y[row]),'right_label':str(b.iloc[row]['Label'])} for row in np.flatnonzero(outside if outside.any() else different)[:3]]
        result['field_differences'][c]={'exact_different_cells':int(different.sum()),'cells_outside_comparison_tolerance':int(outside.sum()),
            'missing_value_pattern_mismatches':int((np.isnan(x)!=np.isnan(y)).sum()),'max_absolute_difference':float(delta.max(initial=0)),
            'relative_error_denominator':'max(abs(right),1e-12)','max_relative_difference':float(relative.max(initial=0)),
            'relative_difference_quantiles':{str(q):float(np.quantile(relative,q)) for q in (.5,.95,.99,1)} if len(relative) else {},
            'cells_outside_diagnostic_screen_rtol_0.001_atol_5.1e-8':int((~screening).sum()),'examples':examples}
    result['interpretation']='Differences originate in source CSVs. Small absolute differences can reflect export rounding; original PCAP precision is not inferred.'
    return result

def sentinel_inventory(frame):
    columns={}
    for c in FEATURE_COLUMNS:
        values=frame[c];negative=values.lt(0)
        if not negative.any():continue
        skew='Skew' in c
        columns[c]={'negative_cells':int(negative.sum()),'minus_one_cells':int(values.eq(-1).sum()),'other_negative_cells':int((negative&values.ne(-1)).sum()),
            'negative_by_family':_counts(frame.loc[negative,'family']),
            'interpretation':'Negative skew values are mathematically legitimate; -1 alone is not evidence of missingness.' if skew else 'Candidate undefined sentinels or extractor artifacts; confirm semantics.'}
        if not skew:columns[c]['negative_value_counts']=_counts(values[negative])
    response=frame[['ResponseTimeTimeVariance','ResponseTimeTimeStandardDeviation','ResponseTimeTimeMean']].eq(-1).all(axis=1)
    paired_nan=frame[['ResponseTimeTimeMedian','ResponseTimeTimeSkewFromMedian']].isna().all(axis=1)
    return {'negative_feature_inventory':columns,'response_variance_std_mean_all_minus_one_rows':int(response.sum()),
        'response_block_and_paired_median_nan_masks_equal':bool(response.equals(paired_nan)),
        'packet_time_cv_minus_one_rows':int(frame.PacketTimeCoefficientofVariation.eq(-1).sum()),
        'packet_time_cv_minus_one_and_zero_duration_masks_equal':bool(frame.PacketTimeCoefficientofVariation.eq(-1).equals(frame.Duration.eq(0))),
        'policy':'Source values preserved. Mode=-1e-6 is not automatically equivalent to the -1 sentinel.'}

def repeated_profiles(frame):
    grouped=frame.groupby(FEATURE_COLUMNS,dropna=False,sort=False).agg(rows=('binary_label','size'),binary_classes=('binary_label','nunique'),families=('family','nunique'),datasets=('dataset','nunique'))
    result={'exact_feature_vectors':len(grouped),'repeated_vector_groups':int(grouped.rows.gt(1).sum()),'rows_beyond_first_per_vector':int((grouped.rows-1).sum()),'exact_complete_row_duplicates':int(frame.duplicated().sum()),'family_profiles':[]}
    for c in ('binary_classes','families','datasets'):
        mask=grouped[c].gt(1);result[f'groups_crossing_{c}']=int(mask.sum());result[f'rows_in_groups_crossing_{c}']=int(grouped.loc[mask,'rows'].sum())
    for (dataset,family),subset in frame.groupby(['dataset','family'],sort=True):
        sizes=subset.groupby(FEATURE_COLUMNS,dropna=False,sort=False).size()
        result['family_profiles'].append({'dataset':str(dataset),'family':str(family),'rows':len(subset),'unique_feature_vectors':len(sizes),'multiplicity_histogram':{str(k):int(v) for k,v in sizes.value_counts().sort_index().items()}})
    result['interpretation']='Equality detects repeated measurements, not original capture identity or modified augmentation.'
    return result

def verify_project(canonical_path,sources,summary_path):
    paths=[canonical_path,summary_path,sources/TUNNEL_ARCHIVE,sources/DGA_ARCHIVE]
    before={str(p.resolve()):sha256(p) for p in paths};summary=json.loads(summary_path.read_text());canonical=pd.read_parquet(canonical_path);errors=[]
    try:validate_canonical(canonical);validation={'passed':True}
    except ValueError as exc:validation={'passed':False,'error':str(exc)};errors.append('Canonical validation failed')
    t2=read_source(sources/TUNNEL_ARCHIVE,'l2-total-add.csv');t3=read_source(sources/TUNNEL_ARCHIVE,'l3-total-add.csv')
    d2=read_source(sources/DGA_ARCHIVE,'l2-total-malware.csv');d3=read_source(sources/DGA_ARCHIVE,'l3-malware.csv')
    expected=expected_from_sources(t2,t3,d3);exact=compare_canonical(canonical,expected);del expected
    if not exact['passed']:errors.append('Canonical differs from declared source rows/annotations')
    source_hashes={name:{'recorded':summary.get('source_sha256',{}).get(name),'current':before[str((sources/name).resolve())]} for name in (TUNNEL_ARCHIVE,DGA_ARCHIVE)}
    for value in source_hashes.values():value['matches_build_summary']=value['recorded']==value['current']
    output_matches=before[str(canonical_path.resolve())]==summary.get('output_sha256')
    if not output_matches or not all(v['matches_build_summary'] for v in source_hashes.values()):errors.append('SHA256 differs from build summary')
    consistency=[source_consistency(t2[t2.Label.eq('Malicious')],t3,left_name='Tunnel L2 malicious',right_name='Tunnel L3'),source_consistency(d2[d2.Label.eq('Malicious')],d3,left_name='DGA L2 malicious',right_name='DGA L3'),source_consistency(t2[t2.Label.eq('Benign')],d2[d2.Label.eq('Benign')],left_name='Tunnel L2 benign selected',right_name='DGA L2 benign excluded')]
    if not all(x['metadata_multisets_equal'] for x in consistency):errors.append('Related metadata multiplicities differ')
    after={str(p.resolve()):sha256(p) for p in paths}
    if before!=after:errors.append('Input changed during audit')
    return {'created_at_utc':datetime.now(timezone.utc).isoformat(),'errors':errors,'verified_against_supplied_sources':not errors,
        'canonical_validation':validation,'source_to_canonical_exact':exact,'source_archive_sha256':source_hashes,
        'canonical_sha256_matches_build_summary':output_matches,'inputs_unchanged_during_audit':before==after,'input_sha256':before,
        'source_consistency':consistency,'flow_rate_arithmetic':flow_rate_diagnostics(canonical),'sentinels':sentinel_inventory(canonical),
        'repeated_profiles':repeated_profiles(canonical),'environment':environment(),
        'limitations':['Local hashes establish continuity, not upstream authenticity.','Labels preserved; independent capture/generation truth not reconstructed.',
            'Minute timestamps; no verified capture/client IDs.','HKD20-fold exact profiles are repeated observations, not20 independent clients.',
            'Independent HKD benign absent.','Canonical29 cannot reconstruct missing directional packet counts or all NFStream16 features.',
            'Similar names require extractor/timeout/packet-accounting equivalence.']}

def render_markdown(report):
    lines=['# Canonical source verification','',f"Fidelity to supplied sources: **{report['verified_against_supplied_sources']}**.",
        f"Exact source rows/metadata/features/annotations: **{report['source_to_canonical_exact']['passed']}**.",
        f"Inputs unchanged during audit: **{report['inputs_unchanged_during_audit']}**.",'',
        'Passing establishes CSV fidelity, not upstream ground truth or NFStream equivalence.','',
        '| Comparison | Metadata multisets equal | Rows outside rtol=1e-7, atol=1e-8 |','|---|---:|---:|']
    for item in report['source_consistency']:lines.append(f"| {item['left']} / {item['right']} | {item['metadata_multisets_equal']} | {item.get('rows_outside_comparison_tolerance','unmatched')} |")
    lines+=['','Source numerical differences and per-feature examples are in JSON.','',f"Response variance/std/mean=-1: {report['sentinels']['response_variance_std_mean_all_minus_one_rows']} rows.",
        'Negative skew is legitimate. Mode=-1e-6 requires extractor evidence.','']
    lines.extend('- '+x for x in report['limitations'])
    lines.extend('- ERROR: '+x for x in report['errors'])
    return '\n'.join(lines)+'\n'
