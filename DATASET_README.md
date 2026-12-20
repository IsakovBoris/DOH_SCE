# Canonical DoH flows

Build with Python 3.12 or later and the dependencies in `requirements.txt`:

```sh
python -m pip install -r requirements.txt
python scripts/01_build_dataset.py
```

The script reads CSVs directly from the two combined archives in `sources/`.
By default, it writes `data/processed/canonical_flows.parquet` and
`data/processed/canonical_flows.summary.json`. Optional arguments:
`--sources PATH --output PATH`.

Expected total: **379,015 rows and 38 columns**:

| Group | Rows |
|---|---:|
| CIRA normal, from Tunnel L2 only | 19,807 |
| Known CIRA attacks: dns2tcp, dnscat2, iodine | 249,836 |
| Unseen Tunnel-HKD: dnstt, tcp-over-dns, tuns | 105,160 |
| Unseen DGA-HKD: PadCrypt, Sisron, Tinba, Zloader | 4,212 |

`binary_label`: 0 = benign, 1 = malicious.
`dataset`: CIRA, Tunnel-HKD, DGA-HKD.
`attack_status`: benign, known, unseen.
The original `Label` is replaced by `family` and the above annotations.
The 29 flow features are float64. SourceIP, DestinationIP and TimeStamp are
preserved as strings; SourcePort and DestinationPort as uint16. They are metadata,
not model inputs. Timestamp text is preserved without guessing a timezone.

Use the explicit feature list, never all numeric columns:

```python
import json
import pandas as pd
from pathlib import Path

processed = Path('data/processed')
df = pd.read_parquet(processed / 'canonical_flows.parquet')
summary = json.loads((processed / 'canonical_flows.summary.json').read_text())
X = df[summary['ml_features']]
y = df['binary_label']
```

The feature list and build summary are also embedded in Parquet metadata under
`ml_feature_columns` and `canonical_build_summary`.

## Missing values and normal duplication

As requested, retain **690 NaN cells in 345 rows**: 345 each in
ResponseTimeTimeMedian and ResponseTimeTimeSkewFromMedian. The two missing-value
masks must match, and exact expected counts are checked per family. Inf and
unexpected missing values fail the build. No rows are removed or values imputed.
Fit an imputer using only the training partition during model training.

Both combined archives contain the same 19,807 normal metadata rows in the same
order, including multiplicity. Their numerical values differ: 73 feature cells
in 49 rows differ beyond rtol=1e-7/atol=1e-8, with a maximum absolute difference
of 5,000. The script keeps Tunnel L2 values and excludes the entire DGA normal
copy; it does not claim bytewise or numerical equality between the copies.

The normal source itself contains one exact duplicate row. Both occurrences
are retained to preserve the published 19,807-flow count. When partitioning for
training/evaluation, keep identical flows in the same partition to avoid leakage.
The split builder also keeps equal 29-feature vectors together, even if their
metadata differ, and reports the resulting repeated-vector count.

## Session-aware experiments

Create the split files with:

```sh
python scripts/02_make_splits.py
```

The script adds a bidirectional `session_id` using dataset, endpoint pair and
timestamp. It starts a new session when the next flow begins more than 300
seconds after the latest flow end. Session and equal-feature groups are kept in
one partition. The anomaly split has benign-only train/validation and all
malicious flows in test. The supervised split includes benign and known CIRA
families in grouped train/validation/test; unseen tunnel and DGA families are
test-only. Sessionization is configurable in `configs/experiment.yaml`.

## Validation

The build checks exact CSV column names/order, numerical conversion, port
ranges, metadata/label completeness, source label counts, canonical family,
dataset, status and binary counts, normal-copy metadata and NaN alignment,
within-source normal duplication, expected missing-value patterns, and Inf.
A Parquet read-back must match the in-memory DataFrame exactly before the output
is published. The JSON report contains summaries, dependency versions and local
SHA-256 hashes for provenance; these hashes are not official repository checksums.


## Temporal and generalization limitations discovered in preparation

The combined L2/L3 timestamp strings have minute precision. They must not be used
as precise connection start times for sub-minute interval/periodicity experiments.
The standalone Tunnel-HKD archive contains original PCAP and more precise per-capture
CSV candidates, but provenance, overlap, capture point, client mapping and independent
benign counterparts must be reviewed before temporal modeling. Published Tunnel-HKD
flow counts include augmentation assuming 20 clients: copied profiles are not independent
capture runs. No canonical rows were deleted or rewritten by the preparation.

The DGA-HKD families in the current schema do not encode the SC/SC-RW/MC connection
modes from the Salinas Monroy study. Do not infer MC from a short duration or a family
name. Resolver IPs need a verified historical provider/client/proxy mapping before a
cross-provider claim. The target HKD tables do not supply independent benign traffic;
CIRA-to-HKD attack recall is not a complete cross-dataset FPR evaluation.

Run `scripts/06_audit_data.py` for machine-readable evidence and explicit readiness blockers.
