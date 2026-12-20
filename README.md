# DoH anomaly detection

Research pipeline for detecting malicious DNS-over-HTTPS flow records and
measuring generalization to attack families held out from training.

## Current data pipeline

The source ZIP archives remain in the project-level `sources/` directory and
are read-only. `data/processed/canonical_flows.parquet` is the canonical table:
29 model features, five metadata columns, and family/binary/dataset/status
annotations. IPs, ports, and timestamps are metadata and must not be model
inputs. See [DATASET_README.md](DATASET_README.md) for counts and missing-value
details.

Install dependencies and rebuild the canonical data if needed:

```sh
python -m pip install -r requirements.txt
python scripts/01_build_dataset.py
```

## Make experiment splits

```sh
python scripts/02_make_splits.py
```

The seed and split ratios live in `configs/experiment.yaml`. The script creates
two full annotated Parquet files and JSON summaries under `data/splits/`:

- `anomaly_detection_splits.parquet`: benign flows are divided across train,
  validation, and test; every malicious flow is in test. This supports
  one-class Autoencoder and Isolation Forest experiments.
- `supervised_baseline_splits.parquet`: benign and known CIRA attack families
  are divided across the three splits; all seven unseen families are test-only.
  This supports the Random Forest baseline and the held-out-family evaluation.

Rows with identical values across all 29 model features stay in the same split,
even when their metadata or labels differ. Rows within the same bidirectional
endpoint stream also stay together; a new session begins when the next flow
starts more than 300 seconds after the latest flow end. Therefore the requested
ratios are approximate: session and feature-vector leakage prevention and
test-only placement of unseen groups take priority. Each summary reports the
resulting counts and grouping policy.

Grouping by model features finds 100,702 repeated rows in this dataset. This is
slightly higher than the count of exact duplicate full rows because metadata is
excluded from the grouping key.

The split builder adds a bidirectional `session_id` to each split dataset. It
preserves all flow rows and uses `Duration` when calculating the end of a flow.
The idle timeout is recorded in the split summaries and can be adjusted in the
experiment configuration.

## Train and evaluate

```sh
python scripts/03_train.py --model all
python scripts/04_evaluate.py --model autoencoder
python scripts/04_evaluate.py --model isolation_forest
python scripts/04_evaluate.py --model random_forest
```

Autoencoder and Isolation Forest train on benign flows only. The Autoencoder
uses the validation reconstruction loss to select embedding size and early
stopping; Isolation Forest fits on the same benign training rows. Random Forest
uses a balanced training sample of benign and known CIRA attacks, with the three
known families sampled evenly. Preprocessing is fitted on train only. Each
model's primary threshold is calibrated from benign validation scores to target
at most 1% validation false positives; the test set is used only for final
evaluation. Results are written to `results/models/`, `results/metrics/`,
`results/predictions/`, and `results/plots/`.

## Project layout

```text
configs/                 Experiment configuration
data/processed/          Canonical Parquet and build summary
data/splits/             Experiment split Parquets and summaries
results/                  Reserved for models, metrics, predictions, plots
scripts/                  Dataset and split entry points
src/doh_detection/        Reusable schema, data and modeling code
tests/                    Reserved for pipeline tests
sources/                  Read-only project source material
```


## Research preparation (2026-10-17)

The current preparation preserves all historical source/data/result files.
Use [the detailed Russian runbook](docs/RESEARCH_RUNBOOK_RU.md) for reproducible commands,
inputs, outputs, resource estimates, and interpretation. New research commands:

```sh
bash scripts/python_research.sh scripts/00_check_environment.py
bash scripts/python_research.sh -m unittest discover -s tests -v
bash scripts/python_research.sh scripts/06_audit_data.py --output-dir reports/new_audit
bash scripts/python_research.sh scripts/07_flow_research.py lock-baseline --output-dir reports/new_locked_baseline
bash scripts/python_research.sh scripts/07_flow_research.py flow --output-dir results/research/new_shared_flow
bash scripts/python_research.sh scripts/08_autoencoder_diagnostics.py --output-dir results/research/new_ae_diagnostics
bash scripts/python_research.sh scripts/07_flow_research.py loto --output-dir results/research/new_loto
```

Every output run directory must be new. Legacy scripts keep their arguments but now
refuse to overwrite existing outputs; choose new `--output-dir` / `--output` paths.
New models use artifact format 2 with an explicit train-fitted feature representation,
configuration, runtime versions, code and input hashes. Format-1 evaluation remains
supported, subject to the original scikit-learn environment's pickle compatibility.
Historical baseline locking reads saved predictions without loading old pickle models.

The shared flow protocol evaluates all three models on identical test rows and uses
disjoint session/profile groups for checkpoint selection versus threshold calibration.
Research reports include family counts and cluster-bootstrap uncertainty. Those intervals
condition on observed profiles/sessions; they do not establish independent capture or
provider generalization. CIRA benign is explicitly a reference, not target-HKD benign.
The historical test and rate challenge have been inspected and are development data.

The temporal preparation contract is in [TEMPORAL_CONTRACT.md](docs/TEMPORAL_CONTRACT.md).
Main multi-flow evaluation is gated on reviewed capture/client/time/augmentation
provenance and comparable benign/malicious sequences. It has not been run.
