"""Score frozen diagnostic models on designated known CIRA validation attacks.

This is a development check, not an independent/blind final evaluation. Some of
these rows belonged to the already inspected historical anomaly test by design.
No external unseen family is scored, and no model or threshold is changed.
"""
from __future__ import annotations
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from .schema import KNOWN_FAMILIES, FEATURE_COLUMNS, METADATA_COLUMNS, ANNOTATION_COLUMNS
from .split_data import leakage_group_ids
from .preprocess import transform_bundle
from .research_io import checked_output,write_json,sha256,environment,code_manifest
from .research_metrics import research_metrics


def select_known_validation_attacks(source):
    selected=source.loc[source["split"].eq("validation") & source["dataset"].eq("CIRA") & source["family"].isin(KNOWN_FAMILIES) & source["binary_label"].eq(1)].copy()
    if selected.empty or set(selected.family)!=set(KNOWN_FAMILIES):
        raise ValueError("Need all three known CIRA tools in supervised validation")
    return selected


def assert_no_development_overlap(development,attack_rows,preprocessor=None):
    left=development.copy();right=attack_rows.copy()
    left["_phase"]=left["split"].astype(str)
    if "validation_role" in left:
        left.loc[left["split"].eq("validation"),"_phase"]="validation_"+left.loc[left["split"].eq("validation"),"validation_role"].astype(str)
    right["_phase"]="known_attack_development"
    combined=pd.concat([left,right],ignore_index=True)
    if preprocessor is None:
        groups=leakage_group_ids(combined)
    else:
        values=pd.DataFrame(preprocessor.transform(combined).to_numpy(dtype=np.float32))
        groups=values.groupby(list(values),sort=False,dropna=False).ngroup()
    cross=pd.DataFrame({"group":groups.to_numpy(),"phase":combined["_phase"]}).groupby("group").phase.nunique().gt(1)
    if cross.any():
        raise ValueError(f"Known attack development overlaps an existing development partition in {int(cross.sum())} groups")
    return {"crossing_groups":0,"criterion":"float32 model inputs" if preprocessor is not None else "connected original features and sessions"}


def score_known_attack_development(diagnostic_dir,source_split,output,*,bootstrap_repetitions=500):
    diagnostic_dir=Path(diagnostic_dir).resolve();source_split=Path(source_split).resolve()
    from .research_io import PROJECT_ROOT
    if not diagnostic_dir.is_relative_to(PROJECT_ROOT) or not source_split.is_relative_to(PROJECT_ROOT):
        raise ValueError("Inputs must remain inside selected project")
    split=diagnostic_dir/"splits/anomaly_detection_splits.parquet"
    development=pd.read_parquet(split)
    if development["split"].eq("test").any():raise ValueError("Diagnostic input must omit test rows")
    source=pd.read_parquet(source_split)
    attacks=select_known_validation_attacks(source)
    group_audit=assert_no_development_overlap(development,attacks)
    challenge=development.loc[development["split"].eq("rate_validation")].reset_index(drop=True)
    if challenge.empty or not challenge.binary_label.eq(0).all():raise ValueError("Benign rate challenge required")
    models=sorted(diagnostic_dir.glob("*/models/autoencoder.joblib"))
    if not models:raise ValueError("No saved diagnostic models found")
    out=checked_output(output,create=True)
    write_json(out/"provenance.json",{
        "data_role":"known_attack_development; no unknown external family scored",
        "source_supervised_split_sha256":sha256(source_split),"diagnostic_split_sha256":sha256(split),
        "attack_counts":attacks.family.value_counts().astype(int).to_dict(),"benign_reference":"856-row rare-rate challenge, not representative population benign",
        "raw_group_audit":group_audit,"environment":environment(),"code_sha256":code_manifest(),
        "caveats":["No model, threshold, hyperparameter, or final-test result is changed.",
                   "Some known-validation rows were historical anomaly-test rows; all are development evidence.",
                   "This analysis cannot demonstrate unseen-family recall or a blind final result.",
                   "Benign-reference FPR uses the rate challenge; its single connected group cannot support a population CI."]})
    rows=[];checked_variants=set()
    for artifact in models:
        started=time.perf_counter();bundle=joblib.load(artifact)
        if bundle.get("format_version")!=2 or bundle.get("model_name")!="autoencoder":raise ValueError("Need format-2 autoencoder artifacts")
        if bundle["split_sha256"]!=sha256(split):raise ValueError("Diagnostic split provenance mismatch")
        variant=bundle["preprocessing_variant"]
        if variant not in checked_variants:
            assert_no_development_overlap(development,attacks,bundle["preprocessor"])
            checked_variants.add(variant)
        folder=out/artifact.parents[1].name;folder.mkdir()
        predictions_path=artifact.parents[1]/"predictions/autoencoder_rate_validation_predictions.parquet"
        saved=pd.read_parquet(predictions_path)
        check_cols=[c for c in METADATA_COLUMNS+ANNOTATION_COLUMNS if c in saved]
        if len(saved)!=len(challenge) or not saved[check_cols].reset_index(drop=True).equals(challenge[check_cols]):raise ValueError("Diagnostic challenge predictions misaligned")
        attack_values=transform_bundle(attacks,bundle).to_numpy(dtype=np.float32)
        scores=bundle["model"].score_samples(attack_values)
        threshold=float(bundle["thresholds"][bundle["primary_threshold"]])
        combined=pd.concat([challenge,attacks],ignore_index=True)
        all_scores=np.r_[saved["anomaly_score"].to_numpy(),scores]
        report=research_metrics(combined,all_scores,threshold,bootstrap_repetitions=bootstrap_repetitions,seed=20261017)
        report.update(model_sha256=sha256(artifact),data_role="known_attack_development",benign_reference_scope="rare-rate challenge only")
        write_json(folder/"known_attack_development_metrics.json",report)
        prediction=attacks[[c for c in ANNOTATION_COLUMNS+["session_id"] if c in attacks]].copy()
        prediction["source_supervised_row_index"]=attacks.index.to_numpy()
        prediction["anomaly_score"]=scores;prediction["predicted_binary_label"]=(scores>threshold).astype("uint8")
        prediction.to_parquet(folder/"known_attack_development_predictions.parquet",index=False,compression="zstd")
        rows.append({"candidate_run":artifact.parents[1].name,"variant":variant,"seed":bundle["seed"],
                     "challenge_fpr":report["overall"]["benign_fpr"],"known_attack_recall":report["overall"]["recall"],
                     **{f"recall_{f}":report["by_family"][f]["recall"] for f in KNOWN_FAMILIES},
                     "seconds":time.perf_counter()-started})
    pd.DataFrame(rows).to_csv(out/"known_attack_development_summary.csv",index=False)
    write_json(out/"known_attack_development_summary.json",{"rows":rows,"model_or_threshold_changed":False,"external_unseen_scored":False})
    return out
