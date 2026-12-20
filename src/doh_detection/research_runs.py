"""Reproducible, non-destructive flow research runs. No temporal experiments."""
from __future__ import annotations
from copy import deepcopy
from pathlib import Path
import json
import time
import joblib
import numpy as np
import pandas as pd
from .research_io import checked_output, write_json, sha256, environment, code_manifest
from .schema import ANNOTATION_COLUMNS, METADATA_COLUMNS, KNOWN_FAMILIES
from .split_data import leakage_group_ids
from .research_metrics import research_metrics
from .protocols import audit_split_dataframe, make_cira_leave_one_tool_out
from .train import train_model
from .evaluate import evaluate_model


def new_run(path, config, inputs):
    from .research_io import PROJECT_ROOT
    for source in inputs:
        if not Path(source).resolve().is_relative_to(PROJECT_ROOT):
            raise ValueError("Research inputs must remain inside this project")
    path = checked_output(path, create=True)
    write_json(path / "provenance.json", {
        "environment": environment(), "config": config, "code_sha256": code_manifest(),
        "inputs": {str(Path(p).resolve()): sha256(p) for p in inputs},
        "evaluation_status": "development; historical test already inspected",
        "uncertainty_scope": "observed session/profile groups, not independent captures or production traffic",
    })
    return path


def add_validation_roles(frame, seed=42):
    """Disjoint session/profile groups for checkpoint selection and calibration."""
    result = frame.copy()
    result["validation_role"] = "not_validation"
    mask = result["split"].eq("validation")
    groups = leakage_group_ids(result.loc[mask])
    unique = groups.unique()
    if len(unique) < 2:
        raise ValueError("Need at least two validation leakage groups")
    selection = set(np.random.default_rng(seed).permutation(unique)[:max(1, len(unique)//2)])
    roles = np.where(groups.isin(selection), "selection", "calibration")
    result.loc[mask, "validation_role"] = roles
    for role in ("selection", "calibration"):
        part = result.loc[mask & result["validation_role"].eq(role)]
        if not part["binary_label"].eq(0).any():
            raise ValueError(f"No benign rows for validation role {role}; change grouped design")
    return result


def save_shared_splits(supervised, folder, seed):
    folder = checked_output(folder)
    folder.mkdir(parents=True, exist_ok=False)
    supervised = add_validation_roles(supervised, seed)
    if "canonical_row_id" not in supervised:
        supervised["canonical_row_id"] = np.arange(len(supervised))
    # Omit known malicious train/validation rows from the one-class experiment.
    # Both models are evaluated on exactly the same held-out rows.
    anomaly = supervised.loc[supervised["binary_label"].eq(0) | supervised["split"].eq("test")].copy()
    for name, data, mode in [("supervised_baseline",supervised,"supervised"),
                              ("anomaly_detection",anomaly,"anomaly")]:
        report = audit_split_dataframe(data, mode=mode)
        data.to_parquet(folder / f"{name}_splits.parquet", index=False, compression="zstd")
        write_json(folder / f"{name}_audit.json", report)
    left = supervised.loc[supervised["split"].eq("test"), "canonical_row_id"].tolist()
    right = anomaly.loc[anomaly["split"].eq("test"), "canonical_row_id"].tolist()
    if left != right:
        raise AssertionError("Shared test identity mismatch")
    write_json(folder / "protocol.json", {
        "name": "shared_flow_holdout", "shared_test_rows": len(left),
        "anomaly_training": "benign only; known malicious non-test rows omitted, never promoted to test",
        "validation_roles": "disjoint profile/session groups for selection versus threshold calibration",
        "known_unseen_scope": "Global family roles; in LOTO use held_out_family and fold_seen_tools/fold_held_out_tool. AE sees no malicious training rows",
        "independent_capture_guarantee": False,
    })
    return supervised, anomaly


def enriched_report(frame, scores, threshold, config):
    settings = config.get("uncertainty", {})
    return research_metrics(frame, scores, threshold,
        bootstrap_repetitions=int(settings.get("bootstrap_repetitions", 500)),
        confidence_level=float(settings.get("confidence_level", .95)),
        seed=int(settings.get("seed",42)))


def lock_historical(root, output, config):
    root = Path(root)
    paths = [root / "data/splits" / f"{name}_splits.parquet"
             for name in ("anomaly_detection", "supervised_baseline")]
    out = new_run(output, config, paths)
    summary = {}
    for model in ("autoencoder", "isolation_forest", "random_forest"):
        path = paths[1 if model == "random_forest" else 0]
        full = pd.read_parquet(path)
        audit = audit_split_dataframe(full, mode="supervised" if model == "random_forest" else "anomaly")
        data = full.loc[full["split"].eq("test")].reset_index(drop=True)
        predictions_path = root / f"results/predictions/{model}_test_predictions.parquet"
        metrics_path = root / f"results/metrics/{model}_test_metrics.json"
        prediction = pd.read_parquet(predictions_path)
        original = json.loads(metrics_path.read_text())
        cols = [c for c in METADATA_COLUMNS + ANNOTATION_COLUMNS if c in prediction]
        if len(prediction) != len(data) or not prediction[cols].reset_index(drop=True).equals(data[cols]):
            raise ValueError(f"Historical predictions are not aligned: {model}")
        score = prediction["anomaly_score"].to_numpy(float)
        threshold = float(original["metrics"]["overall"]["threshold"])
        if not np.isfinite(score).all() or not np.allclose(prediction["threshold"], threshold):
            raise ValueError("Historical score/threshold is invalid")
        labels = (score > threshold).astype("uint8")
        if not np.array_equal(labels,prediction["predicted_binary_label"]):
            raise ValueError("Historical predictions disagree with strict threshold")
        report = enriched_report(data, score, threshold, config)
        frozen = {"status":"locked_historical_development_baseline", "model":model,
                  "prediction_sha256":sha256(predictions_path), "original_metrics_sha256":sha256(metrics_path),
                  "model_sha256":sha256(root / f"results/models/{model}.joblib"),
                  "split_sha256":sha256(path), "audit":audit, "metrics":report,
                  "caveat":"Different legacy model splits; compare within family, not pooled accuracy. No models refitted."}
        write_json(out / f"{model}_locked.json", frozen)
        summary[model] = {"legacy_overall":original["metrics"]["overall"],
                          "prediction_rows":len(data)}
    write_json(out / "summary.json", summary)
    return out


def _run_models(folder, config, models):
    reports = {}
    for model in models:
        split = folder / "splits" / ("supervised_baseline_splits.parquet" if model == "random_forest" else "anomaly_detection_splits.parquet")
        started = time.perf_counter()
        artifact = train_model(model, split_path=split, output_dir=folder/"models", config=config,
                               seed=int(config.get("seed",42)))
        report = evaluate_model(artifact, split_path=split, output_dir=folder, split_name="test")
        full = pd.read_parquet(split)
        evaluation = full.loc[full["split"].eq("test")].reset_index(drop=True)
        preds = pd.read_parquet(report["predictions_file"])
        extended = enriched_report(evaluation, preds["anomaly_score"].to_numpy(),
                                  report["metrics"]["overall"]["threshold"], config)
        write_json(folder/"metrics"/f"{model}_research_metrics.json",extended)
        reports[model] = {"seconds":time.perf_counter()-started,"metrics":report["metrics"]["overall"]}
    write_json(folder/"summary.json",reports)
    return reports


def run_flow(input_path, output, config, models):
    out = new_run(output,config,[input_path])
    frame = pd.read_parquet(input_path)
    audit_split_dataframe(frame,mode="supervised")
    save_shared_splits(frame,out/"splits",int(config.get("seed",42)))
    _run_models(out,config,models)
    return out


def run_loto(input_path, output, config, models, families=KNOWN_FAMILIES):
    out = new_run(output,config,[input_path])
    frame = pd.read_parquet(input_path)
    if "canonical_row_id" not in frame:
        frame["canonical_row_id"] = np.arange(len(frame))
    cira = frame.loc[frame["dataset"].eq("CIRA")].copy()
    summary = {}
    for family in families:
        fold = make_cira_leave_one_tool_out(cira,family,
            ratios=config.get("ratios",{"train":.7,"validation":.15,"test":.15}),
            seed=int(config.get("seed",42)))
        folder=out/f"held_out_{family}"
        folder.mkdir()
        save_shared_splits(fold,folder/"splits",int(config.get("seed",42)))
        write_json(folder/"held_out_protocol.json",{
            "held_out_family":family,"dataset":"CIRA only",
            "selection_policy":"held-out family excluded from training/validation and parameter selection",
            "capture_limitation":"grouped flow holdout, not guaranteed independent acquisition runs"})
        summary[family]=_run_models(folder,config,models)
    write_json(out/"loto_summary.json",summary)
    return out


def diagnostic_candidates(config, smoke=False):
    base = deepcopy(config.get("models",{}).get("autoencoder",{}))
    base["embedding_dims"]=[8]
    base.setdefault("learning_rate",.001)
    base.setdefault("batch_size",256)
    base.setdefault("alpha",.0001)
    base.setdefault("max_epochs",200)
    base.setdefault("patience",20)
    if smoke:
        base.update(max_epochs=5,patience=3)
        return [("baseline_lr0.001", "baseline",base),
                ("log_rates_lr0.001","log_rates",deepcopy(base)),
                ("drop_rates_lr0.001","drop_rates",deepcopy(base))]
    settings=config.get("diagnostics",{})
    candidates=[]
    seen=set()
    def add(name,variant,patch):
        candidate={**deepcopy(base),**patch}
        key=(variant,json.dumps(candidate,sort_keys=True))
        if key not in seen:
            candidates.append((name,variant,candidate));seen.add(key)
    for variant in settings.get("variants",["baseline","log_rates","drop_rates"]):
        for lr in settings.get("learning_rates",[.0003,.001,.003]):
            add(f"{variant}_lr{lr:g}",variant,{"learning_rate":lr})
    for batch in settings.get("batch_sizes",[128,512]):
        add(f"baseline_batch{batch}","baseline",{"batch_size":batch})
    for alpha in settings.get("alphas",[.00001,.001]):
        add(f"baseline_alpha{alpha:g}","baseline",{"alpha":alpha})
    for patience in settings.get("patiences",[10,30]):
        add(f"baseline_patience{patience}","baseline",{"patience":patience})
    for dim in settings.get("embedding_dims",[4,12]):
        add(f"baseline_embedding{dim}","baseline",{"embedding_dims":[dim]})
    return candidates


def run_diagnostics(input_path, output, config, smoke=False):
    out=new_run(output,config,[input_path])
    full=pd.read_parquet(input_path)
    audit_split_dataframe(full,mode="anomaly")
    # Never train/select/score on test in this diagnostic run.
    development=full.loc[full["split"].isin(["train","validation","rate_validation"])].copy()
    if development.loc[development["split"].eq("rate_validation")].empty:
        raise ValueError("A rate_validation diagnostic challenge is required")
    if not development["binary_label"].eq(0).all():
        raise ValueError("Diagnostic partitions must be benign only")
    development=add_validation_roles(development,int(config.get("seed",42)))
    split_dir=out/"splits";split_dir.mkdir()
    split=split_dir/"anomaly_detection_splits.parquet"
    development.to_parquet(split,index=False,compression="zstd")
    rows=[]
    seeds=[42] if smoke else config.get("diagnostics",{}).get("seeds",[42,43])
    for name,variant,parameters in diagnostic_candidates(config,smoke):
        for seed in seeds:
            run_config=deepcopy(config)
            run_config.setdefault("models",{})["autoencoder"]=parameters
            run_config["preprocessing"]={"variant":variant}
            folder=out/f"{name}_seed{seed}";folder.mkdir()
            started=time.perf_counter()
            try:
                artifact=train_model("autoencoder",split_path=split,output_dir=folder/"models",
                                     config=run_config,seed=int(seed))
                bundle=joblib.load(artifact)
                reports={}
                for part in ("validation","rate_validation"):
                    report=evaluate_model(artifact,split_path=split,output_dir=folder,split_name=part)
                    frame=development.loc[development["split"].eq(part)].reset_index(drop=True)
                    scores=pd.read_parquet(report["predictions_file"])["anomaly_score"].to_numpy()
                    reports[part]=report
                    write_json(folder/"metrics"/f"{part}_research_metrics.json",
                               enriched_report(frame,scores,report["metrics"]["overall"]["threshold"],config))
                model_config=bundle["model_config"]
                write_json(folder/"learning_curve.json",model_config["training_history"])
                import matplotlib.pyplot as plt
                history=model_config["training_history"]
                figure,axis=plt.subplots(figsize=(7,4))
                axis.plot([r["epoch"] for r in history],[r["train_mse"] for r in history],label="train")
                axis.plot([r["epoch"] for r in history],[r["selection_validation_mse"] for r in history],label="selection validation")
                axis.axvline(model_config["best_epoch"],color="grey",linestyle="--",label="selected checkpoint")
                axis.set(xlabel="Epoch",ylabel="MSE",title=f"{name}, seed {seed}")
                axis.set_yscale("log");axis.legend();figure.tight_layout()
                figure.savefig(folder/"learning_curve.png",dpi=120);plt.close(figure)
                role_reports={}
                validation_frame=development.loc[development["split"].eq("validation")].reset_index(drop=True)
                validation_scores=pd.read_parquet(reports["validation"]["predictions_file"])["anomaly_score"].to_numpy()
                for role in ("selection","calibration"):
                    role_mask=validation_frame["validation_role"].eq(role).to_numpy()
                    role_reports[role]=enriched_report(validation_frame.loc[role_mask],validation_scores[role_mask],
                                                       bundle["thresholds"][bundle["primary_threshold"]],config)
                write_json(folder/"metrics"/"validation_roles.json",role_reports)
                rows.append({"candidate":name,"variant":variant,"seed":seed,"status":"complete",
                             "learning_rate":parameters["learning_rate"],"batch_size":parameters["batch_size"],
                             "alpha":parameters["alpha"],"patience":parameters["patience"],
                             "selected_embedding_dim":model_config["selected_embedding_dim"],
                             "epochs":model_config["epochs_trained"],"best_epoch":model_config["best_epoch"],
                             "selection_validation_mse":model_config["selected_validation_mse"],
                             "calibration_fpr":bundle["realized_validation_fpr"],
                             "rate_validation_fpr":reports["rate_validation"]["metrics"]["overall"]["false_positive_rate"],
                             "high_rate_fpr":reports["rate_validation"]["rate_challenge_metrics"]["high_rate"]["false_positive_rate"],
                             "seconds":time.perf_counter()-started})
            except (ValueError,FloatingPointError) as error:
                write_json(folder/"failure.json",{"candidate":name,"seed":seed,"error":str(error)})
                rows.append({"candidate":name,"variant":variant,"seed":seed,"status":"failed","error":str(error)})
    write_json(out/"diagnostics_summary.json",{
        "smoke":smoke,"test_scored":False,"rows":rows,
        "notes":["No automatic winner or claim about attack recall: development partitions are benign only.",
                 "MSE cannot be ranked across different feature representations/dimensions.",
                 "Calibration FPR is an in-sample operating constraint, not an independent estimate.",
                 "rate_validation originates from inspected legacy test; exploratory challenge only.",
                 "One-factor-at-a-time optimizer study plus preprocessing x learning-rate grid; not all interactions."]})
    table=pd.DataFrame(rows)
    table.to_csv(out/"diagnostics_summary.csv",index=False)
    complete=table.loc[table["status"].eq("complete")]
    text=["# Autoencoder diagnostic study", "", f"Completed fits: {len(complete)} / {len(table)}.",
          "", "Test rows were not scored. Attack recall is not measurable on these benign-only partitions.",
          "Calibration FPR is measured on threshold-calibration data and is not independent validation.",
          "MSE units differ between preprocessing representations; compare learning-rate curves within a representation.",
          "The high-rate challenge came from an inspected test and supports exploratory diagnosis only.", "",
          "| Candidate | Fits | Challenge FPR mean | Min | Max | Mean epochs |", "|---|---:|---:|---:|---:|---:|"]
    if not complete.empty:
        for name,part in complete.groupby("candidate",sort=True):
            text.append(f"| {name} | {len(part)} | {part.rate_validation_fpr.mean():.4f} | {part.rate_validation_fpr.min():.4f} | {part.rate_validation_fpr.max():.4f} | {part.epochs.mean():.1f} |")
    text += ["", "No winning candidate is selected automatically; a lower challenge FPR does not prove preserved attack recall."]
    (out/"diagnostics_analysis.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    return out
