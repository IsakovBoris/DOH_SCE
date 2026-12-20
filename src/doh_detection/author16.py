"""Independent subset replication using the unchanged author CSV archive.

Unknown author implementation details remain explicit assumptions. Primary
normal sampling uses unique raw-float32 vectors; the row-sampling arm is a
separate leakage diagnostic. No attack score selects the deployed threshold.
"""
from __future__ import annotations
import hashlib
import importlib.metadata
import io
import json
from pathlib import Path
import time
import zipfile
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve, roc_curve
from .research_io import PROJECT_ROOT, checked_output, write_json, sha256, environment, code_manifest
from .metrics import threshold_at_max_fpr

FEATURES = ["bytes_out", "num_pkts_out", "bytes_in", "num_pkts_in",
            "bytes_ration", "num_pkts_ration", "time", "av_pkt_size_in",
            "av_pkt_size_out", "var_pkt_size_in", "var_pkt_size_out",
            "median_in", "median_out", "mindelay", "avgdelay", "maxdelay"]
FILES = {
    "dga-generated-doh-traffic-multiple-connections.csv": ("attack", "DGA_MC"),
    "dga-generated-doh-traffic-single-connection.csv": ("attack", "DGA_SC"),
    "doh-traffic-using-adguard-server.csv": ("benign", "AdGuard"),
    "doh-traffic-using-cloudflare-server.csv": ("benign", "Cloudflare"),
    "doh-traffic-using-google-server.csv": ("benign", "Google"),
    "doh-traffic-using-quad9-server.csv": ("benign", "Quad9"),
}

def frame_groups(frame, dtype=np.float32):
    """Conservative grouping at raw float32 precision; normalize missing/zero."""
    values = frame[FEATURES].to_numpy(dtype=dtype).copy()
    values[values == 0] = 0
    normalized = pd.DataFrame(values, columns=FEATURES)
    groups = pd.util.hash_pandas_object(normalized, index=False).to_numpy(np.uint64)
    # Hashing is only an accelerator: verify that it has not merged distinct vectors.
    if pd.Series(groups).nunique() != len(normalized.drop_duplicates()):
        raise ValueError("Feature hash collision")
    return groups

def load_archive(path):
    path = Path(path).resolve()
    if not path.is_relative_to(PROJECT_ROOT):
        raise ValueError("Input must be inside selected project")
    tables = {}
    with zipfile.ZipFile(path) as archive:
        infos = archive.infolist()
        if len(infos) != len(FILES) or {v.filename for v in infos} != set(FILES):
            raise ValueError("Unexpected archive inventory; inspect before using")
        if sum(v.file_size for v in infos) > 100_000_000:
            raise ValueError("Unexpected expanded archive size")
        bad = archive.testzip()
        if bad is not None:
            raise ValueError(f"Bad ZIP CRC: {bad}")
        for info in infos:
            frame = pd.read_csv(io.BytesIO(archive.read(info.filename)))
            if list(frame.columns) != FEATURES:
                raise ValueError(f"Feature schema/order mismatch: {info.filename}")
            values = frame.to_numpy(dtype=float)
            if np.isinf(values).any() or (values < 0).any():
                raise ValueError("Unexpected infinite/negative value")
            kind, name = FILES[info.filename]
            frame["source"] = name
            frame["kind"] = kind
            frame["source_row"] = np.arange(len(frame))
            frame["row_id"] = [f"{name}:{i}" for i in range(len(frame))]
            frame["missing_input"] = np.isnan(values).any(axis=1)
            frame["group16"] = frame_groups(frame)
            frame["exact_group16"] = frame_groups(frame, dtype=np.float64)
            tables[name] = frame
    return tables

def _formula_report(frame):
    x = frame[FEATURES].to_numpy(float)
    def difference(left, right):
        a, b = np.asarray(left, float), np.asarray(right, float)
        valid = np.isfinite(a) & np.isfinite(b)
        return dict(checked=int(valid.sum()),
                    max_absolute_error=float(np.max(np.abs(a[valid]-b[valid]))) if valid.any() else None,
                    all_close=bool(np.allclose(a[valid], b[valid], rtol=1e-9, atol=1e-9)))
    return {
        "median_in_vs_mean_in": difference(frame.median_in, frame.av_pkt_size_in),
        "median_out_vs_mean_out": difference(frame.median_out, frame.av_pkt_size_out),
        "duration_vs_mean_delay_times_intervals": difference(
            frame.time, frame.avgdelay*(frame.num_pkts_in+frame.num_pkts_out-1)),
        "constant_columns": [c for c in FEATURES if frame[c].nunique(dropna=False) == 1],
        "feature_min": dict(zip(FEATURES, np.nanmin(x, axis=0).tolist())),
        "feature_median": dict(zip(FEATURES, np.nanmedian(x, axis=0).tolist())),
        "feature_max": dict(zip(FEATURES, np.nanmax(x, axis=0).tolist())),
    }

def audit_archive(path, output):
    output = checked_output(output, create=True)
    tables = load_archive(path)
    counts = []
    details = {}
    for name, frame in tables.items():
        raw_unique = len(frame[FEATURES].drop_duplicates())
        counts.append(dict(source=name, kind=frame.kind.iloc[0], rows=len(frame),
                           unique_float64=raw_unique, duplicate_excess_float64=len(frame)-raw_unique,
                           unique_raw_float32=int(frame.group16.nunique()),
                           missing_rows=int(frame.missing_input.sum()),
                           max_raw32_multiplicity=int(frame.group16.value_counts().max())))
        details[name] = _formula_report(frame)
        details[name]["missing_by_column"] = frame[FEATURES].isna().sum().astype(int).to_dict()
    pairs = []
    names = list(tables)
    for i, name in enumerate(names):
        for other in names[i+1:]:
            left, right = tables[name], tables[other]
            common = np.intersect1d(left.group16, right.group16)
            pairs.append(dict(left=name, right=other, shared_raw32_groups=len(common),
                              left_rows=int(left.group16.isin(common).sum()),
                              right_rows=int(right.group16.isin(common).sum())))
    pd.DataFrame(counts).to_csv(output/"file_counts.csv", index=False)
    result = dict(archive=str(Path(path).resolve()), archive_bytes=Path(path).stat().st_size,
                  archive_sha256=sha256(path), zip_crc="PASS", feature_columns=FEATURES,
                  total_rows=sum(len(v) for v in tables.values()), files=counts,
                  formulas=details, source_overlaps=pairs,
                  limitations=[
                      "No extraction code, PCAP, capture/client identifiers, absolute timestamps or DGA-family IDs.",
                      "time is consistent with duration; unit unknown.",
                      "median_in/out numerically reproduce means; retain author values.",
                      "Repeated vectors do not prove artificial augmentation.",
                      "Only four normal providers and two DGA modes; eight of thirty paper pairs.",
                  ])
    write_json(output/"audit.json", result)
    pd.concat([t.drop(columns=FEATURES) for t in tables.values()], ignore_index=True).to_parquet(
        output/"row_index.parquet", index=False)
    return result

class AuthorPreprocessor:
    """Fit median imputation and MinMax on training only, retain all16 features."""
    def fit(self, frame):
        values = frame[FEATURES].to_numpy(float)
        if not len(values) or not np.isfinite(values).any(axis=0).all():
            raise ValueError("Empty or all-missing training column")
        if np.isinf(values).any():
            raise ValueError("Infinite training input")
        self.imputer_ = SimpleImputer(strategy="median").fit(values)
        imputed = self.imputer_.transform(values)
        self.scaler_ = MinMaxScaler(clip=False).fit(imputed)
        return self
    def transform(self, frame):
        values = self.scaler_.transform(self.imputer_.transform(frame[FEATURES].to_numpy(float)))
        values = values.astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite model input")
        return values

def exact_input_overlap(left, right):
    def tokens(x):
        a = np.asarray(x, dtype=np.float32).copy()
        a[a == 0] = 0
        return {row.tobytes() for row in a}
    a, b = tokens(left), tokens(right)
    return len(a & b)

def cohort_plan(frame, seed, protocol, cohort_size=2350, calibration_size=470, folds=5):
    if protocol not in {"unique16", "paper_rows"}:
        raise ValueError("Unknown protocol")
    if cohort_size % folds:
        raise ValueError("Cohort must divide exactly into folds")
    if frame.kind.ne("benign").any() or frame.missing_input.any():
        raise ValueError("Complete benign source required")
    candidates = frame.drop_duplicates("group16") if protocol == "unique16" else frame
    rng = np.random.default_rng(seed)
    order = rng.permutation(candidates.index.to_numpy())
    if len(order) < cohort_size:
        raise ValueError("Insufficient eligible normal rows")
    chosen = order[:cohort_size]
    chosen_groups = set(frame.loc[chosen, "group16"])
    remaining = frame.loc[~frame.group16.isin(chosen_groups)].drop_duplicates("group16")
    if len(remaining) < calibration_size:
        raise ValueError("Insufficient independent calibration groups")
    calibration = rng.permutation(remaining.index.to_numpy())[:calibration_size]
    result = []
    for fold, (train_pos, test_pos) in enumerate(KFold(folds, shuffle=True, random_state=seed).split(chosen)):
        train, test = chosen[train_pos], chosen[test_pos]
        overlap = len(set(frame.loc[train, "group16"]) & set(frame.loc[test, "group16"]))
        if protocol == "unique16" and overlap:
            raise ValueError("Primary raw32 split leakage")
        if set(frame.loc[calibration, "group16"]) & chosen_groups:
            raise ValueError("Calibration overlap")
        result.append(dict(fold=fold, train=train, test=test, calibration=calibration,
                           raw32_train_test_shared_groups=overlap))
    return result

def bootstrap_rate(predicted, groups, repetitions=500, seed=42):
    """Exact ordinary cluster bootstrap, compressed by (size,hits) categories."""
    values = np.asarray(predicted, dtype=np.uint8)
    groups = np.asarray(groups)
    if values.ndim != 1 or len(values) != len(groups) or not np.isin(values, [0,1]).all():
        raise ValueError("Aligned binary predictions/groups required")
    codes, unique = pd.factorize(groups, sort=False)
    if (codes < 0).any() or not len(values):
        raise ValueError("Nonempty nonmissing groups required")
    n = len(unique)
    sizes = np.bincount(codes, minlength=n)
    hits = np.bincount(codes, weights=values, minlength=n).astype(int)
    categories, counts = np.unique(np.column_stack([sizes, hits]), axis=0, return_counts=True)
    result = dict(estimate=float(values.mean()), rows=len(values), groups=n,
                  low=None, high=None, method="exact_duplicate_cluster_bootstrap",
                  repetitions=int(repetitions), conditional_on_fitted_model=True,
                  unknown_capture_dependence=True, degenerate=False)
    if n < 2 or repetitions < 2:
        return result
    rng = np.random.default_rng(seed)
    draws = rng.multinomial(n, counts/counts.sum(), size=repetitions)
    rates = (draws @ categories[:,1])/(draws @ categories[:,0])
    low, high = np.quantile(rates, [.025,.975])
    result.update(low=float(low), high=float(high), degenerate=bool(low == high))
    return result

def oracle_f1_threshold(benign, attack):
    labels = np.r_[np.zeros(len(benign)), np.ones(len(attack))]
    scores = np.r_[benign, attack]
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    f1 = 2*precision[:-1]*recall[:-1]/np.maximum(precision[:-1]+recall[:-1], 1e-300)
    i = int(np.argmax(f1))
    # sklearn PR uses >=; this project uses >.
    return float(np.nextafter(thresholds[i], -np.inf))

def metric_row(benign, attack, threshold, benign_groups, attack_groups, *, aucs=None,
               bootstrap=0, seed=42):
    b = np.asarray(benign) > threshold
    a = np.asarray(attack) > threshold
    tp, fp = int(a.sum()), int(b.sum())
    fn, tn = len(a)-tp, len(b)-fp
    if aucs is None:
        labels = np.r_[np.zeros(len(b)), np.ones(len(a))]
        scores = np.r_[benign, attack]
        aucs = (float(roc_auc_score(labels, scores)), float(average_precision_score(labels, scores)))
    row = dict(benign_rows=len(b), attack_rows=len(a), attack_prevalence=len(a)/(len(a)+len(b)),
               tp=tp, fp=fp, fn=fn, tn=tn, recall=float(a.mean()), benign_fpr=float(b.mean()),
               precision=tp/(tp+fp) if tp+fp else 0., f1=2*tp/(2*tp+fp+fn),
               accuracy=(tp+tn)/(len(a)+len(b)), roc_auc=aucs[0], pr_auc=aucs[1],
               threshold=float(threshold), attack_groups=len(np.unique(attack_groups)),
               benign_groups=len(np.unique(benign_groups)),
               recall_ci_low=None, recall_ci_high=None, fpr_ci_low=None, fpr_ci_high=None,
               bootstrap_degenerate=None)
    if bootstrap:
        ar = bootstrap_rate(a, attack_groups, bootstrap, seed)
        br = bootstrap_rate(b, benign_groups, bootstrap, seed+1)
        row.update(recall_ci_low=ar["low"], recall_ci_high=ar["high"],
                   fpr_ci_low=br["low"], fpr_ci_high=br["high"],
                   bootstrap_degenerate=ar["degenerate"] or br["degenerate"])
    return row

def attack_score_index(frame):
    """Reuse a score only for exactly equal original numerical feature vectors."""
    unique = frame.drop_duplicates("exact_group16").copy()
    mapping = pd.Series(np.arange(len(unique)), index=unique.exact_group16)
    return unique, mapping.loc[frame.exact_group16].to_numpy()


def _dump_config(path, config):
    write_json(path, config)

def _versions():
    value = environment()
    for name in ["tensorflow", "keras"]:
        value["packages"][name] = importlib.metadata.version(name)
    return value

def run_study(archive_path, output, config_path, *, smoke=False):
    output = checked_output(output, create=True)
    config = json.loads(Path(config_path).read_text())
    tables = load_archive(archive_path)
    config["smoke"] = bool(smoke)
    config["archive_sha256"] = sha256(archive_path)
    config["feature_columns"] = FEATURES
    config["code_manifest"] = code_manifest()
    config["config_sha256"] = sha256(config_path)
    config["unknown_author_settings"] = [
        "Activation functions; Dense->BN->activation placement; BN momentum/epsilon.",
        "TF/Keras versions and optimizer numerical defaults.",
        "Scaler fit scope, missing-value handling, seeds/fold indices and thresholds.",
        "Author extraction configuration and exact publication dataset version."
    ]
    _dump_config(output/"frozen_plan.json", config)
    write_json(output/"environment.json", _versions())
    attack_frames = {name:frame for name, frame in tables.items() if frame.kind.iloc[0] == "attack"}
    attack_unique = {name:attack_score_index(frame)[0] for name, frame in attack_frames.items()}
    attack_maps = {}
    for name, frame in attack_frames.items():
        unique = attack_unique[name]
        attack_maps[name] = attack_score_index(frame)[1]
        lookup = frame[["row_id","source_row","group16","exact_group16","missing_input"]].copy()
        lookup["score_index"] = attack_maps[name]
        lookup.to_parquet(output/f"{name}_score_index.parquet", index=False)
    providers = config["providers"][:1] if smoke else config["providers"]
    seeds = config["seeds"][:1] if smoke else config["seeds"]
    all_records, run_audits = [], []
    start = time.monotonic()
    for protocol in ["unique16", "paper_rows"]:
        protocol_seeds = seeds if protocol == "unique16" else seeds[:1]
        for seed in protocol_seeds:
            for provider in providers:
                normal = tables[provider]
                plans = cohort_plan(normal, seed, protocol, config["cohort_size"], config["calibration_size"], config["folds"])
                # Persist membership once; each row appears in exactly one held-out fold.
                memberships = []
                for part in plans:
                    for role in ["train","test","calibration"]:
                        for idx in part[role]:
                            memberships.append(dict(fold=part["fold"], role=role,
                                                    row_id=normal.loc[idx,"row_id"],
                                                    group16=str(normal.loc[idx,"group16"])))
                pd.DataFrame(memberships).to_csv(output/f"membership_{protocol}_{provider}_{seed}.csv", index=False)
                for part in (plans[:1] if smoke else plans):
                    variants = [("baseline", .001, "linear")]
                    if protocol == "unique16" and seed == config["seeds"][0] and part["fold"] == 0 and not smoke:
                        variants += [("lr_1e-4", .0001, "linear"), ("lr_1e-2", .01, "linear"),
                                     ("sigmoid_output", .001, "sigmoid")]
                    for variant, lr, out_activation in variants:
                        run_id = f"{protocol}_{provider}_s{seed}_f{part['fold']}_{variant}"
                        run_out = output/run_id
                        run_out.mkdir()
                        train = normal.loc[part["train"]]
                        test = normal.loc[part["test"]]
                        calibration = normal.loc[part["calibration"]]
                        prep = AuthorPreprocessor().fit(train)
                        x, b, c = [prep.transform(frame) for frame in [train,test,calibration]]
                        input_overlap = dict(train_test=exact_input_overlap(x,b),
                                             train_calibration=exact_input_overlap(x,c),
                                             test_calibration=exact_input_overlap(b,c))
                        if input_overlap["train_calibration"] or input_overlap["test_calibration"]:
                            raise ValueError(f"Calibration input leakage {run_id}: {input_overlap}")
                        if protocol == "unique16" and input_overlap["train_test"]:
                            raise ValueError(f"Model-input split leakage {run_id}: {input_overlap}")
                        attack_x = {name:prep.transform(frame) for name,frame in attack_unique.items()}
                        attack_benign_overlap = {
                            name:exact_input_overlap(np.vstack([x,b,c]), values)
                            for name,values in attack_x.items()}
                        if any(attack_benign_overlap.values()):
                            raise ValueError(f"Ambiguous cross-label model input: {attack_benign_overlap}")
                        from .models.paper_autoencoder import TensorflowAutoencoder
                        model = TensorflowAutoencoder(
                            hidden_layers=(62,9,62), batch_normalization=True,
                            activation="relu", output_activation=out_activation,
                            learning_rate=lr, batch_size=32, max_epochs=2 if smoke else config["epochs"],
                            seed=seed, checkpoint="last", patience=None, alpha=0., adam_epsilon=1e-7)
                        tick = time.monotonic()
                        model.fit(x,x)  # train only: no test or calibration data in fit/monitoring.
                        train_scores, benign_scores, calibration_scores = [model.score_samples(v) for v in [x,b,c]]
                        benign_flow_test = normal.loc[normal.group16.isin(test.group16)]
                        benign_flow_x = prep.transform(benign_flow_test)
                        if protocol == "unique16" and exact_input_overlap(x,benign_flow_x):
                            raise ValueError("Original-multiplicity benign model-input overlap")
                        benign_flow_scores = model.score_samples(benign_flow_x)
                        thresholds = {
                            "calibration_fpr_1pct":threshold_at_max_fpr(calibration_scores,.01),
                            "calibration_fpr_5pct":threshold_at_max_fpr(calibration_scores,.05),
                            "train_mean_plus_3sd":float(train_scores.mean()+3*train_scores.std()),
                        }
                        score_payload = dict(train=train_scores, benign_test=benign_scores,
                                             calibration=calibration_scores, benign_original_multiplicity=benign_flow_scores)
                        records = []
                        range_report = {}
                        for attack_name, values in attack_x.items():
                            unique_scores = model.score_samples(values)
                            score_payload[attack_name] = unique_scores
                            frame = attack_frames[attack_name]
                            scores = unique_scores[attack_maps[attack_name]]
                            probes = np.unique(np.r_[np.random.default_rng(7).choice(len(frame), min(257,len(frame)),replace=False), np.flatnonzero(frame.missing_input)])
                            if not np.array_equal(prep.transform(frame.iloc[probes]),values[attack_maps[attack_name][probes]]):
                                raise ValueError("Attack score lookup changed actual model inputs")
                            # Prespecified row-level evaluation sampling, common to all variants/protocols.
                            rng = np.random.default_rng(seed*1000+part["fold"]+123)
                            sampled = rng.choice(len(frame), config["attack_sample_size"], replace=False)
                            unique_positions = np.flatnonzero(~frame.group16.duplicated().to_numpy())
                            complete_positions = np.flatnonzero(~frame.missing_input.to_numpy())
                            sets = {"paper_prevalence":sampled, "full_flows":np.arange(len(frame)),
                                    "unique_groups":unique_positions, "complete_flows":complete_positions}
                            range_report[attack_name] = dict(
                                unique_model_inputs=len(values),
                                outside_train_range=int(((values<0)|(values>1)).any(axis=1).sum()),
                                source_missing_rows=int(frame.missing_input.sum()))
                            labels = np.r_[np.zeros(len(benign_scores)),np.ones(len(sampled))]
                            mixed_scores = np.r_[benign_scores,scores[sampled]]
                            fpr,tpr,roc_threshold = roc_curve(labels,mixed_scores,drop_intermediate=False)
                            pd.DataFrame(dict(fpr=fpr,tpr=tpr,threshold=roc_threshold)).to_csv(
                                run_out/f"roc_{attack_name}.csv", index=False)
                            for evaluation, positions in sets.items():
                                attack_scores = scores[positions]
                                attack_groups = frame.group16.to_numpy()[positions]
                                labels = np.r_[np.zeros(len(benign_scores)), np.ones(len(positions))]
                                pair_scores = np.r_[benign_scores, attack_scores]
                                aucs = (float(roc_auc_score(labels,pair_scores)),
                                        float(average_precision_score(labels,pair_scores)))
                                points = dict(thresholds)
                                if evaluation == "paper_prevalence":
                                    points["oracle_test_max_f1"] = oracle_f1_threshold(benign_scores,attack_scores)
                                for point, threshold in points.items():
                                    row = metric_row(benign_scores,attack_scores,threshold,
                                        test.group16.to_numpy(),attack_groups,aucs=aucs,
                                        bootstrap=config["bootstrap_repetitions"] if point=="calibration_fpr_1pct" and evaluation in {"full_flows","paper_prevalence"} else 0,
                                        seed=seed+part["fold"])
                                    row.update(run_id=run_id, protocol=protocol, provider=provider,
                                               seed=seed, fold=part["fold"], variant=variant,
                                               attack_mode=attack_name,evaluation=evaluation,
                                               operating_point=point, learning_rate=lr,
                                               output_activation=out_activation,
                                               calibration_rows=len(c), train_rows=len(x),
                                               calibration_fpr=float(np.mean(calibration_scores>threshold)),
                                               deployable_threshold=point!="oracle_test_max_f1",
                                               split_train_test_overlap=input_overlap["train_test"],
                                               benign_original_multiplicity_rows=len(benign_flow_test),
                                               benign_fpr_original_multiplicity=float(np.mean(benign_flow_scores>threshold)))
                                    records.append(row)
                            pd.DataFrame(dict(source_row=frame.source_row.iloc[sampled].to_numpy(),
                                              row_id=frame.row_id.iloc[sampled].to_numpy())).to_csv(
                                run_out/f"sample_{attack_name}.csv",index=False)
                        model.save(run_out/"model")
                        joblib.dump(prep,run_out/"preprocessor.joblib")
                        np.savez_compressed(run_out/"scores.npz",**score_payload)
                        pd.DataFrame(records).to_csv(run_out/"metrics.csv",index=False)
                        audit=dict(run_id=run_id, protocol=protocol, provider=provider, seed=seed,
                                   fold=part["fold"], variant=variant,
                                   train_rows=len(train),test_rows=len(test),calibration_rows=len(calibration),
                                   input_overlap=input_overlap, attack_benign_overlap=attack_benign_overlap,
                                   raw32_train_test_shared_groups=part["raw32_train_test_shared_groups"],
                                   train_mse=float(train_scores.mean()), seconds=time.monotonic()-tick,
                                   range_report=range_report,
                                   checkpoint="last", epochs=model.epochs_trained_,
                                   fit_monitored_only_training_rows=True)
                        write_json(run_out/"audit.json",audit)
                        all_records.extend(records);run_audits.append(audit)
                        print(json.dumps(dict(completed=len(run_audits),run_id=run_id,
                                              seconds=round(audit["seconds"],2))),flush=True)
    frame = pd.DataFrame(all_records)
    frame.to_csv(output/"metrics.csv",index=False)
    pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,dict)} for r in run_audits]).to_csv(output/"runs.csv",index=False)
    write_json(output/"execution_summary.json",dict(fits=len(run_audits), seconds=time.monotonic()-start,
               smoke=smoke, archive_sha256=sha256(archive_path),
               primary_overlap_runs=sum(any(r["input_overlap"].values()) for r in run_audits if r["protocol"]=="unique16"),
               paper_rows_overlap_runs=sum(r["input_overlap"]["train_test"]>0 for r in run_audits if r["protocol"]=="paper_rows")))
    summarize(output)
    return output

def summarize(output):
    output=checked_output(output)
    frame=pd.read_csv(output/"metrics.csv")
    keys=["protocol","variant","provider","attack_mode","evaluation","operating_point"]
    metrics=["recall","benign_fpr","f1","roc_auc","pr_auc"]
    rows=[]
    for values,part in frame.groupby(keys,sort=True):
        row=dict(zip(keys,values))
        row["evaluations"]=len(part)
        row["training_seeds"]=part.seed.nunique()
        for metric in metrics:
            row[metric+"_mean"]=float(part[metric].mean())
            row[metric+"_min"]=float(part[metric].min())
            row[metric+"_max"]=float(part[metric].max())
            row[metric+"_std"]=float(part[metric].std(ddof=1)) if len(part)>1 else None
        rows.append(row)
    pd.DataFrame(rows).to_csv(output/"pair_summary.csv",index=False,mode="x")
    seedrows=[]
    for values,part in frame.groupby(keys+["seed"],sort=True):
        row=dict(zip(keys+["seed"],values));row["folds"]=len(part)
        row.update({metric:float(part[metric].mean()) for metric in metrics});seedrows.append(row)
    pd.DataFrame(seedrows).to_csv(output/"seed_summary.csv",index=False,mode="x")
    # Never pool MSE or calculate a pooled AUC across different fitted models.
    summary=[]
    for values,part in pd.DataFrame(rows).groupby(["protocol","variant","evaluation","operating_point"]):
        row=dict(zip(["protocol","variant","evaluation","operating_point"],values))
        row["provider_attack_pairs"]=len(part)
        for metric in metrics:
            row[metric+"_median_of_pair_means"]=float(part[metric+"_mean"].median())
            row[metric+"_macro_mean"]=float(part[metric+"_mean"].mean())
        summary.append(row)
    pd.DataFrame(summary).to_csv(output/"subset_summary.csv",index=False,mode="x")
    return rows
