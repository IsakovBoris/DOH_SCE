"""Controlled paper-aligned AE adaptations on immutable canonical development rows.

This is not an exact replication of the unavailable Monroy NFStream16 dataset.
No external unseen family or final-test row is scored by this module.
"""
from __future__ import annotations
from copy import deepcopy
import importlib.metadata
from pathlib import Path
import time
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import roc_auc_score, roc_curve
from .schema import FEATURE_COLUMNS, KNOWN_FAMILIES
from .research_io import PROJECT_ROOT, checked_output, write_json, sha256, environment, code_manifest
from .attack_development import select_known_validation_attacks, assert_no_development_overlap
from .metrics import threshold_at_max_fpr
from .research_metrics import cluster_bootstrap_rate
from .split_data import leakage_group_ids
from .models.autoencoder import AutoencoderDetector

UNDEFINED_NONNEGATIVE = ["PacketTimeCoefficientofVariation", "ResponseTimeTimeVariance",
    "ResponseTimeTimeStandardDeviation", "ResponseTimeTimeMean", "ResponseTimeTimeMode"]
MISSING_RESPONSE = ["ResponseTimeTimeMedian", "ResponseTimeTimeSkewFromMedian"]

class ReplicationPreprocessor:
    """Train-only scaling; held-out MinMax values may lie outside [0,1]."""
    def __init__(self, scaling="standard", *, drop_rates=False, undefined_indicators=False, clip=False):
        if scaling not in ("standard", "minmax"):
            raise ValueError("Unknown scaling")
        if clip and scaling != "minmax":
            raise ValueError("Clipping is a separate MinMax-only diagnostic")
        self.scaling=scaling; self.drop_rates=drop_rates
        self.undefined_indicators=undefined_indicators;self.clip=clip
    def _represent(self, frame):
        data=frame[FEATURE_COLUMNS].astype(float).copy()
        if self.drop_rates: data=data.drop(columns=["FlowSentRate","FlowReceivedRate"])
        if self.undefined_indicators:
            for col in UNDEFINED_NONNEGATIVE:
                # Only the exact source sentinel in mathematically nonnegative fields.
                missing=data[col].eq(-1)
                data[col+"_undefined"]=missing.astype(float)
                data[col]=data[col].mask(missing)
            for col in MISSING_RESPONSE:
                data[col+"_missing"]=data[col].isna().astype(float)
        if np.isinf(data.to_numpy()).any():raise ValueError("Infinite input")
        return data
    def fit(self, frame):
        values=self._represent(frame)
        if values.empty or values.isna().all().any():raise ValueError("Empty/all-missing training column")
        self.feature_columns_=list(values)
        self.imputer_=SimpleImputer(strategy="median").fit(values)
        array=self.imputer_.transform(values)
        self.train_min_=array.min(axis=0);self.train_max_=array.max(axis=0)
        self.scaler_=(StandardScaler() if self.scaling=="standard" else MinMaxScaler(clip=self.clip)).fit(array)
        return self
    def transform(self, frame):
        values=self._represent(frame)
        if list(values)!=self.feature_columns_:raise ValueError("Representation order mismatch")
        output=self.scaler_.transform(self.imputer_.transform(values))
        if not np.isfinite(output).all():raise ValueError("Nonfinite transformed input")
        return pd.DataFrame(output,columns=self.feature_columns_,index=frame.index)
    def range_report(self, frame):
        values=self.imputer_.transform(self._represent(frame))
        outside=(values<self.train_min_) | (values>self.train_max_)
        return {"rows":len(frame),"rows_outside_training_range":int(outside.any(axis=1).sum()),
                "features":{c:{"below":int((values[:,i]<self.train_min_[i]).sum()),
                               "above":int((values[:,i]>self.train_max_[i]).sum())}
                            for i,c in enumerate(self.feature_columns_)}}

def partition_inputs(development, attacks):
    """Never admit final test or unseen attacks into this diagnostic study."""
    if development["split"].eq("test").any():raise ValueError("Final test rows forbidden in development input")
    if not development.binary_label.eq(0).all():raise ValueError("Development matrix must be benign-only")
    if not development["split"].isin(["train","validation","rate_validation"]).all():raise ValueError("Unknown development split")
    if not attacks.binary_label.eq(1).all() or not attacks.family.isin(KNOWN_FAMILIES).all() or not attacks.dataset.eq("CIRA").all():
        raise ValueError("Only designated known CIRA validation attacks may be scored")
    if not attacks["split"].eq("validation").all():raise ValueError("Attack source must be validation")
    parts={"train":development.loc[development.split.eq("train")].copy(),
           "selection":development.loc[development.split.eq("validation") & development.validation_role.eq("selection")].copy(),
           "calibration":development.loc[development.split.eq("validation") & development.validation_role.eq("calibration")].copy(),
           "rate_challenge":development.loc[development.split.eq("rate_validation")].copy(),
           "known_attack_development":attacks.copy()}
    if any(p.empty for p in parts.values()):raise ValueError("All five development partitions are required")
    return {k:v.reset_index(drop=True) for k,v in parts.items()}

def input_equality_audit(parts, prep):
    names=[];vectors=[]
    for name,frame in parts.items():
        names.extend([name]*len(frame));vectors.append(prep.transform(frame).to_numpy(np.float32))
    values=pd.DataFrame(np.concatenate(vectors))
    groups=values.groupby(list(values),sort=False,dropna=False).ngroup()
    crossed=pd.DataFrame({"group":groups,"phase":names}).groupby("group").phase.nunique().gt(1)
    if crossed.any():raise ValueError(f"{int(crossed.sum())} float32 vectors cross development partitions")
    return {"dtype":"float32","rows":len(values),"input_columns":values.shape[1],
            "distinct_vectors":int(groups.nunique()),"cross_partition_vectors":0}

def _sklearn_fit(x,v, settings,seed):
    model=AutoencoderDetector(embedding_dim=8,max_epochs=settings.get("epochs",200),
        patience=20,min_delta=1e-5,batch_size=settings.get("batch_size",256),
        learning_rate=.001,alpha=settings.get("alpha",.0001),random_state=seed)
    if settings.get("advancing_rng"):
        model.random_state=np.random.RandomState(seed)
    return model.fit(x,v)

def _fit_model(x,v,settings,seed):
    if settings["backend"]=="sklearn":return _sklearn_fit(x,v,settings,seed)
    from .models.paper_autoencoder import TensorflowAutoencoder
    return TensorflowAutoencoder(hidden_layers=tuple(settings.get("hidden_layers",[64,16,8,16,64])),
        batch_normalization=settings.get("batch_normalization",False),
        activation=settings.get("activation","relu"),output_activation=settings.get("output_activation","linear"),
        learning_rate=.001,batch_size=settings.get("batch_size",256),max_epochs=settings.get("epochs",30),
        seed=seed,checkpoint=settings.get("checkpoint","last"),alpha=0.,adam_epsilon=1e-7).fit(x,v)

def _quantiles(scores):
    return {str(q):float(np.quantile(scores,q)) for q in (0,.5,.9,.95,.99,.995,1)}

def _rate(values,groups,repetitions,seed):
    return cluster_bootstrap_rate(np.asarray(values,dtype=np.uint8),groups,
        bootstrap_repetitions=repetitions,seed=seed)

def operating_report(parts,scores,threshold,groups,repetitions,seed):
    report={"threshold":float(threshold),"parts":{},"by_family":{}}
    for name in ("selection","calibration","rate_challenge"):
        prediction=scores[name]>threshold
        report["parts"][name]={"rows":len(prediction),"false_positives":int(prediction.sum()),
            "benign_fpr":float(prediction.mean()),"uncertainty":_rate(prediction,groups[name],repetitions,seed)}
    frame=parts["known_attack_development"];prediction=scores["known_attack_development"]>threshold
    report["known_attack_recall"]=float(prediction.mean())
    report["known_attack_uncertainty"]=_rate(prediction,groups["known_attack_development"],repetitions,seed)
    for family in KNOWN_FAMILIES:
        mask=frame.family.eq(family).to_numpy();chosen=prediction[mask]
        calibration=scores["calibration"];attacks=scores["known_attack_development"][mask]
        report["by_family"][family]={"attack_rows":int(mask.sum()),"recall":float(chosen.mean()),
            "recall_uncertainty":_rate(chosen,groups["known_attack_development"][mask],repetitions,seed),
            "calibration_benign_rows":len(calibration),"roc_auc_vs_calibration":float(roc_auc_score(
                np.r_[np.zeros(len(calibration)),np.ones(len(attacks))],np.r_[calibration,attacks]))}
    return report

def endpoint_candidate(frame):
    """Exploratory endpoint metadata; does not assert a verified DoH provider."""
    import ipaddress
    def global_ip(value):
        try:return ipaddress.ip_address(str(value)).is_global
        except ValueError:return False
    source=frame.SourceIP.map(global_ip);destination=frame.DestinationIP.map(global_ip)
    endpoint=np.where(source&~destination,frame.SourceIP,np.where(destination&~source,frame.DestinationIP,"ambiguous"))
    return pd.Series(endpoint,index=frame.index)

def run_study(development_path,source_split,output,config,*,smoke=False,candidates=None):
    paths=[Path(development_path).resolve(),Path(source_split).resolve()]
    if any(not p.is_relative_to(PROJECT_ROOT) for p in paths):raise ValueError("Inputs must remain in the selected project")
    development=pd.read_parquet(paths[0]);attacks=select_known_validation_attacks(pd.read_parquet(paths[1]))
    parts=partition_inputs(development,attacks)
    raw_audit=assert_no_development_overlap(development,attacks)
    all_rows=pd.concat(parts.values(),ignore_index=True)
    all_groups=leakage_group_ids(all_rows).to_numpy()
    groups={};offset=0
    for name,frame in parts.items():
        groups[name]=all_groups[offset:offset+len(frame)];offset+=len(frame)
    definitions=config["candidates"]
    if candidates:
        unknown=set(candidates)-set(definitions)
        if unknown:raise ValueError(f"Unknown candidates: {unknown}")
        definitions={k:v for k,v in definitions.items() if k in candidates}
    out=checked_output(output,create=True)
    env=environment()
    for pkg in ("tensorflow","keras","scipy"):
        try:env["packages"][pkg]=importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:env["packages"][pkg]=None
    provenance={"environment":env,"code_sha256":code_manifest(),"config":config,
        "inputs":{str(p.relative_to(PROJECT_ROOT)):sha256(p) for p in paths},
        "raw_group_audit":raw_audit,"counts":{k:len(v) for k,v in parts.items()},
        "data_role":"exploratory development; historical test already inspected",
        "final_test_scored":False,"external_unseen_scored":False,"exact_paper_replication":False,
        "reason":"Canonical29 DoHlyzer features and CIRA normal differ from unavailable author NFStream16 data",
        "smoke":smoke,"configured_candidates_before_scoring":list(definitions),
        "assumptions":["ReLU hidden and linear output unless explicitly varied; paper activation unspecified",
            "BN after hidden Dense before activation; momentum .99 and epsilon .001; placement unspecified by authors",
            "Train-only median imputation/MinMax fit; MinMax unclipped unless explicitly varied",
            "Adam epsilon1e-7, Glorot initializers and fresh shuffles are implementation assumptions",
            "Final epoch for TF fixed-budget models; best benign-MSE checkpoint is a separate diagnostic",
            "Endpoint metadata is exploratory, not verified provider provenance",
            "Cross-framework anchor changes optimizer/initialization/loss details along with backend"],
        "original_protocol_gate":{"ready":False,"missing":["author NFStream16 feature names/order/definitions and extraction settings",
            "matching original five benign datasets and malicious scenarios, including confirmed DGA modes",
            "author code/activation/BN details and original split/threshold procedure"]}}
    write_json(out/"provenance.json",provenance)
    rows=[];predictions={};rep=int(config.get("bootstrap_repetitions",200));seeds=config.get("seeds",[42,43,44])
    if smoke:seeds=seeds[:1];rep=0
    for name,settings in definitions.items():
        prep=ReplicationPreprocessor(settings.get("scaling","standard"),drop_rates=settings.get("drop_rates",False),
            undefined_indicators=settings.get("undefined_indicators",False),clip=settings.get("clip",False)).fit(parts["train"])
        try:audit=input_equality_audit(parts,prep)
        except ValueError as error:
            write_json(out/(name+"_blocked.json"),{"error":str(error),"status":"blocked_before_fit"})
            rows.append({"candidate":name,"status":"blocked","error":str(error)});continue
        values={k:prep.transform(v).to_numpy(np.float32) for k,v in parts.items()}
        for seed in seeds:
            folder=out/f"{name}_seed{seed}";folder.mkdir();started=time.perf_counter()
            effective=deepcopy(settings)
            if smoke:effective["epochs"]=2
            print(f"Fitting {name}, seed={seed}, settings={effective}",flush=True)
            model=_fit_model(values["train"],values["selection"],effective,int(seed))
            scores={k:model.score_samples(v) for k,v in values.items()}
            if any(not np.isfinite(s).all() for s in scores.values()):raise ValueError("Nonfinite scores")
            if settings["backend"]=="sklearn":joblib.dump(model,folder/"model.joblib",compress=3)
            else:model.save(folder/"model")
            joblib.dump(prep,folder/"preprocessor.joblib",compress=3)
            frozen_check=None
            if name=="sklearn_legacy200" and not smoke:
                original=PROJECT_ROOT/f"results/research/preparation_ae_diagnostics_20261017/baseline_lr0.001_seed{seed}/models/autoencoder.joblib"
                if original.is_file():
                    frozen=joblib.load(original)
                    old_values=frozen["preprocessor"].transform(parts["known_attack_development"]).to_numpy(np.float32)
                    old_scores=frozen["model"].score_samples(old_values)
                    frozen_check={"original_artifact_sha256":sha256(original),"max_score_absolute_difference":float(np.max(np.abs(old_scores-scores["known_attack_development"]))),
                        "scores_equal_exactly":bool(np.array_equal(old_scores,scores["known_attack_development"]))}
                    frozen_check["weights_equal_exactly"]=all(np.array_equal(a,b) for a,b in zip(model.model_.coefs_,frozen["model"].model_.coefs_))
                    frozen_check["numerical_environment_matches"]=frozen.get("environment",{}).get("machine")==env["machine"]
                    frozen_check["note"]="Native ARM training may differ from historical x86 BLAS; controls within this study use the same native environment."
                    if frozen_check["numerical_environment_matches"] and not frozen_check["scores_equal_exactly"]:
                        raise AssertionError("Legacy control failed frozen-model reproduction in matching architecture")
            policies={f"calibration_fpr_{target:g}":threshold_at_max_fpr(scores["calibration"],target) for target in config.get("fpr_targets",[.005,.01,.025,.05])}
            policies["train_mu_plus_3sigma"]=float(scores["train"].mean()+3*scores["train"].std())
            reports={k:operating_report(parts,scores,t,groups,rep,20261018) for k,t in policies.items()}
            primary=reports["calibration_fpr_0.01"]
            feature_rows=[]
            for phase,frame in parts.items():
                residual=(model.reconstruct(values[phase])-values[phase])**2
                partitions={"all":np.ones(len(frame),dtype=bool)}
                if phase=="known_attack_development":partitions.update({f:frame.family.eq(f).to_numpy() for f in KNOWN_FAMILIES})
                for family,mask in partitions.items():
                    means=residual[mask].mean(axis=0)
                    for col,mean in zip(prep.feature_columns_,means):
                        feature_rows.append({"phase":phase,"family":family,"feature":col,"mean_squared_residual":float(mean),
                            "fraction_of_total_mean_residual":float(mean/means.sum()) if means.sum() else 0.})
            pd.DataFrame(feature_rows).to_csv(folder/"feature_residuals.csv",index=False)
            endpoint_rows=[]
            for phase in ("selection","calibration","rate_challenge"):
                endpoints=endpoint_candidate(parts[phase])
                for endpoint in endpoints.unique():
                    mask=endpoints.eq(endpoint).to_numpy()
                    endpoint_rows.append({"phase":phase,"endpoint_candidate":str(endpoint),"rows":int(mask.sum()),
                        "fpr_at_primary_threshold":float((scores[phase][mask]>primary["threshold"]).mean()),
                        "verified_provider":False})
            pd.DataFrame(endpoint_rows).to_csv(folder/"endpoint_diagnostics.csv",index=False)
            # Oracle ROC values diagnose separability on already designated development,
            # and are never saved as deployable thresholds or used to choose a model.
            diagnostic={}
            for family in KNOWN_FAMILIES:
                mask=attacks.family.eq(family).to_numpy()
                cal=scores["calibration"];mal=scores["known_attack_development"][mask]
                fpr,tpr,_=roc_curve(np.r_[np.zeros(len(cal)),np.ones(len(mal))],np.r_[cal,mal],drop_intermediate=False)
                diagnostic[family]={"roc_auc":float(roc_auc_score(np.r_[np.zeros(len(cal)),np.ones(len(mal))],np.r_[cal,mal])),
                    "oracle_development_tpr_at_empirical_fpr_1pct":float(tpr[fpr<=.01].max()),
                    "status":"optimistic development diagnostic; not a validation-selected operating point"}
            write_json(folder/"score_distribution.json",{k:_quantiles(v) for k,v in scores.items()})
            write_json(folder/"range_diagnostics.json",{k:prep.range_report(v) for k,v in parts.items()})
            write_json(folder/"operating_points.json",reports)
            write_json(folder/"ranking_diagnostics.json",diagnostic)
            write_json(folder/"learning_curve.json",model.training_history_)
            metadata={"candidate":name,"seed":int(seed),"settings":effective,"representation_audit":audit,
                "frozen_control_check":frozen_check,"epochs":model.epochs_trained_,"best_epoch":model.best_epoch_,
                "selected_epoch":getattr(model,"selected_epoch_",model.best_epoch_),"final_test_scored":False,
                "seconds":time.perf_counter()-started}
            write_json(folder/"run.json",metadata)
            np.savez_compressed(folder/"scores.npz",**scores)
            predictions[(name,seed)]={phase:scores[phase]>primary["threshold"] for phase in scores}
            row={"candidate":name,"seed":int(seed),"status":"complete","backend":settings["backend"],
                "scaling":prep.scaling,"features":len(prep.feature_columns_),"epochs":model.epochs_trained_,
                "best_epoch":model.best_epoch_,"selected_epoch":metadata["selected_epoch"],
                "selection_fpr":primary["parts"]["selection"]["benign_fpr"],
                "calibration_fpr":primary["parts"]["calibration"]["benign_fpr"],
                "challenge_fpr":primary["parts"]["rate_challenge"]["benign_fpr"],
                "known_attack_recall":primary["known_attack_recall"],"seconds":metadata["seconds"]}
            for family in KNOWN_FAMILIES:row["recall_"+family]=primary["by_family"][family]["recall"]
            rows.append(row)
            pd.DataFrame(rows).to_csv(out/"progress.csv",index=False)
            print(f"Done {name} seed={seed}: challengeFPR={row['challenge_fpr']:.4f}, knownRecall={row['known_attack_recall']:.4f}, seconds={row['seconds']:.1f}",flush=True)
    # Paired differences resample the same observed groups for each contrast.
    contrasts=[]
    for child,settings in definitions.items():
        parent=settings.get("parent")
        if not parent:continue
        for seed in seeds:
            if (child,seed) not in predictions or (parent,seed) not in predictions:continue
            for phase in ("selection","rate_challenge","known_attack_development"):
                difference=predictions[(child,seed)][phase].astype(int)-predictions[(parent,seed)][phase].astype(int)
                a=_rate((difference==1),groups[phase],rep,20261018)
                # Direct paired bootstrap supports signed differences; same uniform group draws.
                codes,unique=pd.factorize(groups[phase],sort=False);n=len(unique)
                totals=np.bincount(codes);sums=np.bincount(codes,weights=difference)
                samples=[];rng=np.random.default_rng(20261018)
                if n>=2 and rep>=2:
                    for _ in range(rep):
                        draw=rng.integers(0,n,n);samples.append(sums[draw].sum()/totals[draw].sum())
                low,high=np.quantile(samples,[.025,.975]) if samples else (None,None)
                contrasts.append({"candidate":child,"parent":parent,"seed":int(seed),"phase":phase,
                    "difference":float(difference.mean()),"ci_lower":float(low) if low is not None else None,
                    "ci_upper":float(high) if high is not None else None,"clusters":n,
                    "direction":"child minus parent; positive means higher recall for attacks, higher FPR for benign",
                    "limitation":"conditional observed-group bootstrap; single challenge group has no CI"})
    write_json(out/"paired_contrasts.json",contrasts)
    pd.DataFrame(rows).to_csv(out/"summary.csv",index=False)
    write_json(out/"summary.json",{"rows":rows,"final_test_scored":False,"external_unseen_scored":False,
        "exact_paper_replication":False,"smoke":smoke,"completed_fits":sum(r["status"]=="complete" for r in rows)})
    return out
