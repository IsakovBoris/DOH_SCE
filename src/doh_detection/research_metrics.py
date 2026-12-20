"""Strict flow metrics and connected-group bootstrap uncertainty.
All attack endpoints share the same held benign reference. Bootstrap addresses
identified session/duplicate dependence, not unknown capture or training-seed dependence.
Counts and rates remain flow weighted.
"""
from __future__ import annotations
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from .schema import LABEL_COLUMN, KNOWN_FAMILIES
from .split_data import leakage_group_ids
TUNNEL_FAMILIES = ("dnstt", "tcp-over-dns", "tuns")
DGA_FAMILIES = ("PadCrypt", "Sisron", "Tinba", "Zloader")

def cluster_bootstrap_rate(successes, groups, *, bootstrap_repetitions=1000, confidence_level=.95, seed=42):
    """Resample whole groups uniformly; use total successes / total rows."""
    values,tokens=np.asarray(successes),np.asarray(groups)
    if values.ndim != 1 or tokens.ndim != 1 or len(values) != len(tokens):
        raise ValueError("successes and groups must be equally sized 1-D arrays")
    if not np.isin(values,[0,1]).all() or pd.isna(tokens).any():
        raise ValueError("Binary successes and non-missing groups required")
    if not 0 < confidence_level < 1:
        raise ValueError("confidence_level must lie between zero and one")
    if int(bootstrap_repetitions) != bootstrap_repetitions or bootstrap_repetitions < 0:
        raise ValueError("bootstrap_repetitions must be a non-negative integer")
    bootstrap_repetitions=int(bootstrap_repetitions)
    codes,unique=pd.factorize(tokens,sort=False);n=len(unique)
    out=dict(estimate=float(values.mean()) if len(values) else None,rows=int(len(values)),clusters=int(n),
             ci_lower=None,ci_upper=None,confidence_level=float(confidence_level),seed=int(seed),
             method="percentile_cluster_bootstrap_flow_weighted_rate",bootstrap_repetitions=bootstrap_repetitions,
             valid_repetitions=0,notes=[])
    if not len(values):
        out["notes"].append("Class absent; rate and interval unavailable.");return out
    if n<2:
        out["notes"].append("Only one dependence group; interval unavailable.");return out
    if bootstrap_repetitions<2:
        out["notes"].append("Bootstrap disabled or fewer than two resamples.");return out
    if n<20:out["notes"].append("Fewer than 20 groups; percentile coverage may be unstable.")
    totals=np.bincount(codes,minlength=n).astype(float)
    hits=np.bincount(codes,weights=values.astype(float),minlength=n)
    rng=np.random.default_rng(seed);samples=np.empty(bootstrap_repetitions)
    batch=max(1,min(64,2_000_000//n))
    for begin in range(0,bootstrap_repetitions,batch):
        end=min(begin+batch,bootstrap_repetitions)
        draw=rng.integers(0,n,size=(end-begin,n))
        samples[begin:end]=hits[draw].sum(axis=1)/totals[draw].sum(axis=1)
    alpha=(1-confidence_level)/2
    low,high=np.quantile(samples,[alpha,1-alpha])
    out.update(ci_lower=float(low),ci_upper=float(high),valid_repetitions=bootstrap_repetitions)
    if low==high:out["notes"].append("Degenerate empirical interval; population uncertainty is not zero.")
    return out

def _seed(seed,name):
    digest=hashlib.blake2b(name.encode(),digest_size=4).digest()
    return (int(seed)+int.from_bytes(digest,"little"))%(2**32)

def research_metrics(frame,scores,threshold,*,bootstrap_repetitions=1000,confidence_level=.95,seed=42,groups=None):
    """Counts, recall and shared benign FPR for attack families and endpoints.
    Supply groups computed before slicing when outside-row links must be retained.
    """
    required=[LABEL_COLUMN,"family","dataset"]
    missing=[c for c in required if c not in frame]
    if missing:raise ValueError(f"Missing annotations: {missing}")
    labels=frame[LABEL_COLUMN].to_numpy();scores=np.asarray(scores,dtype=float)
    if scores.ndim!=1 or len(scores)!=len(frame):raise ValueError("Exactly one score required for every evaluation row")
    if not np.isin(labels,[0,1]).all() or frame[required].isna().any().any():raise ValueError("Non-missing annotations and binary labels required")
    if not np.isfinite(scores).all() or not np.isfinite(threshold):raise ValueError("Evaluation scores and threshold must be finite")
    groups=leakage_group_ids(frame).to_numpy() if groups is None else np.asarray(groups)
    if groups.ndim!=1 or len(groups)!=len(frame) or pd.isna(groups).any():raise ValueError("Exactly one non-missing group required per row")
    attack,benign,pred=labels==1,labels==0,scores>threshold
    kwargs=dict(bootstrap_repetitions=bootstrap_repetitions,confidence_level=confidence_level)
    fpr=cluster_bootstrap_rate(pred[benign],groups[benign],seed=_seed(seed,"benign"),**kwargs)
    fp,nb=int(pred[benign].sum()),int(benign.sum());tn=nb-fp
    def endpoint(mask,name):
        chosen=np.asarray(mask,dtype=bool)&attack
        tp,na=int(pred[chosen].sum()),int(chosen.sum());fn=na-tp
        rec=cluster_bootstrap_rate(pred[chosen],groups[chosen],seed=_seed(seed,name),**kwargs)
        combined=chosen|benign;both=na>0 and nb>0
        return dict(rows=na+nb,attack_rows=na,benign_rows=nb,tp=tp,fn=fn,fp=fp,tn=tn,
                    recall=rec["estimate"],true_positive_rate=rec["estimate"],false_positive_rate=fpr["estimate"],benign_fpr=fpr["estimate"],
                    precision=tp/(tp+fp) if tp+fp else None,accuracy=(tp+tn)/(na+nb) if na+nb else None,
                    balanced_accuracy=(rec["estimate"]+1-fpr["estimate"])/2 if both else None,
                    f1=2*tp/(2*tp+fp+fn) if na and 2*tp+fp+fn else None,
                    roc_auc=float(roc_auc_score(labels[combined],scores[combined])) if both else None,
                    pr_auc=float(average_precision_score(labels[combined],scores[combined])) if both else None,
                    attack_clusters=rec["clusters"],benign_clusters=fpr["clusters"],recall_uncertainty=rec,benign_fpr_uncertainty=fpr,
                    threshold=float(threshold),target_dataset_benign_fpr=None,
                    benign_reference="all benign rows in this held evaluation split",
                    mean_attack_score=float(scores[chosen].mean()) if na else None)
    families={}
    for family in sorted(frame["family"].astype(str).unique()):
        mask=frame["family"].eq(family).to_numpy();row=endpoint(mask,"family:"+family)
        row.update(flows=int(mask.sum()),family_benign_rows=int((mask&benign).sum()),mean_anomaly_score=float(scores[mask].mean()))
        families[family]=row
    cira=frame["dataset"].eq("CIRA").to_numpy()
    endpoints={"CIRA_only":endpoint(cira,"CIRA_only"),
               "known_CIRA":endpoint(cira&frame["family"].isin(KNOWN_FAMILIES).to_numpy(),"known_CIRA"),
               "unseen_tunnel_tools":endpoint(frame["family"].isin(TUNNEL_FAMILIES).to_numpy(),"tunnel"),
               "DGA":endpoint(frame["family"].isin(DGA_FAMILIES).to_numpy(),"DGA"),
               "all_external_attacks":endpoint(~cira,"external")}
    if "held_out_family" in frame:
        held_families=frame["held_out_family"].dropna().astype(str).unique().tolist()
        held=cira & frame["family"].isin(held_families).to_numpy()
        seen=cira & frame["family"].isin(KNOWN_FAMILIES).to_numpy() & ~held
        endpoints["fold_held_out_tool"]=endpoint(held,"fold_held_out_tool")
        endpoints["fold_seen_tools"]=endpoint(seen,"fold_seen_tools")
        endpoints["known_CIRA"]["role_definition"]="Global CIRA family taxonomy; includes held-out tool in LOTO. Use fold_seen_tools/fold_held_out_tool."
    return dict(overall=endpoint(attack,"overall"),by_family=families,endpoints=endpoints,
                benign_reference=dict(rows=nb,datasets=frame.loc[benign,"dataset"].value_counts().astype(int).to_dict(),false_positive_rate=fpr["estimate"],uncertainty=fpr),
                uncertainty_policy=dict(resampling_unit="connected session and identical 29-feature group",seed=int(seed),
                  bootstrap_repetitions=int(bootstrap_repetitions),confidence_level=float(confidence_level),limitations=[
                  "Conditional on one fitted model and this dataset; not training-seed uncertainty.",
                  "Unknown capture/client dependence remains.","Flow-weighted metrics retain augmentation multiplicity.",
                  "A CIRA benign reference does not measure target-dataset benign FPR.",
                  "Small cluster counts and degenerate intervals require caution."]))
per_family_research_metrics=research_metrics
