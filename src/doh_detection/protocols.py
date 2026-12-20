"""Strict split audits and CIRA-only leave-one-tool-out protocols."""
from __future__ import annotations
from collections.abc import Mapping
import numpy as np
import pandas as pd
from .schema import FEATURE_COLUMNS,LABEL_COLUMN,SPLIT_COLUMN,KNOWN_FAMILIES,UNSEEN_FAMILIES
from .split_data import leakage_group_ids,feature_group_ids

def audit_split_dataframe(frame,*,mode=None,held_out_families=(),strict=True,require_all_splits=True,provenance_group_columns=()):
    """Audit inputs without fitting or mutating; conflicting vectors are reported."""
    errors,notes=[],[]
    required=[*FEATURE_COLUMNS,LABEL_COLUMN,"family","dataset","session_id",SPLIT_COLUMN]
    missing=[c for c in required if c not in frame]
    report=dict(rows=int(len(frame)),mode=mode,errors=errors,notes=notes)
    if missing:
        errors.append(f"Missing required columns: {missing}");report["valid"]=False
        if strict:raise ValueError("; ".join(errors))
        return report
    if frame.empty:errors.append("Split dataframe is empty")
    if frame[["family","dataset","session_id",SPLIT_COLUMN]].isna().any().any():errors.append("Required annotations contain missing values")
    if not frame[LABEL_COLUMN].isin([0,1]).all():errors.append("Labels must be 0/1 without missing values")
    if not frame.loc[frame.family.eq("normal"),LABEL_COLUMN].eq(0).all() or not frame.loc[frame.family.ne("normal"),LABEL_COLUMN].eq(1).all():
        errors.append("normal must be benign and attack families malicious")
    allowed={"train","validation","test","rate_validation"}
    if not frame[SPLIT_COLUMN].isin(allowed).all():errors.append("Unsupported split labels")
    counts=frame[SPLIT_COLUMN].value_counts().astype(int).to_dict();report["split_rows"]=counts
    if require_all_splits:
        for name in ["train","validation","test"]:
            if not counts.get(name):errors.append(f"Required split {name} is empty")
            if not ((frame[SPLIT_COLUMN]==name)&frame[LABEL_COLUMN].eq(0)).any():errors.append(f"Required split {name} has no benign reference")
    numeric=frame[FEATURE_COLUMNS].apply(pd.to_numeric,errors="coerce")
    bad_numeric=numeric.isna()&frame[FEATURE_COLUMNS].notna()
    if bad_numeric.any().any():errors.append("Model features contain nonnumeric values")
    infinite=int(np.isinf(numeric.to_numpy(dtype=float)).sum())
    report.update(missing_feature_cells=int(numeric.isna().sum().sum()),infinite_feature_cells=infinite)
    if infinite:errors.append("Model features contain infinities")
    if numeric.Duration.lt(0).any():errors.append("Negative flow Duration")
    train=numeric.loc[frame[SPLIT_COLUMN].eq("train")]
    if not train.empty and train.isna().all().any():errors.append("At least one model feature is entirely missing in train")
    negative_rates=int(numeric[["FlowSentRate","FlowReceivedRate"]].lt(0).sum().sum())
    report["negative_rate_cells"]=negative_rates
    if negative_rates:notes.append("Negative rates require an explicit sentinel policy in transformed variants.")
    if not frame.session_id.isna().any() and not bad_numeric.any().any():
        features,groups=feature_group_ids(frame),leakage_group_ids(frame)
        work=pd.DataFrame({"feature":features.to_numpy(),"group":groups.to_numpy(),"session":frame.session_id.to_numpy(),
                           "split":frame[SPLIT_COLUMN].to_numpy(),"label":frame[LABEL_COLUMN].to_numpy(),"family":frame.family.to_numpy()})
        for col in ["feature","session","group"]:
            crossing=int(work.groupby(col,dropna=False).split.nunique().gt(1).sum())
            conflicts=int(work.groupby(col,dropna=False).label.nunique().gt(1).sum())
            report[col+"_groups_crossing_splits"]=crossing;report[col+"_groups_with_conflicting_labels"]=conflicts
            report["unique_"+col+"_groups"]=int(work[col].nunique())
            if crossing:errors.append(f"{crossing} {col} groups cross splits")
            if conflicts:notes.append(f"{conflicts} {col} groups contain both labels; groups must stay together.")
        family_conflicts=int(work.groupby("family").label.nunique().gt(1).sum())
        report["families_with_conflicting_labels"]=family_conflicts
        if family_conflicts:errors.append("A family has conflicting binary labels")
    automatic = tuple(c for c in ("source_record_id", "augmentation_origin_id", "origin_group", "independent_capture_id", "capture_id") if c in frame)
    provenance_group_columns = tuple(dict.fromkeys((*provenance_group_columns, *automatic)))
    provenance={}
    for column in provenance_group_columns:
        if column not in frame:
            errors.append(f"Requested provenance column missing: {column}");continue
        selected=frame.loc[frame[column].notna(),[column,SPLIT_COLUMN]]
        cross=int(selected.groupby(column)[SPLIT_COLUMN].nunique().gt(1).sum())
        provenance[column]=dict(crossing_splits=cross,rows_with_id=int(len(selected)))
        if cross:errors.append(f"Known augmentation/provenance groups cross splits: {column}")
    report["provenance_checks"]=provenance
    if not provenance_group_columns:notes.append("No external augmentation lineage IDs supplied; exact-vector/session audit cannot prove all augmentation links.")
    if not frame.loc[frame[SPLIT_COLUMN].eq("rate_validation"),LABEL_COLUMN].eq(0).all():
        errors.append("rate_validation must contain benign rows only")
    if "attack_status" in frame:
        expected = np.where(frame.family.eq("normal"), "benign", np.where(frame.family.isin(KNOWN_FAMILIES), "known", "unseen"))
        if not np.array_equal(frame.attack_status.astype(str).to_numpy(), expected):
            errors.append("attack_status disagrees with canonical family roles")
    development=frame[SPLIT_COLUMN].isin(["train","validation"])
    if mode in {"anomaly","anomaly_detection"} and not frame.loc[development,LABEL_COLUMN].eq(0).all():errors.append("Anomaly train/validation must be benign only")
    if mode in {"supervised","supervised_baseline","leave_one_tool_out"}:
        forbidden=frame.family.isin(UNSEEN_FAMILIES)|frame.dataset.ne("CIRA")
        if (forbidden&development).any():errors.append("Foreign/unseen attacks entered supervised development")
    held=frame.family.isin(tuple(held_out_families))
    if (held&frame[SPLIT_COLUMN].ne("test")).any():errors.append("Held-out family appears outside test")
    if "validation_role" in frame:
        validation=frame.loc[frame[SPLIT_COLUMN].eq("validation")]
        if not validation.validation_role.isin(["selection","calibration"]).all():errors.append("Every validation row needs selection/calibration role")
        if not validation.empty and "groups" in locals():
            roles=pd.DataFrame({"group":groups.to_numpy(),"role":frame.validation_role.to_numpy(),"split":frame[SPLIT_COLUMN].to_numpy()})
            if roles.loc[roles.split.eq("validation")].groupby("group").role.nunique().gt(1).any():errors.append("A leakage group crosses validation selection/calibration roles")
    report["valid"]=not errors
    if strict and errors:raise ValueError("Split audit failed: "+"; ".join(errors))
    return report

def make_cira_leave_one_tool_out(frame,held_out_family,*,ratios:Mapping[str,float],seed=42):
    """Hold a complete CIRA tool and all linked groups in test; reject foreign rows."""
    if "dataset" not in frame or not frame.dataset.eq("CIRA").all():raise ValueError("LOTO requires CIRA-only input; filter foreign datasets explicitly")
    if held_out_family not in KNOWN_FAMILIES:raise ValueError(f"Unsupported CIRA held-out tool: {held_out_family}")
    labels=frame[LABEL_COLUMN]
    if not labels.isin([0,1]).all():raise ValueError("Binary labels required")
    present=set(frame.loc[labels.eq(1),"family"])
    if present!=set(KNOWN_FAMILIES):raise ValueError(f"LOTO requires the three known CIRA tools; found {sorted(present)}")
    names=["train","validation","test"]
    if set(ratios)!=set(names):raise ValueError("ratios must define train, validation, test")
    proportions=np.asarray([ratios[n] for n in names],dtype=float)
    if not np.isfinite(proportions).all() or (proportions<=0).any() or not np.isclose(proportions.sum(),1):raise ValueError("Positive finite split ratios summing to one required")
    result=frame.copy().reset_index(drop=True);groups=leakage_group_ids(result)
    held_groups=set(groups.loc[result.family.eq(held_out_family)]);fixed=groups.isin(held_groups)
    assignment={int(g):"test" for g in held_groups}
    info=result.assign(_group=groups.to_numpy()).loc[~fixed.to_numpy()]
    signatures=info.groupby("_group").family.agg(lambda v:"|".join(sorted(set(v))))
    sizes=info.groupby("_group").size();rng=np.random.default_rng(seed)
    for signature in sorted(signatures.unique()):
        ids=rng.permutation(signatures.index[signatures.eq(signature)].to_numpy())
        targets=proportions*int(sizes.loc[ids].sum());assigned=np.zeros(3,dtype=float)
        for position,gid in enumerate(ids):
            which=position if position<3 and len(ids)>=3 else int(np.argmax(targets-assigned))
            assignment[int(gid)]=names[which];assigned[which]+=int(sizes.loc[gid])
    result[SPLIT_COLUMN]=groups.map(assignment).to_numpy()
    result["leakage_group"]=groups.to_numpy();result["held_out_family"]=str(held_out_family)
    audit_split_dataframe(result,mode="leave_one_tool_out",held_out_families=(held_out_family,))
    for family in sorted(present-{held_out_family}):
        for name in ["train","validation"]:
            if not ((result.family==family)&result[SPLIT_COLUMN].eq(name)).any():raise ValueError(f"Insufficient independent groups for {family} in {name}")
    return result

def cira_leave_one_tool_out_folds(frame,*,ratios,seed=42):
    for family in KNOWN_FAMILIES:
        yield family,make_cira_leave_one_tool_out(frame,family,ratios=ratios,seed=seed)
