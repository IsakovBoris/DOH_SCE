"""Future temporal model adapters. No CLI invokes training on research data.

Both preparation and fit re-check the evidence gate. Synthetic unit tests exercise
this implementation; it has not been used for the primary multi-flow experiment.
"""
from __future__ import annotations
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from .temporal import prepare_temporal_windows,fit_window_preprocessor
from .metrics import threshold_at_max_fpr

def fit_window_detector(records,manifest,*,project_root,kind="behavior",model_name="isolation_forest",
                        window_seconds=30.,target_fpr=.01,seed=42,n_estimators=300):
    windows,audit=prepare_temporal_windows(records,manifest,project_root=project_root,window_seconds=window_seconds)
    train=windows.loc[windows["split"].eq("train")].copy()
    if model_name=="isolation_forest":
        train=train.loc[train["binary_label"].astype(int).eq(0)]
    elif model_name!="random_forest":
        raise ValueError("Window model must be isolation_forest or random_forest")
    calibration=windows.loc[windows["split"].eq("validation") & windows["binary_label"].astype(int).eq(0)]
    if train.empty or calibration.empty:
        raise ValueError("Nonempty training and independent benign calibration windows required")
    processor,features=fit_window_preprocessor(train,manifest=manifest,records=records,project_root=project_root,kind=kind)
    x=processor.transform(train[features])
    if model_name=="isolation_forest":
        model=IsolationForest(n_estimators=n_estimators,random_state=seed,n_jobs=1).fit(x)
    else:
        labels=train["binary_label"].astype(int).to_numpy()
        if set(np.unique(labels))!={0,1}:raise ValueError("Window RF needs both training classes")
        model=RandomForestClassifier(n_estimators=n_estimators,random_state=seed,n_jobs=1,class_weight="balanced").fit(x,labels)
    cal_x=processor.transform(calibration[features])
    scores=-model.score_samples(cal_x) if model_name=="isolation_forest" else model.predict_proba(cal_x)[:,list(model.classes_).index(1)]
    threshold=threshold_at_max_fpr(scores,target_fpr)
    return {"format":"temporal-preparation-v1","model_name":model_name,"model":model,"preprocessor":processor,
            "features":features,"kind":kind,"threshold":threshold,"target_fpr":target_fpr,
            "train_windows":len(train),"benign_calibration_windows":len(calibration),
            "window_seconds":window_seconds,"gate":audit,"seed":seed,
            "evaluation_status":"not evaluated; main multi-flow experiment remains a separate gated task"},windows

def score_window_detector(windows,bundle):
    """Frozen train-fitted model; metadata and labels never enter model inputs."""
    x=bundle["preprocessor"].transform(windows[bundle["features"]])
    model=bundle["model"]
    scores=-model.score_samples(x) if bundle["model_name"]=="isolation_forest" else model.predict_proba(x)[:,list(model.classes_).index(1)]
    if not np.isfinite(scores).all():raise ValueError("Nonfinite temporal scores")
    result=windows.copy();result["anomaly_score"]=scores
    result["predicted_binary_label"]=(scores>bundle["threshold"]).astype("uint8")
    return result
