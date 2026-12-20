"""Small CIRA-development RF selection; external benchmarks never choose a model."""
from __future__ import annotations
from pathlib import Path
import json
import time
import gc
import joblib
import numpy as np
import pandas as pd
from .schema import FEATURE_COLUMNS, KNOWN_FAMILIES
from .preprocess import FlowPreprocessor
from .models.random_forest import RandomForestDetector
from .train import prepare_random_forest_training
from .protocols import make_cira_leave_one_tool_out, audit_split_dataframe
from .metrics import threshold_at_max_fpr
from .split_data import leakage_group_ids
from .research_io import checked_output, write_json, sha256, environment, code_manifest
from .research_metrics import research_metrics


def candidate_plan():
    plans = []
    regularization = [("leaf1", 1, None), ("leaf5_d20", 5, 20), ("leaf20_d12", 20, 12)]
    for sampling, prefix in [("balanced_downsample", "balanced"), ("weighted_all", "weighted")]:
        for suffix, leaf, depth in regularization:
            plans.append(dict(id=prefix+"_"+suffix, sampling=sampling, variant="baseline",
                              min_samples_leaf=leaf, max_depth=depth, max_features="sqrt", n_estimators=400))
    for sampling, prefix in [("balanced_downsample", "balanced"), ("weighted_all", "weighted")]:
        plans.append(dict(id=prefix+"_relative_leaf5_d20", sampling=sampling, variant="relative",
                          min_samples_leaf=5, max_depth=20, max_features="sqrt", n_estimators=400))
    return plans


def development_rows(frame):
    if "validation_role" not in frame:
        raise ValueError("Existing separate selection/calibration roles are required")
    chosen = frame["split"].eq("train") | (frame["split"].eq("validation") & frame["validation_role"].eq("selection"))
    dev = frame.loc[chosen].copy().reset_index(drop=True)
    if dev.empty or not dev["dataset"].eq("CIRA").all() or not dev["family"].isin(["normal", *KNOWN_FAMILIES]).all():
        raise ValueError("Development must contain only CIRA normal/known families; foreign/unseen rows forbidden")
    dev["outer_split"] = dev["split"]
    return dev


def make_inner_folds(dev, seed=42):
    if dev.empty or not dev["dataset"].eq("CIRA").all() or not dev["family"].isin(["normal", *KNOWN_FAMILIES]).all():
        raise ValueError("Inner folds require CIRA-only known development")
    original = dev.drop(columns=["validation_role"], errors="ignore").copy().reset_index(drop=True)
    # Conservative original-float32 equality links are frozen before training.
    # Only assignments from this shadow are used; original precision is retained.
    shadow = original.copy()
    shadow[FEATURE_COLUMNS] = shadow[FEATURE_COLUMNS].astype(np.float32)
    folds = {}
    for held in KNOWN_FAMILIES:
        assignment = make_cira_leave_one_tool_out(shadow, held, ratios={"train": .70, "validation": .15, "test": .15}, seed=seed)
        fold = original.copy()
        for name in ("split", "leakage_group", "held_out_family"):
            fold[name] = assignment[name].to_numpy()
        audit_split_dataframe(fold, mode="leave_one_tool_out", held_out_families=(held,))
        folds[held] = fold
    return folds


def select_candidate(rows, max_mean_fpr=.01):
    if not 0 <= max_mean_fpr < 1:
        raise ValueError("Invalid selection FPR budget")
    summaries = []
    for candidate_id in sorted({row["candidate_id"] for row in rows}):
        selected = [row for row in rows if row["candidate_id"] == candidate_id]
        complete = [row for row in selected if row.get("status", "complete") == "complete"]
        if len(complete) != 3 or {row["held_family"] for row in complete} != set(KNOWN_FAMILIES):
            continue
        recall = np.asarray([row["held_recall"] for row in complete], dtype=float)
        fpr = np.asarray([row["benign_fpr"] for row in complete], dtype=float)
        if not np.isfinite(np.r_[recall, fpr]).all() or ((np.r_[recall, fpr] < 0) | (np.r_[recall, fpr] > 1)).any():
            continue
        summaries.append(dict(candidate_id=candidate_id, worst_family_recall=float(recall.min()),
            macro_family_recall=float(recall.mean()), mean_benign_fpr=float(fpr.mean()), max_benign_fpr=float(fpr.max()),
            seconds=float(sum(row.get("seconds", 0) for row in complete)), eligible=bool(fpr.mean() <= max_mean_fpr)))
    if not summaries:
        raise ValueError("No candidate completed all three inner folds")
    eligible = [row for row in summaries if row["eligible"]]
    if eligible:
        winner = min(eligible, key=lambda row: (-row["worst_family_recall"], -row["macro_family_recall"], row["mean_benign_fpr"], row["candidate_id"]))
    else:
        winner = min(summaries, key=lambda row: (row["mean_benign_fpr"], -row["worst_family_recall"], -row["macro_family_recall"], row["candidate_id"]))
    return winner["candidate_id"], summaries, bool(eligible)


def paired_rate_delta(changes, groups, repetitions=500, seed=42):
    values, groups = np.asarray(changes, dtype=float), np.asarray(groups)
    if values.ndim != 1 or groups.ndim != 1 or len(values) != len(groups) or not np.isfinite(values).all() or not np.isin(values, [-1, 0, 1]).all() or pd.isna(groups).any():
        raise ValueError("Aligned signed binary-decision differences and groups required")
    if int(repetitions) != repetitions or repetitions < 0:
        raise ValueError("Nonnegative integer resample count required")
    codes, unique = pd.factorize(groups, sort=False)
    n = len(unique)
    out = dict(estimate=float(values.mean()) if len(values) else None, ci_lower=None, ci_upper=None,
               clusters=n, rows=len(values), repetitions=int(repetitions), method="paired connected-group bootstrap; selected minus baseline")
    if n < 2 or repetitions < 2:
        return out
    totals = np.bincount(codes, minlength=n)
    hits = np.bincount(codes, weights=values, minlength=n)
    rng = np.random.default_rng(seed)
    samples = np.empty(repetitions)
    batch = max(1, min(64, 2000000//n))
    for begin in range(0, repetitions, batch):
        end = min(begin+batch, repetitions)
        draw = rng.integers(0, n, size=(end-begin, n))
        samples[begin:end] = hits[draw].sum(axis=1)/totals[draw].sum(axis=1)
    out["ci_lower"], out["ci_upper"] = [float(v) for v in np.quantile(samples, [.025, .975])]
    return out


def _prepare(frame, candidate, seed, *, outer=False):
    train, weights, metadata = prepare_random_forest_training(frame.loc[frame["split"].eq("train")], seed, sampling=candidate["sampling"])
    processor = FlowPreprocessor(candidate["variant"], scale=False).fit(train)
    values = processor.transform(frame).to_numpy(dtype=np.float32)
    ids = pd.DataFrame(values).groupby(list(range(values.shape[1])), sort=False, dropna=False).ngroup()
    partition = frame["split"].astype(str).reset_index(drop=True)
    if outer and "validation_role" in frame:
        roles = frame["validation_role"].reset_index(drop=True)
        partition = partition.where(partition.ne("validation"), "validation_"+roles)
    crossings = pd.DataFrame({"vector": ids, "partition": partition}).groupby("vector").partition.nunique().gt(1).sum()
    if crossings:
        raise ValueError(f"{crossings} transformed float32 vectors cross partitions; no fitting allowed")
    audit = dict(dtype="float32", dimensions=values.shape[1], cross_partition_input_vectors=0)
    return train, weights, metadata, processor, values, audit


def _detector(candidate, seed):
    return RandomForestDetector(n_estimators=int(candidate["n_estimators"]), min_samples_leaf=int(candidate["min_samples_leaf"]),
        max_depth=candidate["max_depth"], max_features=candidate["max_features"], random_state=seed, n_jobs=1)


def _fit_inner(fold, held, candidate, seed, prepared):
    started = time.perf_counter()
    train, weights, metadata, processor, values, audit = prepared
    model = _detector(candidate, seed).fit(values[train.index], train["binary_label"].to_numpy(dtype=np.uint8), sample_weight=weights)
    cal_mask = fold["split"].eq("validation") & fold["binary_label"].eq(0)
    test_mask = fold["split"].eq("test") & (fold["binary_label"].eq(0) | fold["family"].eq(held))
    if not cal_mask.any() or not test_mask.any():
        raise ValueError("Inner calibration/evaluation empty")
    cal_scores = model.score_samples(values[cal_mask.to_numpy()])
    threshold = threshold_at_max_fpr(cal_scores, .01)
    score = model.score_samples(values[test_mask.to_numpy()])
    test = fold.loc[test_mask]
    pred = score > threshold
    benign = test["binary_label"].eq(0).to_numpy()
    attack = test["family"].eq(held).to_numpy()
    row = dict(candidate_id=candidate["id"], held_family=held, status="complete", held_recall=float(pred[attack].mean()),
        benign_fpr=float(pred[benign].mean()), attack_rows=int(attack.sum()), benign_rows=int(benign.sum()),
        false_positives=int(pred[benign].sum()), true_positives=int(pred[attack].sum()), threshold=threshold,
        calibration_benign_rows=int(cal_mask.sum()), calibration_fpr=float((cal_scores>threshold).mean()),
        training_rows=len(train), seconds=time.perf_counter()-started, training=metadata, representation_audit=audit)
    del model
    return row


def _comparison_table(baseline, selected):
    rows = []
    for source, report in (("baseline", baseline), ("selected", selected)):
        for scope, collection in (("endpoint", report["endpoints"]), ("family", report["by_family"])):
            for name, value in collection.items():
                if value["attack_rows"] == 0:
                    continue
                rows.append(dict(model=source, scope=scope, name=name, recall=value["recall"], benign_fpr=value["benign_fpr"],
                    attack_rows=value["attack_rows"], benign_rows=value["benign_rows"], tp=value["tp"], fn=value["fn"], fp=value["fp"], tn=value["tn"],
                    recall_ci_lower=value["recall_uncertainty"]["ci_lower"], recall_ci_upper=value["recall_uncertainty"]["ci_upper"], roc_auc=value["roc_auc"]))
    return pd.DataFrame(rows)


def run_study(output_dir, *, project_root=None):
    root = Path(project_root or Path(__file__).resolve().parents[2]).resolve()
    output = checked_output(output_dir, create=True)
    started = time.perf_counter()
    split = root / "results/research/preparation_flow_20261017/splits/supervised_baseline_splits.parquet"
    canonical = root / "data/processed/canonical_flows.parquet"
    baseline_dir = root / "results/main_canonical_20261018/shared_flow"
    baseline_artifact = baseline_dir / "models/random_forest.joblib"
    baseline_prediction = baseline_dir / "predictions/random_forest_test_predictions.parquet"
    inputs = [split, canonical, baseline_artifact, baseline_prediction]
    checksums = {str(p.relative_to(root)): sha256(p) for p in inputs}
    old_provenance = json.loads((root / "results/main_canonical_20261018/provenance.json").read_text())
    if old_provenance["inputs"][str(canonical)] != checksums[str(canonical.relative_to(root))]:
        raise ValueError("Canonical has changed since the frozen baseline")
    old_bundle = joblib.load(baseline_artifact)
    if old_bundle["split_sha256"] != checksums[str(split.relative_to(root))]:
        raise ValueError("Split changed since the frozen baseline")
    candidates = candidate_plan()
    plan = dict(candidates=candidates, seed=42, target_calibration_fpr=.01, selection_mean_validation_fpr_limit=.01,
        development="outer train + validation selection only; CIRA only",
        inner_folds="three leave-one-tool-out; connected session/raw32 groups; 70/15/15 remaining groups",
        selection="mean inner benign FPR <=1%; maximize worst held-family recall, then macro recall, then lower mean FPR, then ID",
        fallback="if no candidate meets validation constraint: minimum mean FPR, explicitly mark constraint_met=false",
        external_data_used_for_selection=False, outer_test_status="previously inspected benchmark; exploratory comparison, not a new blind test",
        final_training="original outer train only; original outer benign calibration untouched during selection",
        sensitivity_fpr_targets=[.01,.025,.05], candidate_models_saved=False, refitted_models_saved=1)
    write_json(output / "plan.json", plan)
    write_json(output / "provenance.json", dict(environment=environment(), code_sha256=code_manifest(), inputs=checksums))
    full = pd.read_parquet(split).reset_index(drop=True)
    audit_split_dataframe(full, mode="supervised")
    dev = development_rows(full)
    folds = make_inner_folds(dev)
    development_ids = set(dev["canonical_row_id"])
    reserved = full.loc[full["split"].eq("test") | (full["split"].eq("validation") & full["validation_role"].eq("calibration"))]
    if development_ids.intersection(reserved["canonical_row_id"]):
        raise ValueError("Reserved outer calibration/test entered development")
    memberships = []
    for held, fold in folds.items():
        membership = fold[["canonical_row_id", "split", "leakage_group"]].copy()
        membership["held_family"] = held
        memberships.append(membership)
    pd.concat(memberships).to_parquet(output / "inner_membership.parquet", index=False, compression="zstd")
    write_json(output / "development_audit.json", dict(rows=len(dev), families=dev["family"].value_counts().astype(int).to_dict(),
        reserved_outer_rows=len(reserved), development_reserved_overlap=0,
        folds={held:audit_split_dataframe(fold, mode="leave_one_tool_out", held_out_families=(held,)) for held,fold in folds.items()},
        benign_fold_note="Per-fold assignments frozen; benign evaluation rows may overlap across folds; no independence claim for their mean"))
    rows = []
    for held, fold in folds.items():
        cache = {}
        for candidate in candidates:
            print(f"FIT {held} {candidate['id']}", flush=True)
            begin = time.perf_counter()
            try:
                key = (candidate["sampling"], candidate["variant"])
                if key not in cache:
                    cache[key] = _prepare(fold, candidate, 42)
                row = _fit_inner(fold, held, candidate, 42, cache[key])
            except ValueError as exc:
                row = dict(candidate_id=candidate["id"], held_family=held, status="blocked", reason=str(exc), seconds=time.perf_counter()-begin)
            rows.append(row)
            write_json(output / "inner_details" / (held+"__"+candidate["id"]+".json"), row)
            pd.DataFrame([{key:value for key,value in item.items() if key not in {"training","representation_audit"}} for item in rows]).to_csv(output / "inner_metrics.csv", index=False)
            print(json.dumps({key:row.get(key) for key in ["candidate_id","held_family","status","held_recall","benign_fpr","seconds","reason"]}), flush=True)
        del cache
        gc.collect()
    winner, summaries, constraint_met = select_candidate(rows)
    selected = next(candidate for candidate in candidates if candidate["id"] == winner)
    write_json(output / "winner.json", dict(candidate=selected, constraint_met=constraint_met, summaries=summaries,
        external_data_used_for_selection=False, selection_completed_before_outer_scoring=True))
    pd.DataFrame(summaries).to_csv(output / "candidate_summary.csv", index=False)
    print(f"FROZEN WINNER {winner}; inner constraint met={constraint_met}", flush=True)
    del folds, dev
    gc.collect()
    # Only after winner.json is written, final calibration and external scoring run.
    train, weights, training_metadata, processor, values, representation = _prepare(full, selected, 42, outer=True)
    model = _detector(selected, 42).fit(values[train.index], train["binary_label"].to_numpy(dtype=np.uint8), sample_weight=weights)
    calibration = full["split"].eq("validation") & full["validation_role"].eq("calibration") & full["binary_label"].eq(0)
    cal_scores = model.score_samples(values[calibration.to_numpy()])
    thresholds = {f"fpr_{100*budget:g}_percent":threshold_at_max_fpr(cal_scores,budget) for budget in plan["sensitivity_fpr_targets"]}
    threshold = thresholds["fpr_1_percent"]
    bundle = dict(format_version=2, model_name="random_forest", experiment="supervised_baseline", feature_columns=FEATURE_COLUMNS,
        model=model, preprocessor=processor, representation_columns=processor.feature_columns_, preprocessing_variant=selected["variant"],
        representation_audit=representation, thresholds=thresholds, primary_threshold="fpr_1_percent", target_validation_fpr=.01,
        realized_validation_fpr=float((cal_scores>threshold).mean()), threshold_policy="strict >; reserved original benign calibration only",
        seed=42, train_rows_used=len(train), calibration_benign_rows=len(cal_scores), validation_roles_disjoint=True,
        model_config=dict(selected, training=training_metadata), split_sha256=checksums[str(split.relative_to(root))], split_file=str(split),
        environment=environment(), code_sha256=code_manifest(), selection_evidence=str((output / "winner.json").relative_to(root)))
    joblib.dump(bundle, output / "selected_random_forest.joblib", compress=3)
    test_mask = full["split"].eq("test")
    test = full.loc[test_mask].reset_index(drop=True)
    scores = model.score_samples(values[test_mask.to_numpy()])
    baseline_predictions = pd.read_parquet(baseline_prediction)
    np.testing.assert_array_equal(test["canonical_row_id"], baseline_predictions["canonical_row_id"])
    baseline_scores = baseline_predictions["anomaly_score"].to_numpy(float)
    baseline_threshold = float(old_bundle["thresholds"][old_bundle["primary_threshold"]])
    np.testing.assert_array_equal(baseline_predictions["predicted_binary_label"], (baseline_scores>baseline_threshold).astype("uint8"))
    groups = leakage_group_ids(test).to_numpy()
    kwargs = dict(bootstrap_repetitions=500,confidence_level=.95,seed=20261018,groups=groups)
    baseline_metrics = research_metrics(test,baseline_scores,baseline_threshold,**kwargs)
    selected_metrics = research_metrics(test,scores,threshold,**kwargs)
    write_json(output / "baseline_metrics.json", baseline_metrics)
    write_json(output / "selected_metrics.json", selected_metrics)
    _comparison_table(baseline_metrics,selected_metrics).to_csv(output / "comparison.csv",index=False)
    predictions = test[["canonical_row_id","family","dataset","binary_label","session_id"]].copy()
    predictions["baseline_score"], predictions["selected_score"] = baseline_scores,scores
    predictions["baseline_alert"] = (baseline_scores>baseline_threshold).astype("uint8")
    predictions["selected_alert"] = (scores>threshold).astype("uint8")
    predictions.to_parquet(output / "comparison_predictions.parquet",index=False,compression="zstd")
    sensitivity = {}
    for name,value in thresholds.items():
        report=research_metrics(test,scores,value,bootstrap_repetitions=0,groups=groups)
        sensitivity[name]=dict(threshold=value,calibration_fpr=float((cal_scores>value).mean()),benign_fpr=report["benign_reference"]["false_positive_rate"],
            recall_by_family={family:item["recall"] for family,item in report["by_family"].items() if item["attack_rows"]})
    write_json(output / "threshold_sensitivity.json", sensitivity)
    changes=predictions["selected_alert"].to_numpy(dtype=int)-predictions["baseline_alert"].to_numpy(dtype=int)
    deltas={}
    for name, mask in [("benign_fpr",test["binary_label"].eq(0)), *[(family,test["family"].eq(family)) for family in sorted(test.loc[test["binary_label"].eq(1),"family"].unique())]]:
        deltas[name]=paired_rate_delta(changes[mask.to_numpy()],groups[mask.to_numpy()])
    write_json(output / "paired_differences.json", deltas)
    # Actual reloaded model replay; a prediction-table copy is not a replay.
    reloaded=joblib.load(output / "selected_random_forest.joblib")
    indices=np.linspace(0,len(test)-1,257,dtype=int)
    replay=reloaded["model"].score_samples(reloaded["preprocessor"].transform(test.iloc[indices]).to_numpy(dtype=np.float32))
    np.testing.assert_allclose(replay,scores[indices],rtol=1e-7,atol=1e-9)
    unchanged={str(path.relative_to(root)):sha256(path)==checksums[str(path.relative_to(root))] for path in inputs}
    if not all(unchanged.values()):raise ValueError("An immutable input changed during the run")
    write_json(output / "verification.json",dict(status="PASS",input_hashes_unchanged=unchanged,replayed_scores=257,
        outer_test_rows=len(test),canonical_row_alignment=True,development_reserved_overlap=0,representation_audit=representation,
        no_external_model_selection=True,saved_detector_models=1,copied_dataset_bytes=0,downloaded_bytes=0))
    summary=dict(status="complete",winner=winner,selection_constraint_met=constraint_met,inner_fits_completed=sum(row["status"]=="complete" for row in rows),
        inner_fits_blocked=sum(row["status"]!="complete" for row in rows),final_fits=1,seconds=time.perf_counter()-started,
        baseline_benign_fpr=baseline_metrics["benign_reference"]["false_positive_rate"],selected_benign_fpr=selected_metrics["benign_reference"]["false_positive_rate"],
        new_output_bytes=sum(path.stat().st_size for path in output.rglob("*") if path.is_file()),copied_dataset_bytes=0)
    write_json(output / "execution_summary.json",summary)
    render_report(output,plan,summary,baseline_metrics,selected_metrics)
    print(json.dumps(summary),flush=True)
    return summary


def render_report(output,plan,summary,baseline,selected):
    def pct(value):return "—" if value is None else f"{100*value:.2f}%"
    lines=["# Улучшение RF на каноническом dataset", "", "Конфигурация выбрана по внутренним CIRA development folds; HKD не использовался для выбора.",
        f"Выбран {summary['winner']}. Внутренний FPR constraint выполнен: {summary['selection_constraint_met']}.",
        f"Выполнено {summary['inner_fits_completed']} inner fits + один final fit. Время {summary['seconds']:.1f} s. Новые файлы {summary['new_output_bytes']/1024**2:.2f} MiB.","",
        "| Семейство | Baseline recall | Selected recall | Attack rows |", "|---|---:|---:|---:|"]
    for family,item in selected["by_family"].items():
        if item["attack_rows"]:
            lines.append(f"| {family} | {pct(baseline['by_family'][family]['recall'])} | {pct(item['recall'])} | {item['attack_rows']} |")
    lines += ["",f"Benign test FPR: baseline {pct(summary['baseline_benign_fpr'])}; selected {pct(summary['selected_benign_fpr'])}. Оба порога калибруются на тех же 1445 benign validation rows при target 1%; test FPR не гарантируется calibration-ограничением.",
        "", "## Протокол", "", "Восемь заранее заданных вариантов: два покрытия train × три уровня регуляризации и два варианта с четырьмя относительными признаками. Во всех 400 trees, seed42, один поток.",
        "Development: только original train и validation-selection CIRA. Original validation-calibration и весь outer test исключены из выбора.",
        "Три внутренних LOTO folds: инструмент и все связанные session/raw32 groups целиком test-only. Оставшиеся группы делятся 70/15/15. Imputation только train; веса вычисляются после исключения инструмента.",
        "Каждый inner порог использует benign calibration с target FPR1%. Кандидаты с mean evaluation benign FPR<=1% ранжируются по минимальному recall трёх held tools, затем macro recall, затем меньшему FPR, затем ID. Если никто не проходит constraint, выбирается минимальный FPR с явным constraint_met=false.",
        "Benign rows могут повторяться между inner folds; среднее FPR описательное, не независимая binomial-оценка. Выбор winner.json сохранён до final calibration и внешнего scoring.",
        "Final модель обучена только на original train; внешние DNSTT/Zloader и другие HKD attacks не добавлялись в train. Старый baseline не менялся.",
        "", "## Как оценивать", "", "candidate_summary.csv и inner_metrics.csv показывают основания выбора. comparison.csv содержит counts, recall и benign FPR; selected_metrics.json — conditional group-bootstrap 95% CI. paired_differences.json показывает selected-minus-baseline с парными group-bootstrap CI.",
        "Положительный delta recall желателен; положительный delta benign_fpr означает больше ложных тревог. Вырожденный CI не означает нулевой population uncertainty.",
        "threshold_sensitivity.json содержит заранее заданные calibration budgets1/2.5/5%; это диагностический компромисс, не выбор по test. Scores RF не являются откалиброванной вероятностью атаки.",
        "", "## Ограничения", "", "Outer benchmark уже просмотрен ранее: это исследовательское сравнение, не новый слепой test. Проектирование вариантов после просмотра ошибок также ограничивает независимость итоговой оценки.",
        "HKD simultaneously changes family and dataset; benign reference остаётся CIRA, target-HKD FPR неизвестен. Session/raw32 groups не доказывают независимость captures, augmentation multiplicity сохраняется.",
        "Результат внутреннего выбора не гарантирует улучшение на внешних атаках. Если метрика ухудшилась, это фиксируется; выбирать другого кандидата по HKD после этого нельзя.",
        "", "## Воспроизведение", "", "```bash", "cd /Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project",
        "bash scripts/python_replication.sh scripts/26_improve_canonical_rf.py --output-dir results/rf_improvement_repeat_01", "```", "",
        "Входы: существующие canonical/supervised split, frozen main RF и его predictions. Dataset copies/downloads отсутствуют; сохраняется только final модель, compact row memberships, metrics и predictions.",
        "Ориентир: 5–20 минут CPU, 1–3 GB RAM, десятки MB диска; фактические время/объём выше в отчёте. Для повторения нужен новый output-dir.",
        "Изменены RF wrapper/train wiring и добавлен preprocessing relative; default старых команд сохраняется. Точные source hashes — provenance.json и model bundle; immutable input hashes/replay — verification.json."]
    (output/"REPORT_RU.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
