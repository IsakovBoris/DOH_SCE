#!/usr/bin/env python3
"""Run the main canonical known/unseen study using existing read-only splits.

No downloads or full data copies. Fitted models and scores go to a new directory.
"""
from pathlib import Path
import argparse
import json
import sys
import time
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd
import yaml
from doh_detection.research_io import write_json, sha256
from doh_detection.research_runs import new_run, _run_models
from doh_detection.schema import FEATURE_COLUMNS


def validate_canonical_reference(path, canonical):
    frame = pd.read_parquet(path)
    ids = frame["canonical_row_id"]
    if ids.isna().any() or ids.duplicated().any() or not ids.between(0, len(canonical)-1).all():
        raise ValueError("Split must identify unique existing canonical rows")
    expected = canonical.iloc[ids.to_numpy(dtype=int)].reset_index(drop=True)
    pd.testing.assert_frame_equal(frame[list(canonical)].reset_index(drop=True), expected,
                                  check_dtype=False, check_names=False, check_exact=True)
    return dict(path=str(path.relative_to(ROOT)), sha256=sha256(path), rows=len(frame),
                exact_canonical_feature_and_annotation_match=True,
                counts=frame.groupby(["split", "dataset", "family"], observed=True).size().rename("rows").reset_index().to_dict("records"))


def endpoint_row(experiment, model, name, value):
    ci = value["recall_uncertainty"]
    return dict(experiment=experiment, model=model, endpoint=name,
                attack_rows=value["attack_rows"], benign_rows=value["benign_rows"],
                recall=value["recall"], recall_ci_low=ci["ci_lower"], recall_ci_high=ci["ci_upper"],
                benign_fpr=value["benign_fpr"], f1=value["f1"], roc_auc=value["roc_auc"],
                tp=value["tp"], fn=value["fn"], fp=value["fp"], tn=value["tn"],
                attack_clusters=value["attack_clusters"], benign_clusters=value["benign_clusters"])


def render_report(output, rows, seconds, size):
    def percent(value):
        return "—" if pd.isna(value) else f"{100*value:.2f}%"
    lines = ["# Основной эксперимент на canonical29", "",
             "Новые модели обучены на существующих канонических данных; исходные данные и разбиения не копировались.",
             "Random Forest использует normal + известные CIRA attacks; AE/IF обучаются только на normal.",
             "Пороги зафиксированы по отдельным benign calibration-группам при empirical FPR <=1%.", "",
             "| Эксперимент | Модель | Endpoint | Recall | Benign FPR | Attack / benign rows |",
             "|---|---|---|---:|---:|---:|"]
    for row in rows:
        if row["endpoint"].startswith("family:"):
            continue
        lines.append(f"| {row['experiment']} | {row['model']} | {row['endpoint']} | {percent(row['recall'])} | {percent(row['benign_fpr'])} | {row['attack_rows']} / {row['benign_rows']} |")
    lines += ["", "Семейства, TP/FN/FP/TN, cluster counts и conditional 95% bootstrap CI: `metrics_table.csv` и исходные `metrics/*_research_metrics.json`.",
              "Этапы known CIRA → unseen tunnels → DGA используют один замороженный model/threshold; добавление test attacks не переобучает модель.",
              "CIRA leave-one-tool-out отдельно исключает целый инструмент из train/validation; так смена attack tool проверяется внутри CIRA.",
              "", "## Ограничения интерпретации", "",
              "Исторический test уже исследовался: это development experiment, а не новый независимый final holdout.",
              "HKD unknown attacks одновременно меняют семейство и dataset; benign reference остаётся CIRA. Target-HKD benign FPR неизвестен.",
              "Bootstrap учитывает известные session/duplicate groups, сохраняет flow multiplicity и условен на одной fitted модели; независимость captures не доказана.",
              "Признаки — канонические 29, а не NFStream16 статьи. Основной temporal/multi-flow эксперимент здесь не заявляется.",
              "", "## Ресурсы и воспроизведение", "",
              f"Измеренное время запуска: {seconds:.1f} s. Новые результаты: {size/1024**2:.2f} MiB без учёта этого отчёта.",
              "Existing split folders подключены символьными ссылками внутри проекта; source paths и SHA256 записаны в provenance/canonical_identity.json.",
              "Сохраняйте исходные referenced split folders вместе с проектом; это зависимости воспроизведения.",
              "", "```bash", "cd /Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project",
              "bash scripts/python_replication.sh scripts/25_run_canonical_experiment.py --output-dir results/main_canonical_repeat_01", "```", "",
              "Команда использует canonical_flows.parquet, существующие preparation_flow/preparation_loto splits и configs/research.yaml.",
              "Результат — новые модели, predictions, metrics и отчёт в новом output-dir. Ориентир: несколько минут CPU, 1–3 GB RAM, десятки MB диска; данные не скачиваются.",
              "Повторное использование существующего output-dir запрещено. Старые результаты не изменяются."]
    (output / "REPORT_RU.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/research.yaml")
    parser.add_argument("--skip-loto", action="store_true")
    args = parser.parse_args()
    config_path = args.config.resolve()
    if not config_path.is_relative_to(ROOT):
        raise ValueError("Config must stay inside selected project")
    config = yaml.safe_load(config_path.read_text())
    shared = ROOT / "results/research/preparation_flow_20261017/splits"
    experiments = [("shared_flow", shared, ["random_forest", "autoencoder", "isolation_forest"])]
    if not args.skip_loto:
        experiments += [("held_out_"+family, ROOT / "results/research/preparation_loto_20261017" / ("held_out_"+family) / "splits", ["random_forest"])
                        for family in ("dns2tcp", "dnscat2", "iodine")]
    canonical_path = ROOT / "data/processed/canonical_flows.parquet"
    inputs = [canonical_path, config_path]
    inputs += [folder / name for _, folder, _ in experiments for name in ("supervised_baseline_splits.parquet", "anomaly_detection_splits.parquet")]
    started = time.perf_counter()
    output = new_run(args.output_dir, config, inputs)
    write_json(output / "plan.json", dict(primary_model="random_forest", primary_features=FEATURE_COLUMNS,
        training_known_attacks=["dns2tcp", "dnscat2", "iodine"], unknown_tunnels=["dnstt", "tcp-over-dns", "tuns"],
        unknown_dga=["PadCrypt", "Sisron", "Tinba", "Zloader"], seed=config.get("seed",42),
        configuration_selection="existing frozen config; no new test-driven hyperparameter search",
        storage="reference existing split directories; no copied Parquet or downloads"))
    canonical = pd.read_parquet(canonical_path)
    audits = [validate_canonical_reference(path, canonical) for path in inputs[2:]]
    write_json(output / "canonical_identity.json", audits)
    del canonical
    rows, stages = [], {}
    for name, folder, models in experiments:
        print(f"START {name}: {', '.join(models)}", flush=True)
        target = output / name
        target.mkdir()
        (target / "splits").symlink_to(folder, target_is_directory=True)
        _run_models(target, config, models)
        for model in models:
            report = json.loads((target / "metrics" / (model+"_research_metrics.json")).read_text())
            endpoints = ["known_CIRA", "unseen_tunnel_tools", "DGA"] if name == "shared_flow" else ["fold_seen_tools", "fold_held_out_tool"]
            for endpoint in endpoints:
                rows.append(endpoint_row(name, model, endpoint, report["endpoints"][endpoint]))
            for family, value in report["by_family"].items():
                if family != "normal":
                    rows.append(endpoint_row(name, model, "family:"+family, value))
            if name == "shared_flow":
                stages[model] = {endpoint: report["endpoints"][endpoint] for endpoint in endpoints}
        pd.DataFrame(rows).to_csv(output / "metrics_table.csv", index=False)
        print(f"DONE {name}", flush=True)
    write_json(output / "staged_evaluation.json", dict(policy="frozen model/threshold; new attacks are evaluation-only, no retraining", endpoints=stages))
    elapsed = time.perf_counter()-started
    size = sum(p.stat().st_size for p in output.rglob("*") if p.is_file() and not any(parent.is_symlink() for parent in p.parents))
    write_json(output / "execution_summary.json", dict(status="complete", fresh_detector_fits=8 if not args.skip_loto else 5,
        seconds=elapsed, new_output_bytes=size, copied_dataset_bytes=0, downloaded_bytes=0, experiments=[name for name,_,_ in experiments]))
    render_report(output, rows, elapsed, size)
    print(f"COMPLETE {output}; {elapsed:.1f}s; {size/1024**2:.2f} MiB new files", flush=True)


if __name__ == "__main__":
    main()
