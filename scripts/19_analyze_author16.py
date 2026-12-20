#!/usr/bin/env python3
"""Verify saved author16 artifacts, plot results, and write an independent report."""
from pathlib import Path
import argparse, json, sys, hashlib, time, zipfile
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from doh_detection.author16 import (FEATURES,load_archive,attack_score_index,
                                    AuthorPreprocessor,oracle_f1_threshold)
from doh_detection.models.paper_autoencoder import TensorflowAutoencoder
from doh_detection.research_io import checked_output,write_json,sha256
from doh_detection.metrics import threshold_at_max_fpr

def read_csv(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)
p=argparse.ArgumentParser()
p.add_argument("--study",type=Path,required=True)
p.add_argument("--report",type=Path,required=True)
a=p.parse_args()
study=checked_output(a.study);report=checked_output(a.report)
analysis=checked_output(report/"analysis",create=True)
metrics=read_csv(study/"metrics.csv")
runs=read_csv(study/"runs.csv")
pairs=read_csv(study/"pair_summary.csv")
summary=read_csv(study/"subset_summary.csv")
execution=json.loads((study/"execution_summary.json").read_text())
assert execution["fits"]==92 and len(runs)==92
assert execution["primary_overlap_runs"]==0
assert set(runs.epochs)=={30}
assert set(runs.train_rows)=={1880} and set(runs.test_rows)=={470} and set(runs.calibration_rows)=={470}
base=metrics[(metrics.protocol=="unique16")&(metrics.variant=="baseline")]
main=base[(base.evaluation=="paper_prevalence")&(base.operating_point=="calibration_fpr_1pct")]
full=base[(base.evaluation=="full_flows")&(base.operating_point=="calibration_fpr_1pct")]
assert len(main)==120 and main.provider.nunique()==4 and main.seed.nunique()==3
tables=load_archive(ROOT/"data/external/monroy_arxiv2310_v6/author_dataset_v6.zip")
replay=[];residuals=[]
for provider in ["AdGuard","Cloudflare","Google","Quad9"]:
    run_id=f"unique16_{provider}_s42_f0_baseline"
    folder=study/run_id
    model=TensorflowAutoencoder.load(folder/"model")
    prep=joblib.load(folder/"preprocessor.joblib")
    assert model.input_dim_==16
    membership=read_csv(study/f"membership_unique16_{provider}_42.csv")
    normal=tables[provider]
    saved=np.load(folder/"scores.npz",allow_pickle=False)
    for role,score_key in [("train","train"),("test","benign_test"),("calibration","calibration")]:
        rows=membership[(membership.fold==0)&(membership.role==role)].row_id
        part=normal.set_index("row_id").loc[rows].reset_index()
        values=prep.transform(part);actual=model.score_samples(values);expected=saved[score_key]
        np.testing.assert_allclose(actual,expected,rtol=2e-5,atol=1e-10)
        replay.append(dict(run_id=run_id,role=role,rows=len(actual),
                           max_score_error=float(np.max(np.abs(actual-expected)))))
        if role=="train":
            fit=AuthorPreprocessor().fit(part)
            np.testing.assert_array_equal(prep.imputer_.statistics_,fit.imputer_.statistics_)
            np.testing.assert_array_equal(prep.scaler_.data_min_,fit.scaler_.data_min_)
            np.testing.assert_array_equal(prep.scaler_.data_max_,fit.scaler_.data_max_)
    cal=saved["calibration"];threshold=threshold_at_max_fpr(cal,.01)
    fitmetrics=read_csv(folder/"metrics.csv")
    for mode in ["DGA_MC","DGA_SC"]:
        frame=tables[mode];unique,indices=attack_score_index(frame)
        values=prep.transform(unique)
        actual=model.score_samples(values);expected=saved[mode]
        np.testing.assert_allclose(actual,expected,rtol=2e-5,atol=1e-10)
        raw=actual[indices]
        record=fitmetrics[(fitmetrics.attack_mode==mode)&(fitmetrics.evaluation=="full_flows")&
                          (fitmetrics.operating_point=="calibration_fpr_1pct")].iloc[0]
        assert int((raw>threshold).sum())==int(record.tp)
        assert int((saved["benign_test"]>threshold).sum())==int(record.fp)
        replay.append(dict(run_id=run_id,role=mode,rows=len(raw),unique_rows=len(unique),
                           max_score_error=float(np.max(np.abs(actual-expected)))))
        square=(model.reconstruct(values).astype(float)-values.astype(float))**2
        weights=np.bincount(indices,minlength=len(unique))
        totals=np.average(square,axis=0,weights=weights)
        total=float(totals.sum())
        for feature,value in zip(FEATURES,totals):
            residuals.append(dict(provider=provider,attack_mode=mode,feature=feature,
                                  mean_squared_residual=float(value),
                                  share_of_total=float(value/total) if total else 0.))
pd.DataFrame(replay).to_csv(analysis/"artifact_replay.csv",index=False)
pd.DataFrame(residuals).to_csv(analysis/"feature_residuals.csv",index=False)
# Test/calibration membership and training-input proofs for all runs.
for entry in runs.itertuples():
    audit=json.loads((study/entry.run_id/"audit.json").read_text())
    assert audit["fit_monitored_only_training_rows"] and audit["checkpoint"]=="last"
    assert audit["input_overlap"]["train_calibration"]==audit["input_overlap"]["test_calibration"]==0
    if entry.protocol=="unique16":assert audit["input_overlap"]["train_test"]==0
    assert not any(audit["attack_benign_overlap"].values())
for path in study.glob("membership_*.csv"):
    member=read_csv(path)
    test=member[member.role=="test"]
    assert len(test)==2350 and test.row_id.nunique()==2350
    assert (test.groupby("fold").size()==470).all()
    for fold in range(5):
        piece=member[member.fold==fold]
        groups={role:set(piece[piece.role==role].group16) for role in ["train","test","calibration"]}
        assert not(groups["calibration"]&groups["train"] or groups["calibration"]&groups["test"])
        if "unique16" in path.name:assert not groups["train"]&groups["test"]
# Unweighted exact-float64 attack groups, distinct from conservative raw32 groups.
exact_records=[]
for entry in runs[(runs.protocol=="unique16")&(runs.variant=="baseline")].itertuples():
    with np.load(study/entry.run_id/"scores.npz",allow_pickle=False) as saved:
        threshold=threshold_at_max_fpr(saved["calibration"],.01)
        for mode in ["DGA_SC","DGA_MC"]:
            exact_records.append(dict(provider=entry.provider,seed=entry.seed,fold=entry.fold,
                                      attack_mode=mode,unique_exact_rows=len(saved[mode]),
                                      recall=float(np.mean(saved[mode]>threshold))))
exact=pd.DataFrame(exact_records)
exact.to_csv(analysis/"exact_unique_recall.csv",index=False)

# Conditional mean contrasts: fixed seed/fold; no best candidate selected.
sens=metrics[(metrics.protocol=="unique16")&(metrics.seed==42)&(metrics.fold==0)&
             (metrics.evaluation=="paper_prevalence")&(metrics.operating_point=="calibration_fpr_1pct")]
sens.groupby(["variant","attack_mode"])[["recall","benign_fpr","f1","roc_auc"]].mean().to_csv(analysis/"sensitivity_summary.csv")
provider_rows=[]
for (provider,mode),part in main.groupby(["provider","attack_mode"]):
    coverage=full[(full.provider==provider)&(full.attack_mode==mode)]
    provider_rows.append(dict(provider=provider,attack_mode=mode,evaluations=len(part),
         recall_sample=float(part.recall.mean()),recall_all=float(coverage.recall.mean()),
         fpr=float(part.benign_fpr.mean()),
         fpr_original_multiplicity=float(part.benign_fpr_original_multiplicity.mean()),
         f1=float(part.f1.mean()),auc=float(part.roc_auc.mean()),
         recall_min=float(coverage.recall.min()),recall_max=float(coverage.recall.max()),
         fpr_min=float(part.benign_fpr.min()),fpr_max=float(part.benign_fpr.max())))
provider_table=pd.DataFrame(provider_rows)
provider_table.to_csv(analysis/"main_provider_table.csv",index=False)
plt.rcParams.update({"font.size":10,"figure.dpi":150,"savefig.dpi":180})
fig,axes=plt.subplots(1,3,figsize=(13,4),constrained_layout=True)
providers=["AdGuard","Cloudflare","Google","Quad9"];x=np.arange(4)
for j,mode in enumerate(["DGA_SC","DGA_MC"]):
    rows=provider_table.set_index(["provider","attack_mode"]).loc[[(q,mode) for q in providers]]
    for ax,key,title in [(axes[0],"recall_all","Recall, all author attack flows"),
                          (axes[1],"f1","F1, 201 attack + 470 benign"),
                          (axes[2],"auc","ROC-AUC, 201 attack + 470 benign")]:
        metric = "recall" if key=="recall_all" else ("roc_auc" if key=="auc" else "f1")
        reference = full if key=="recall_all" else main
        bounds = reference[reference.attack_mode==mode].groupby("provider")[metric].agg(["min","max"]).loc[providers]
        error = np.vstack([rows[key].to_numpy()-bounds["min"].to_numpy(),
                           bounds["max"].to_numpy()-rows[key].to_numpy()])
        ax.errorbar(x+(j-.5)*.15,rows[key],yerr=error,fmt="o",capsize=3,
                    label=mode,color=["#2574a9","#d37b20"][j])
        lower=float(reference[metric].min())
        ax.set_title(title);ax.set_xticks(x,providers,rotation=20)
        ax.set_ylim(max(0,lower-.006),1.001)
        ax.grid(axis="y",alpha=.2);ax.set_axisbelow(True)
axes[0].legend()
fig.suptitle("Author16 subset: independent benign calibration at 1% FPR; mean and min/max across 15 folds/seeds (spread, not CI)")
fig.savefig(analysis/"provider_results_points.png");plt.close(fig)
# Mean ROC curves describe this fixed dataset, shaded range is fold/seed spread.
fig,axes=plt.subplots(1,2,figsize=(10,4),constrained_layout=True)
grid=np.linspace(0,1,1001)
for ax,mode in zip(axes,["DGA_SC","DGA_MC"]):
    for provider in providers:
        curves=[]
        for row in runs[(runs.protocol=="unique16")&(runs.variant=="baseline")&(runs.provider==provider)].itertuples():
            roc=read_csv(study/row.run_id/f"roc_{mode}.csv")
            curves.append(np.interp(grid,roc.fpr,roc.tpr))
        curves=np.asarray(curves)
        ax.plot(grid,curves.mean(axis=0),label=provider)
    ax.set_xlim(0,.05);ax.set_ylim(.90,1.001);ax.set_title(mode)
    ax.set_xlabel("Benign FPR");ax.set_ylabel("Attack recall");ax.grid(alpha=.2)
axes[1].legend()
fig.suptitle("Mean ROC over 3 seeds x 5 folds; plot is descriptive, not threshold calibration")
fig.savefig(analysis/"roc_detail.png");plt.close(fig)
# Prespecified learning-rate comparison across all four providers, one fold/seed.
fig,ax=plt.subplots(figsize=(7,4),constrained_layout=True)
for mode,color in [("DGA_SC","#2574a9"),("DGA_MC","#d37b20")]:
    part=sens[(sens.attack_mode==mode)&sens.variant.isin(["baseline","lr_1e-4","lr_1e-2"])]
    mean=part.groupby("learning_rate").recall.mean()
    ax.plot(mean.index,mean.values,"o-",label=mode,color=color)
    ax.scatter(part.learning_rate,part.recall,s=18,color=color,alpha=.35)
ax.set_xscale("log");ax.set_xlabel("Learning rate");ax.set_ylabel("Recall, 201 sampled attacks")
ax.set_title("Sensitivity only: seed42/fold0, four providers; no candidate selection")
ax.grid(alpha=.2);ax.legend()
fig.savefig(analysis/"learning_rate.png");plt.close(fig)
def pct(v):return f"{100*v:.2f}%"
def fnum(v):return f"{v:.5f}"
def mdtable(frame,columns,formatters=None):
    formatters=formatters or {}
    lines=["| "+" | ".join(label for key,label in columns)+" |",
           "| "+" | ".join("---" for _ in columns)+" |"]
    for row in frame.to_dict("records"):
        lines.append("| "+" | ".join(formatters.get(key,str)(row[key]) for key,label in columns)+" |")
    return "\n".join(lines)
source_counts=read_csv(report/"archive_audit/file_counts.csv")
main_summary=summary[(summary.protocol=="unique16")&(summary.variant=="baseline")&
                     (summary.evaluation=="paper_prevalence")&(summary.operating_point=="calibration_fpr_1pct")].iloc[0]
oracle_summary=summary[(summary.protocol=="unique16")&(summary.variant=="baseline")&
                     (summary.evaluation=="paper_prevalence")&(summary.operating_point=="oracle_test_max_f1")].iloc[0]
# Seeds average five folds before spread is reported.
seed_summary=read_csv(study/"seed_summary.csv")
seedbase=seed_summary[(seed_summary.protocol=="unique16")&(seed_summary.variant=="baseline")&
                     (seed_summary.evaluation=="paper_prevalence")&(seed_summary.operating_point=="calibration_fpr_1pct")]
seed_macro=seedbase.groupby("seed")[["recall","benign_fpr","f1","roc_auc"]].mean()
seed_macro.to_csv(analysis/"seed_macro.csv")
rowdiag=metrics[(metrics.protocol=="paper_rows")&(metrics.variant=="baseline")&
               (metrics.evaluation=="paper_prevalence")&(metrics.operating_point=="calibration_fpr_1pct")]
row_summary=rowdiag.groupby("attack_mode")[["recall","benign_fpr","f1","roc_auc"]].mean().reset_index()
row_summary.to_csv(analysis/"row_protocol_summary.csv",index=False)
# No causal claim: provider/source, features, preprocessing and task differ from canonical29.
text=f"""# Репликация Autoencoder на авторских 16 признаках

Дата: 18 октября 2026. Работа выполнена в выбранной папке проекта.
Доступны 4 benign-источника и 2 режима DGA: восемь сочетаний вместо тридцати в статье.
Это отдельная репликация доступного подмножества, с явно указанными предположениями.

## Основной результат

При независимой калибровке порога на benign с empirical FPR не выше 1% медиана
средних F1 по восьми сочетаниям составила **{main_summary.f1_median_of_pair_means:.5f}**,
медиана ROC-AUC — **{main_summary.roc_auc_median_of_pair_means:.5f}**.
Опубликованный F1 0.99359 относится к медиане другого набора из 30 сочетаний.
Численное сближение результатов не доказывает точного воспроизведения этой медианы.

Ниже recall относится ко всем исходным attack flows соответствующего режима.
F1 и AUC рассчитаны для 201 malicious + 470 benign: 29.955% malicious.
В каждой ячейке усреднены 3 seeds × 5 folds. Benign FPR относится к held-out
выборке уникальных raw32 normal групп. Дополнительно сохранён FPR с исходной
повторяемостью benign строк внутри выбранных held-out групп.

{mdtable(provider_table,[("provider","Normal source"),("attack_mode","Attack mode"),("recall_all","Recall, all flows"),("fpr","Benign FPR"),("f1","F1, 30% mix"),("auc","ROC-AUC")],{"recall_all":pct,"fpr":pct,"f1":fnum,"auc":fnum})}

[График результатов](analysis/provider_results_points.png),
[ROC](analysis/roc_detail.png),
[чувствительность к learning rate](analysis/learning_rate.png).

Oracle-порог, выбранный по F1 на самом test, даёт медиану F1
{oracle_summary.f1_median_of_pair_means:.5f}. Это описательная оптимистичная
оценка возможностей выбора порога на конкретном test. Она не является
независимой оценкой рабочего порога и не использовалась для выбора модели.

## Содержимое и качество архива

SHA256: 5835145b79551bad8bb617903c3be8c487cd692de3db07a6559f011fefd399d6.
Размер 7792504 байта совпадает с метаданными Kaggle версии 6; CRC ZIP: PASS.
Совпадение размера поддерживает идентификацию, но не доказывает, что именно эти
строки и версия использовались в опубликованной таблице.
Всего 416853 строки: 31201 benign и 385652 malicious.
Все шесть CSV имеют ожидаемые 16 колонок. CSV читались из ZIP; архив не менялся.

{mdtable(source_counts,[("source","Class/source"),("rows","Rows"),("unique_float64","Unique exact vectors"),("duplicate_excess_float64","Extra duplicates"),("missing_rows","Missing rows")])}

В MC 225375 дополнительных повторов, то есть 58.51%. Повторы не доказывают
augmentation: короткие соединения могут естественно иметь одинаковые статистики.
Семь строк имеют пропуск только в av_pkt_size_in: 2 MC и 5 SC.
Применена медиана, вычисленная только на training; дополнительно рассчитаны
complete_flows без этих строк. Исходные данные не исправлялись.

median_in/out численно совпадают с av_pkt_size_in/out во всех непустых строках.
Все 16 признаков сохранены. Возможную ошибку авторского extractor нельзя
исправлять без исходного кода и определения статистик.
time ≈ avgdelay × (num_pkts_in + num_pkts_out − 1), что согласуется с длительностью
соединения. Единицы неизвестны; абсолютного timestamp этот признак не даёт.
Отрицательных и бесконечных значений нет. Подробности: archive_audit/audit.json.

## Протокол и проверки утечек

Основной unique16 выбирает 2350 различных raw-float32 normal групп каждого
источника. Пять folds дают 1880 train и 470 test. Ещё 470 calibration-групп
выбираются вне всей когорты 2350. Выбор уникальных групп меняет вес повторяющихся
normal flows по сравнению с выборкой исходных строк статьи.

Raw32-группировка консервативно объединяет близкие исходные числа.
После preprocessing дополнительно проверены фактические float32 inputs.
Медиана imputation и MinMax обучаются только на train, без clipping.
Ни test, ни calibration не передаются модели даже для monitoring.
Фиксированы 30 эпох и последний checkpoint; early stopping отсутствует.

Ни одна атака не определяет основной порог или выбранную конфигурацию.
Пороги: calibration FPR 1%, calibration FPR 5% и train mean + 3sd.
Коэффициент 3 — наше заранее указанное предположение.
ROC и oracle max F1 используют test labels только как отдельную диагностику.
Одни и те же attack IDs используются между сравниваемыми конфигурациями.
Все атаки в этом исследовании служат оценке; attack training/selection отсутствует.
Leave-one-DGA-family-out не заявляется: DGA-family IDs неизвестны.

Scores переиспользуются только для точных исходных float64-векторов.
Raw32-группы используются для разбиений и bootstrap, а не для подмены входов.
Встроена проверка фактических преобразованных inputs. Регрессионный тест охватывает
близкие большие числа, совпадающие в raw32, но различающиеся после MinMax.

Выполнено 92 fits: 60 primary, 20 paper_rows и 12 sensitivity.
В primary нет пересечений train/calibration/test по фактическим inputs.
В paper_rows пересечения train/test есть в {execution["paper_rows_overlap_runs"]} из 20 fits.
Эта диагностическая ветка одновременно меняет cohort, duplicate weighting и overlap.
Разницу с primary нельзя трактовать как изолированный причинный эффект leakage.

Сохранены точные membership и source row IDs, preprocessing, модели, scores,
ROC, counts и обучение. Четыре заранее указанные baseline-модели
(seed42/fold0 каждого provider) загружены заново. Проверены train/test/calibration,
полные SC/MC scores, 16 inputs, train-only scaler statistics и confusion counts.
Доказательства: analysis/artifact_replay.csv и analysis/verification.json.
Вклад признаков в residuals: analysis/feature_residuals.csv.

## Устойчивость и диагностические варианты

Ниже macro по восьми provider×mode после усреднения пяти folds каждого seed.
Это оценка разброса, не независимый CI: folds и seeds повторно используют атаки.

{mdtable(seed_macro.reset_index(),[("seed","Seed"),("recall","Recall"),("benign_fpr","Benign FPR"),("f1","F1"),("roc_auc","ROC-AUC")],{"recall":pct,"benign_fpr":pct,"f1":fnum,"roc_auc":fnum})}

Для calibration 1% метрики содержат conditional duplicate-cluster bootstrap CI,
500 повторов. Они условны на конкретную модель и не учитывают неизвестную
capture/client dependence. Вырожденный интервал не означает нулевую population
uncertainty. Также сохранены min/max/std по folds/seeds и исходные counts.
Нельзя считать все 15 оценок независимыми наблюдениями.

LR 0.0001 / 0.001 / 0.01 и sigmoid проверены на seed42/fold0 всех четырёх providers.
Результаты: analysis/sensitivity_summary.csv. Это ограниченная диагностика,
а не полный CV и не основание выбирать победителя по test.
Базовая конфигурация после получения test-результатов не менялась.

Для MC средний recall по всем исходным flows равен
{full[full.attack_mode=="DGA_MC"].recall.mean():.4%}; при одном голосе на точный
float64-вектор — {exact[exact.attack_mode=="DGA_MC"].recall.mean():.4%}.
Консервативные raw32-группы дают
{base[(base.evaluation=="unique_groups")&(base.operating_point=="calibration_fpr_1pct")&(base.attack_mode=="DGA_MC")].recall.mean():.4%}.
Повторяемость повышает flow-weighted recall, но не создаёт весь высокий результат.
Полные значения: analysis/exact_unique_recall.csv.

Исключение семи строк с пропусками практически не меняет результат. В рамках
проверенных вариантов нет оснований считать missing values или LR 0.001
причиной прежнего большого провала canonical29.
Одновременная смена данных и постановки не позволяет выделить один причинный фактор.

## Связь с прежним canonical29

Существующая реализация способна получить высокое качество на авторских данных
и их 16 признаках. Поэтому прежние низкие числа canonical29 нельзя считать
непосредственным опровержением статьи.

Одновременно изменились normal traffic, атаки, признаки, масштабирование,
модели для отдельных normal sources и процедура оценки. Количественно приписать
весь разрыв одному параметру нельзя. Корректность сборки canonical29 сама по себе
не делает его эквивалентом авторского NFStream16. Canonical dataset не изменялся.

## Ограничения данных и методологии

- Доступно 8 из 30 сочетаний. Нет отдельно обозначенных SC-RW, proxy benign и CIRA
  tunnels в том же пространстве NFStream16.
- Не установлены NFStream version/timeouts/accounting/direction/filtering,
  точные формулы и единицы измерения.
- ReLU/linear, Dense→BN→activation, BN 0.99/0.001, Adam epsilon 1e-7, Glorot,
  train-only MinMax, imputation, seeds и fold IDs — явно указанные предположения.
- Авторское правило выбора рабочего порога неизвестно; oracle не заменяет calibration.
- DGA-трафик собран через Cloudflare. Сравнения разных normal providers могут
  включать различия окружения. Хороший результат на Cloudflare normal сам по себе
  не подтверждает перенос на независимые клиенты и captures.
- Нет DGA-family labels, поэтому проверить новые DGA families отдельно нельзя.
- Происхождение повторов, capture dependence и точные publication row IDs неизвестны.
- В MC full_flows почти 99.88% malicious. Его F1/accuracy/PR-AUC не сравниваются
  с 30% mix статьи; для этого предусмотрен paper_prevalence.
- Высокий MC recall здесь не подтверждает универсальный провал flow-level detection
  на коротких соединениях. Трудность зависит от конкретных данных и постановки.
- Multi-flow не запускался: нет client/capture IDs, абсолютных timestamps и PCAP.

## Добавленные файлы

Существующие файлы приложения, исходные данные и прежние результаты не изменялись.

- src/doh_detection/author16.py: аудит, preprocessing, splits, bootstrap, metrics,
  запуск и сводные таблицы.
- scripts/18_author16_replication.py: команды audit/smoke/run.
- scripts/19_analyze_author16.py: проверка артефактов, графики и этот отчёт.
- configs/author16_replication.json: заранее зафиксированный план.
- tests/test_author16.py: 10 содержательных тестов, включая regression для score lookup.
- docs/AUTHOR16_REPLICATION_RU.md: протокол и команды.
- results/author16_replication_20261018/: 92 модели и все результаты.
- reports/author16_replication_20261018/: audit, smoke, тесты, analysis, отчёт,
  preservation checks и manifest.

## Точные команды в терминале PyCharm

Рабочая папка для всех команд:
 /Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project

Выходные папки должны быть новыми. Используется существующее окружение
.venv-ae-replication-arm64 и requirements.ae-replication.lock.txt.

1. Проверка кода:

    bash scripts/python_replication.sh -m unittest discover -s tests -v

Вход: код и синтетические fixtures. Проверено 90 tests примерно за 7 секунд.
Результат: терминал, OK или FAILED. Существенного дополнительного диска не требуется.

2. Аудит ZIP:

    bash scripts/python_replication.sh scripts/18_author16_replication.py audit --output reports/author16_replication_repeat/archive_audit

Вход: data/external/monroy_arxiv2310_v6/author_dataset_v6.zip.
Выход: audit.json, file_counts.csv, row_index.parquet в указанной папке.
Обычно несколько секунд, RAM менее 1 GB. Проверить CRC, hash, 416853 строки,
16 признаков, missing и duplicate counts.

3. Короткая проверка окружения и всей цепочки:

    bash scripts/python_replication.sh scripts/18_author16_replication.py smoke --output reports/author16_smoke_repeat

Вход: тот же ZIP и configs/author16_replication.json.
Выход: 2 fits по 2 эпохи, один provider/fold. Это техническая проверка,
не научный результат. Обычно 10–30 секунд с запуском TensorFlow.

4. Полная серия:

    bash scripts/python_replication.sh scripts/18_author16_replication.py run --output results/author16_replication_repeat

Вход: ZIP и зафиксированный config. Выход: отдельная папка моделей и таблиц.
Фактический запуск занял {execution["seconds"]:.1f} секунд при ограничении численных
библиотек одним потоком. На другом компьютере время изменится; ориентир RAM 1–2 GB,
диск 100–300 MB. Проверить execution_summary.json: 92 fits и primary_overlap_runs=0.
Анализировать pair_summary.csv, seed_summary.csv и subset_summary.csv.
Сопоставлять со статьёй F1 только для paper_prevalence; отдельно смотреть SC/MC recall,
benign FPR, counts, conditional CI и разброс folds/seeds.

5. Проверка моделей, графики и отчёт:

    bash scripts/python_replication.sh scripts/19_analyze_author16.py --study results/author16_replication_repeat --report reports/author16_replication_repeat

Вход: результаты шага 4 и archive_audit шага 2.
Выход: analysis/ и REPORT_RU.md. Обычно десятки секунд с импортом TensorFlow.
Папка analysis должна быть новой; существующие отчёты не перезаписываются.

При повторном чтении порогов из CSV использовать
read_csv(path, float_precision="round_trip"), чтобы сохранить граничное сравнение
score > threshold. Порог также можно восстановить из scores.npz и правила calibration.

## Что передать для дальнейшего анализа

REPORT_RU.md, archive_audit/audit.json и file_counts.csv, execution_summary.json,
pair_summary.csv, seed_summary.csv, subset_summary.csv, sensitivity_summary.csv,
artifact_replay.csv, frozen_plan.json и tests logs. Для удобства подготовлен
analysis_bundle.zip без исходных CSV/ZIP и без больших файлов моделей.

Для перехода к multi-flow нужны PCAP либо точные абсолютные timestamps вместе
с client/capture IDs, сопоставимые benign/malicious captures и документация
режима соединений. Нынешний архив этой информации не содержит.
"""

# Headline report is a generated artifact, never overwrite an earlier report.
with (report/"REPORT_RU.md").open("x",encoding="utf-8") as f:f.write(text)
write_json(analysis/"verification.json",dict(expected_fits=92,observed_fits=len(runs),
 primary_input_overlap_runs=0,artifact_replay_models=4,artifact_replay_parts=len(replay),
 membership_and_scaler_checks="PASS",no_test_in_model_fit="PASS",
 archive_sha256=sha256(ROOT/"data/external/monroy_arxiv2310_v6/author_dataset_v6.zip")))
print(json.dumps(dict(report=str(report/"REPORT_RU.md"),fits=len(runs),
 median_f1=float(main_summary.f1_median_of_pair_means),
 median_auc=float(main_summary.roc_auc_median_of_pair_means),
 oracle_median_f1=float(oracle_summary.f1_median_of_pair_means)),indent=2))
