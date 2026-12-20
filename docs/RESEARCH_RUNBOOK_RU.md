# Подготовка flow-level исследований и перехода к multi-flow

Рабочий корень: `/Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project`.
Все команды ниже запускаются из него. `sources/`, прежние `data/`, `results/` и
`results_v0/` — неизменяемые входы. Новые команды отказываются повторно использовать
каталог запуска. Для повторения добавьте новое окончание (`_02`, дату и т. п.).
Основной multi-flow эксперимент не запускался; подготовка не является его результатом.

## 1. Окружение

```bash
cd /Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project
bash scripts/python_research.sh scripts/00_check_environment.py
```

Вход: установленный Python и зависимости `requirements.txt`. Выход: версии в терминале;
технический кэш только в `.runtime/`. В этом Mac обнаружено несоответствие arm64 Python
и x86_64 NumPy. Запускатель проверяет нативный импорт, затем при необходимости Rosetta
x86_64; не устанавливает пакеты и не меняет системный Python. Старый интерпретатор
`../bin/python` указывает на Python 3.9 и не соответствует `requires-python >=3.10`.
Рекомендуется Python 3.12. Ожидаемый расход: секунды, около 0.2–0.5 GB RAM.
При ином интерпретаторе задайте `DOH_PYTHON=/абсолютный/путь/к/python` перед командой.
Для PyCharm выберите совместимый интерпретатор; terminal launcher не меняет IDE settings.

## 2. Автотесты

```bash
bash scripts/python_research.sh -m unittest discover -s tests -v
```

Вход: синтетические тестовые таблицы/PCAP; исходные datasets не меняются.
Выход: PASS/FAIL в терминале, временные файлы внутри `.runtime/tmp/`.
Обычно секунды и менее 1 GB RAM. Любая ошибка требует разбора до новых экспериментов.

## 3. Аудит исходных данных и разбиений

```bash
bash scripts/python_research.sh scripts/06_audit_data.py --output-dir reports/user_audit_01
```

Входы: `data/processed/canonical_flows.parquet`, оба исходных split Parquet,
архивы `sources/`. ZIP читаются потоково без распаковки. Проверяются повторы, сессии,
связанные профили, timestamps, состав классов, augmentation и ограниченные samples PCAP.
Выходы: `reports/user_audit_01/data_audit.json`, `data_audit.md`, `readiness_gate.json`.
Ориентир: 1–5 минут, 1–3 GB RAM, несколько MB места; зависит от диска и CPU.
Смотреть пересечения групп между split, ограничения provenance и readiness.
Нулевые exact-feature/session crossing не доказывают независимость source captures.
PCAP sample подтверждает наличие точных packet ticks, но не полноту всех captures.

## 4. Зафиксировать исторический baseline без переобучения

```bash
bash scripts/python_research.sh scripts/07_flow_research.py lock-baseline --output-dir reports/user_locked_baseline_01
```

Входы: существующие split-файлы, `results/predictions/*_test_predictions.parquet`,
`results/metrics/*_test_metrics.json`, модели только для SHA256.
Старые pickle-модели не загружаются и не переобучаются. Проверяются точное выравнивание
предсказаний, порог и его строгий знак `score > threshold`; метрики пересчитываются.
Выходы: `*_locked.json`, `summary.json`, `provenance.json` в новом каталоге.
Ориентир: 1–3 минуты, 1–3 GB RAM. Основные результаты: per-family recall,
common benign-reference FPR, TP/FN/FP/TN, числа профилей/групп и cluster bootstrap CI.
Прежние RF и AE/IF имели разные test-выборки: pooled accuracy не является честным
общим сравнением. Исторический test уже исследован, поэтому это development baseline.

## 5. Новое сравнение Baseline / Unseen Attack на общем test

```bash
bash scripts/python_research.sh scripts/07_flow_research.py flow --output-dir results/research/user_flow_01
```

Вход: `data/splits/supervised_baseline_splits.parquet`, `configs/research.yaml`.
Создаются новые split-файлы: RF обучается на benign+known CIRA; AE/IF — только benign.
Known malicious train/validation строки исключаются из one-class таблицы, а не
переносятся в её test. Test-строки у всех моделей совпадают. Validation selection и
calibration используют разные session/profile группы. Канонические признаки не меняются.
Выход: `results/research/user_flow_01/{splits,models,metrics,predictions,plots}/`,
`summary.json`, `provenance.json`. В `metrics/*_research_metrics.json` отдельно CIRA
baseline, unseen Tunnel и DGA endpoints, семейства, counts и uncertainty.
Ориентир: 2–15 минут CPU, 1–3 GB RAM, 50–200 MB диска. Числа приблизительные.
Условия в research.yaml: AE 3 embedding candidates до 200 epochs, RF400, IF300.
Forest и BLAS threads по умолчанию ограничены одним для стабильного расхода CPU.
Оценивать recall при FPR, а не только precision/PR-AUC: malicious prevalence очень высока.
Target-HKD FPR отсутствует: общий benign reference здесь CIRA, не независимый HKD benign.
Результат нового протокола отличается от исторического, и не должен его заменять.

## 6. Диагностика Autoencoder без оценки test

```bash
bash scripts/python_research.sh scripts/08_autoencoder_diagnostics.py --smoke --output-dir results/research/user_ae_smoke_01
bash scripts/python_research.sh scripts/08_autoencoder_diagnostics.py --output-dir results/research/user_ae_diagnostics_01
```

Вход: существующий `data/splits/rate_experiment/anomaly_detection_splits.parquet`.
Оценке подвергаются только benign development-разделы; test не оценивается.
Smoke: три варианта preprocessing, один seed, пять epochs — только проверка соединения
компонентов. Полный запуск: 34 fits (17 configurations x 2 seeds), если research.yaml
не менялся. Сетка: preprocessing x learning-rate; отдельно batch, alpha, patience,
embedding при фиксированных остальных параметрах. Это не полный factorial всех взаимодействий.
`baseline` сохраняет прежние 29 значений; `log_rates` применяет log1p к неотрицательным
скоростям, заменяет -1 на train-imputed missing и добавляет 2 undefined indicators;
`drop_rates` исключает 2 derived rate columns. Canonical остаётся неизменным.

Выходы: `diagnostics_summary.csv/json`, `diagnostics_analysis.md`, подпапки кандидатов
с моделями, predictions, learning_curve.json/png, `metrics/validation_roles.json` и
метриками rate_validation. Смотреть влияние lr на кривые train/selection loss,
раннюю остановку, расхождение train/selection, стабильность по seed и challenge FPR.
MSE нельзя напрямую ранжировать между разными representations/числом признаков.
Calibration FPR — свойство подбора порога на тех же benign calibration rows, а не независимая оценка.
На этих benign-only данных нельзя измерить attack recall или объявить лучший детектор.
Challenge взят из изученного test, поэтому выводы исследовательские.
Ориентир smoke: 1–3 минуты; полный: 10–60 минут (на медленном Mac дольше),
1–3 GB RAM, 100–500 MB диска. Проверьте фактические `seconds` в сводке.
Полная диагностическая сетка не оценивает новый финальный test автоматически.

## 7. Leave-one-CIRA-tool-out

```bash
bash scripts/python_research.sh scripts/07_flow_research.py loto --output-dir results/research/user_loto_01
```

Вход: исходный supervised split с CIRA rows и session IDs; старые назначения split
для этой задачи заменяются новыми только в папке запуска. Три folds: held-out dns2tcp,
dnscat2, iodine. Соответствующее семейство и связанные session/profile группы целиком
test-only. RF train содержит benign+два оставшихся CIRA инструмента. По умолчанию RF;
для дополнительных one-class сравнений добавьте `--models random_forest autoencoder isolation_forest`.
Для одного fold: `--families dns2tcp`. Параметры held-out семейства не выбираются по его test.
Выходы: `held_out_*/` с моделями, splits, metrics, prediction files;
`loto_summary.json` и provenance в новом корне запуска.
Ориентир RF-only: 1–10 минут, 1–3 GB RAM, 100–300 MB диска.
Смотреть `endpoints.fold_held_out_tool`, `endpoints.fold_seen_tools`, recall именно held-out family, benign reference FPR, известные семейства,
cluster counts/CI; результаты трёх folds не являются независимыми повторными captures.
Это проверка неизвестного инструмента в CIRA, не гарантия независимости capture runs.

## 8. Подготовка temporal (без основного эксперимента)

Сначала прочитайте `docs/TEMPORAL_CONTRACT.md` и аудит readiness. Команда `09_prepare_temporal.py --help` описывает контракт. Не заменяйте отсутствующие client IDs, capture_id,
provider или MC-режим догадками. Заголовок `configs/temporal_manifest.example.csv` —
шаблон, а не реальные наблюдения. Подготовка не должна обходить закрытый readiness gate.
В canonical CSV точность timestamps недостаточна для секундных окон; используйте
исходные PCAP/CSV с подтверждённой точностью и provenance. Наличие PCAP Tunnel не
обеспечивает сопоставимые независимые benign/DGA MC последовательности.

## 9. Сохранность старых результатов

```bash
bash scripts/python_research.sh scripts/10_verify_preservation.py --output reports/user_preservation_01.json
```

Вход: исходный `reports/preparation_20261017/original_manifest.json`.
Выход: число защищённых файлов и SHA256-проверка sources/data/results/results_v0.
Ориентир: секунды–минута, менее 0.5 GB RAM, чтение около 1 GB файлов.
Ожидается `unchanged: true`; новые файлы учитываются отдельно и не заменяют исходные.
Прежние команды 01–05 сохраняют CLI-аргументы, но теперь отказываются перезаписывать
существующие outputs: для нового запуска передавайте новые --output/--output-dir.

## Что прислать для следующего анализа

1. `data_audit.json`, `data_audit.md`, `readiness_gate.json`.
2. `*_locked.json` и summary исторического baseline.
3. `provenance.json`, summary и `metrics/*_research_metrics.json` общего flow запуска.
4. diagnostics_summary.csv/json, diagnostics_analysis.md; learning curves и
   validation_roles.json кандидатов, поведение которых отличается.
5. loto_summary.json и `held_out_*/metrics/*_research_metrics.json`.
6. Заполненный evidence manifest только после проверки исходных captures: происхождение,
   точное время, клиент/точка захвата, отсутствие overlap/augmentation, соответствие меткам.

Большие ZIP, модели и Parquet на первом шаге присылать не нужно. При обнаружении
ошибки приложите полный traceback и вывод 00_check_environment.py.


### Проверить закрытый temporal gate без построения окон

```bash
bash scripts/python_research.sh scripts/09_prepare_temporal.py --output-dir reports/user_temporal_inspect_01
```

Вход: пустой header-only `configs/temporal_manifest.example.csv`; новых наблюдений он
не содержит. Выход: `reports/user_temporal_inspect_01/readiness.json` с `ready: false` и
причиной отсутствия подтверждённого manifest/records. Секунды, менее 1 GB RAM.
Это ожидаемый результат. Не устанавливайте флаг ready вручную и не заполняйте
поля произвольными значениями. После получения данных сначала заполните manifest
с evidence-файлами и точными исходными record times по TEMPORAL_CONTRACT.md.
Готовый guarded `window_models.py` предусмотрен для следующего этапа; на реальных
данных он в этой подготовке не запускался.

### Важные различия в отчётах

`known_CIRA` сохраняет глобальную историческую таксономию трёх инструментов. В LOTO
обучение не видит один из них, поэтому для знакомых и незнакомого инструментов
используйте `fold_seen_tools` и `fold_held_out_tool`. Общий FPR повторяет один и тот
же benign reference для всех attack families; это не отдельный target-HKD FPR.

Старый baseline и новое сравнение имеют разные training/calibration/test protocols.
Разницу их результатов нельзя приписывать только preprocessing или learning rate.


## Дополнительная проверка recall известных атак у диагностических моделей

После шага 6 выполните:

```bash
bash scripts/python_research.sh scripts/11_score_known_attack_development.py --diagnostic-dir results/research/user_ae_diagnostics_01 --output-dir results/research/user_known_attack_development_01
```

Входы: сохранённые модели из вашего diagnostic-dir, их split/provenance и frozen
rate_validation predictions; из исходного supervised split берутся только malicious
CIRA validation rows (dns2tcp/dnscat2/iodine). Ни одна external unseen family не оценивается.
До scoring проверяются связанные session/profile группы и float32-входы после каждого
варианта preprocessing. При пересечении с train/selection/calibration/challenge команда
прекратится. Модели и пороги не меняются, автоматического выбора победителя нет.

Выходы: `known_attack_development_summary.csv/json`, provenance и per-candidate
`known_attack_development_metrics.json` с per-family recall/CI; отдельные predictions
Parquet. Benign FPR использует тот же редкий rate challenge, не population benign.
Ориентир: 1–5 минут, около 1–2 GB RAM, 10–100 MB диска; на проверенной машине 34 модели
оценены примерно за 22 секунды. Если нужен меньший диагностический bootstrap, используйте
`--bootstrap-repetitions 200` и укажите это в отчёте.

Эти known validation rows были test для старого anomaly split, где все атаки являлись
test-only. Поэтому это явно designated development-проверка, не новый независимый test.
В новом shared supervised протоколе они остаются validation и не являются его test.
Сравнивайте каждый recall семейства и диапазон двух seed, а не только суммарный recall.
Приложите эти summary и metrics к остальным результатам для следующего анализа.

### Замечание о бюджете обучения

В проверенном полном diagnostic запуске 33 из 34 моделей достигли лимита 200 epochs.
Patience 10/20/30 дал одинаковые результаты для базовой конфигурации, поскольку лимит
наступал раньше остановки. Это сравнение в фиксированном вычислительном бюджете,
а не доказательство сходимости или неважности patience. Больший бюджет требует
отдельной заранее заданной development-проверки, не подбора по unseen test.
