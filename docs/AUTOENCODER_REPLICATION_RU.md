# Воспроизведение исследования Autoencoder

Рабочая папка для **каждой команды**: `/Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project`. Запускайте команды в одном терминале PyCharm. Исследование уже выполнено; повтор нужен для независимого воспроизведения. Все каталоги результатов должны быть новыми.

## 1. Рабочая папка и интерпретатор

```bash
cd "/Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project"
export DOH_PYTHON="$PWD/.venv-ae-replication-arm64/bin/python"
ae_run_id="$(date +%Y%m%d_%H%M%S)"
ae_run_dir="results/research/ae_replication_${ae_run_id}"
ae_report_dir="reports/ae_replication_${ae_run_id}"
```

Команды меняют только текущую shell-сессию и задают отдельные имена выходных папок. `DOH_PYTHON` заменяет возможную старую настройку Intel Python. Для запуска через PyCharm Run Configuration выбирайте `.venv-ae-replication-arm64/bin/python`. Командный launcher дополнительно задаёт один вычислительный поток, cache внутри `.runtime` и headless plotting.

Нативное окружение уже установлено: Python 3.12.2, TensorFlow 2.16.2, Keras 3.15.1. Если потребуется создать чистый аналог на этом Apple Silicon Mac:

```bash
/Library/Frameworks/Python.framework/Versions/3.12/bin/python3 -m venv .venv-ae-replication-arm64-clean
.venv-ae-replication-arm64-clean/bin/python -m pip install -r requirements.ae-replication.lock.txt
export DOH_PYTHON="$PWD/.venv-ae-replication-arm64-clean/bin/python"
```

Вход — точные версии из lock-файла. Выход — только новый venv. Установка обычно занимает 2–10 минут и 1–2 GB диска; скорость зависит от сети. Не устанавливайте поверх системного Python. Если имя clean-окружения занято, используйте новое. Intel-окружение `.venv-ae-replication` сохранено для диагностики: TensorFlow в нём не запускается через Rosetta из-за AVX. Для исторического sklearn replay использован исходный Intel Python; рабочий TensorFlow запускается в ARM.

## 2. Проверка окружения

```bash
bash scripts/python_replication.sh -c "import tensorflow as tf, platform; print(platform.machine(), tf.__version__)"
bash scripts/python_replication.sh scripts/00_check_environment.py
```

Вход — установленный venv. Выход — terminal и служебный cache внутри проекта. Ожидается `arm64 2.16.2` и `Numerical imports: PASS`. Обычно 1–10 секунд, первый import может занять дольше; несколько сотен MB RAM.

## 3. Контрольные суммы до начала

```bash
bash scripts/python_replication.sh scripts/15_finalize_ae_replication.py --snapshot --report-dir "$ae_report_dir"
```

Вход — существующие `sources`, `data`, `results`, `results_v0`, `reports`, кроме папки нового отчёта. Выход — `$ae_report_dir/preservation_before.json`. Хэширование 1–3 GB обычно занимает несколько секунд, до минуты на медленном диске; RAM требуется мало. Скрипт откажется перезаписывать существующий manifest.

## 4. Тесты

```bash
bash scripts/python_replication.sh -m unittest discover -s tests -v > "$ae_report_dir/tests.log" 2>&1
```

Вход — synthetic fixtures и код тестов. Выход — `tests.log`; временные файлы создаются внутри `.runtime/tmp`. Проверяйте строку `Ran 80 tests` и итог `OK`. На этом компьютере запуск занял 6.5 секунды; ориентир 10–60 секунд и до 1 GB RAM. Научные модели на final test не обучаются.

## 5. Сверка canonical с исходными ZIP

```bash
bash scripts/python_replication.sh scripts/12_verify_canonical_sources.py --output-dir "$ae_report_dir/canonical_audit"
```

Входы — `data/processed/canonical_flows.parquet`, соответствующий `.summary.json` и два combined ZIP из `sources/`. Выход — `canonical_verification.json` и `.md`. Ожидается `errors=[]`, `verified_against_supplied_sources=true`, `source_to_canonical_exact.passed=true` и успешные SHA-проверки. Численные различия исходных L2/L3 должны быть перечислены. Сверка не подтверждает upstream ground truth. Обычно 10–90 секунд, 1–3 GB RAM, несколько MB отчёта. Входы не изменяются.

## 6. Короткая проверка TensorFlow pipeline

```bash
bash scripts/python_replication.sh scripts/13_autoencoder_replication.py --smoke --candidate tf_paper_batch32_30 --output-dir "${ae_run_dir}_smoke"
```

Входы — фиксированный benign development split из `results/research/preparation_ae_diagnostics_20261017/splits/anomaly_detection_splits.parquet` и известные CIRA validation attacks из `data/splits/supervised_baseline_splits.parquet`. Выход — новая smoke-папка, один seed, две эпохи. В `summary.json` должны быть `completed_fits=1`, `smoke=true`, `final_test_scored=false`. Обычно 5–30 секунд, 0.5–1.5 GB RAM, несколько MB диска. Smoke-метрики не являются научным результатом.

## 7. Основная матрица изменений

```bash
bash scripts/python_replication.sh scripts/13_autoencoder_replication.py --config configs/ae_replication.yaml --output-dir "$ae_run_dir"
```

Входы — те же development-строки и `configs/ae_replication.yaml`: 19 кандидатов × 3 seeds. Проверяются sklearn controls, advancing RNG, scaling, batch, L2, TensorFlow topology/BN, 30/200 эпох, rate ablation, sentinel indicators, tanh/sigmoid, clipping и выбор checkpoint. Пороги рассчитываются по calibration FPR 0.5/1/2.5/5% и train μ+3σ.

Scalers обучаются только на train. MinMax не обрезает held-out значения, кроме отдельного clipping-кандидата. Final test и внешние unseen-семейства не оцениваются.

Выходы в `$ae_run_dir`:

- `summary.csv/.json`, `provenance.json`, `paired_contrasts.json`;
- для каждого candidate/seed: модель и preprocessor, `scores.npz`, `learning_curve.json`, `operating_points.json`;
- распределения scores, выход за train range, ranking diagnostics, вклад признаков в MSE и endpoint diagnostics.

Оценивать нужно recall каждого семейства, selection/challenge FPR, количество объектов, разброс seeds и conditional CI. Calibration FPR — ограничение на данных калибровки. Challenge FPR относится к специальной редкой группе; это не population FPR. Oracle development ROC — диагностическая граница, она не становится выбранным порогом. MSE нельзя напрямую сравнивать между разными scaled representations.

Измеренная сумма времени fits и расчёта отчётов — около 417 секунд. Ориентир: 7–20 минут на этом Mac, 0.5–2 GB RAM, 100–300 MB диска, один CPU-поток. ARM-переобучение может численно отличаться от исторического x86; все сравнения внутри основной матрицы используют одно ARM-окружение.

Для отдельных кандидатов повторяйте `--candidate NAME`, всегда с новым output directory. Это будет отдельный run, без утверждения о проверке всей матрицы.

## 8. Сводки и графики

```bash
bash scripts/python_replication.sh scripts/14_analyze_ae_replication.py --run "$ae_run_dir" --output-dir "$ae_report_dir/analysis"
```

Вход — завершённый основной run; smoke отклоняется. Выход — `ANALYSIS_RU.md`, `aggregate_metrics.csv/.json`, `verification.json`, `development_tradeoff.png`, `learning_curves_seed42.png`. Обычно 1–10 секунд, до 500 MB RAM, менее 5 MB диска. Узкие conditional bootstrap CI не описывают неопределённость переобучения или независимых captures; отдельно смотрите разброс seeds.

## 9. Проверка состава нормального трафика

```bash
bash scripts/python_replication.sh scripts/17_ae_normal_scope_diagnostic.py --study "$ae_run_dir" --output-dir "${ae_run_dir}_normal_scope"
```

Входы — замороженные scores paper-adaptation из основного run и те же development/known-validation строки. Выход — 18 моделей: 6 endpoint cohorts × 3 seeds; summary, comparisons, метрики по endpoint атак, модели, scores и audits. Обычно 1–5 минут, до 1.5 GB RAM, 10–80 MB диска.

Сравниваются общая калибровка, локальная калибровка той же модели и модель на локальном normal. Каждый cohort detector проверяется на всех известных validation attacks. Это не production routing и не подтверждённый Cross-provider эксперимент. Benign FPR относится только к выбранной cohort. Малые calibration samples по 22/24 строки не позволяют надёжно оценить population FPR 1%. Смотрите N и разброс seeds; не выбирайте модель по самому большому recall.

## 10. Сохранность и архив

```bash
bash scripts/python_replication.sh scripts/15_finalize_ae_replication.py --report-dir "$ae_report_dir" --run "$ae_run_dir" --analysis "$ae_report_dir/analysis" --additional-run "${ae_run_dir}_smoke" --additional-run "${ae_run_dir}_normal_scope"
```

Входы — before-manifest, новые результаты и код. Выходы — `preservation_after.json`, `files_manifest.json`, `analysis_bundle.zip`. Обычно 2–20 секунд; время зависит от числа файлов и скорости диска. Требуется `unchanged=true` и `changed_or_missing=[]`. Архив исключает raw data, weights, NPZ, venv и cache; включает метрики, конфигурации, логи и кривые. Финализацию выполняйте один раз для новой папки отчёта.

## Что прислать

Для анализа достаточно `$ae_report_dir/analysis_bundle.zip`. Полные PCAP, ZIP и веса моделей для разбора этого исследования не нужны.

Для точной репликации Monroy нужны авторские NFStream16 data/code, упорядоченная схема признаков и extraction settings, provenance benign-источников и режимов DGA, splits/seeds и процедура порога. После development-решений потребуется новый независимый final holdout. Для multi-flow остаются требования `TEMPORAL_CONTRACT.md`; это исследование их не подтверждает.

## Созданные файлы и назначение

| Файл | Назначение |
|---|---|
| [src/doh_detection/canonical_verification.py](/Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project/src/doh_detection/canonical_verification.py) | Независимая сверка raw CSV, canonical, точности источников, sentinels и повторов. |
| [src/doh_detection/ae_replication.py](/Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project/src/doh_detection/ae_replication.py) | Фиксированные development partitions, train-only preprocessing, контролируемые сравнения и метрики. |
| [src/doh_detection/models/paper_autoencoder.py](/Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project/src/doh_detection/models/paper_autoencoder.py) | TensorFlow AE, Batch Normalization, deterministic fit, checkpoint и сохранение весов. |
| [scripts/12_verify_canonical_sources.py](/Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project/scripts/12_verify_canonical_sources.py) | CLI сверки canonical. |
| [scripts/13_autoencoder_replication.py](/Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project/scripts/13_autoencoder_replication.py) | CLI основной матрицы и smoke. |
| [scripts/14_analyze_ae_replication.py](/Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project/scripts/14_analyze_ae_replication.py) | Сводки seeds, проверки и графики. |
| [scripts/15_finalize_ae_replication.py](/Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project/scripts/15_finalize_ae_replication.py) | Снимок SHA до запуска, проверка сохранности и компактный архив. |
| [scripts/17_ae_normal_scope_diagnostic.py](/Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project/scripts/17_ae_normal_scope_diagnostic.py) | Диагностика общей и локальной модели нормы. |
| [scripts/python_replication.sh](/Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project/scripts/python_replication.sh) | ARM-окружение, threads и служебные пути внутри проекта. |
| [configs/ae_replication.yaml](/Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project/configs/ae_replication.yaml) | 19 конфигураций и 3 seeds, зафиксированные до основной оценки. |
| [requirements.ae-replication.txt](/Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project/requirements.ae-replication.txt) | Основные зависимости нативного окружения. |
| [requirements.ae-replication.lock.txt](/Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project/requirements.ae-replication.lock.txt) | Точные версии всего установленного нативного окружения. |
| [tests/test_ae_replication.py](/Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project/tests/test_ae_replication.py) | Train-only scaling, sentinels, input equality и запрет final test. |
| [tests/test_canonical_verification.py](/Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project/tests/test_canonical_verification.py) | Точность исходников, повторяющиеся metadata, labels и sentinels. |
| [tests/test_paper_autoencoder.py](/Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project/tests/test_paper_autoencoder.py) | BN inference, seeds, shape checks, checkpoint и save/load. |
| [docs/AUTOENCODER_PAPER_PROTOCOL_RU.md](/Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project/docs/AUTOENCODER_PAPER_PROTOCOL_RU.md) | Опубликованные настройки, неизвестные параметры и ограничения репликации. |
| [docs/AUTOENCODER_REPLICATION_RU.md](/Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project/docs/AUTOENCODER_REPLICATION_RU.md) | Эта пошаговая инструкция. |
