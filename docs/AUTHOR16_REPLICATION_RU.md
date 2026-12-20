# Репликация на авторских 16 признаках

Рабочая папка: /Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project.
Существующие данные, sources/ и прежние результаты не меняются.
ZIP читается напрямую; извлечение и исправление исходных CSV не требуются.

Используется существующая .venv-ae-replication-arm64 через scripts/python_replication.sh.
Дополнительные зависимости не нужны. Полный протокол, результаты и ограничения:
reports/author16_replication_20261018/REPORT_RU.md.

## Протокол

Доступны четыре normal providers и два режима DGA, то есть 8 из 30 сочетаний статьи.
Основной unique16: 2350 уникальных raw32 normal групп каждого provider, пять folds
по 1880 train / 470 test; ещё 470 calibration-групп вне всей когорты 2350.
Проверяются фактические float32 inputs после train-only preprocessing.
Именованные части не должны пересекаться. Capture/client dependence неизвестна.

Сохраняются все 16 авторских колонок, включая численно совпадающие median/average.
Пропуски заполняются медианой train; MinMax обучается только на train, без clipping.
Архитектура 16→62→9→62→16, Adam/MSE, LR 0.001, batch32, 30 эпох, последний checkpoint.
ReLU/linear, Dense→BN→activation, BN 0.99/0.001, Adam epsilon1e-7 и Glorot —
предположения, а не восстановленный авторский код.
Ни test, ни calibration не используются при fit или monitoring.

92 fits: 60 primary (3 seeds ×4 providers ×5 folds),
20 paper_rows (seed42, исходные строки, диагностический overlap),
12 sensitivity (seed42/fold0: LR 0.0001 /0.01 и sigmoid, каждый provider).
Конфигурация зафиксирована до получения результатов; победитель по test не выбирается.

Рабочие пороги калибруются только на benign при FPR 1% и 5%.
Train mean+3sd — отдельный заранее заданный диагностический порог.
Oracle test max F1 использует test labels отдельно для каждого режима и никогда
не является независимой оценкой реального общего детектора.

Для сопоставимого F1 используется 201 malicious +470 benign (29.955%).
Дополнительно считаются full_flows, unique_groups и complete_flows.
F1/PR-AUC/accuracy full_flows не сравниваются с 30%-mix статьи.
MC и SC оцениваются отдельно. Scores разных моделей не объединяются в pooled AUC.

Benign FPR primary относится к уникальным raw32-группам.
benign_fpr_original_multiplicity сохраняет исходную повторяемость выбранных test-групп.
Attack full_flows recall сохраняет повторяемость attack строк.
Для score lookup используются только точные исходные float64-векторы.
Conditional duplicate-cluster bootstrap (500 повторов) не учитывает неизвестные captures.
Fold/seed min/max — разброс, не независимый confidence interval.

## Команды

Запускать из рабочей папки, указанной выше. Все выходные папки должны быть новыми.

1. Проверка кода (около 7 секунд):

    bash scripts/python_replication.sh -m unittest discover -s tests -v

Вход: код и синтетические fixtures. Оценка: OK/FAILED в терминале; прошло 90 тестов.

2. Аудит исходного ZIP (несколько секунд, обычно RAM менее 1 GB):

    bash scripts/python_replication.sh scripts/18_author16_replication.py audit --output reports/author16_replication_repeat/archive_audit

Вход: data/external/monroy_arxiv2310_v6/author_dataset_v6.zip.
Выход: audit.json, file_counts.csv, row_index.parquet.
Проверить CRC, SHA256, 416853 строки, 16 признаков, counts/missing/duplicates.

3. Smoke (2 fits ×2 эпохи, обычно 10–30 секунд):

    bash scripts/python_replication.sh scripts/18_author16_replication.py smoke --output reports/author16_smoke_repeat

Вход: тот же ZIP и configs/author16_replication.json.
Выход: пробные models/metrics; эти числа не использовать как научный результат.

4. Основная серия (здесь 182 секунды, один численный поток CPU):

    bash scripts/python_replication.sh scripts/18_author16_replication.py run --output results/author16_replication_repeat

Вход: ZIP и config. Ориентир RAM 1–2 GB, около 150 MB для результатов и отчётов.
Выход: frozen_plan.json, environment.json, membership_*.csv, 92 модели и preprocessing,
scores.npz, *_score_index.parquet, ROC, metrics.csv, pair/seed/subset_summary.csv.
Оценка: execution_summary.json должен содержать fits92, primary_overlap_runs0.
Основные показатели: отдельные SC/MC recall, benign FPR, F1 paper_prevalence,
ROC-AUC, class counts, conditional CI и fold/seed spread.

5. Повторная проверка моделей и отчёт (обычно десятки секунд):

    bash scripts/python_replication.sh scripts/19_analyze_author16.py --study results/author16_replication_repeat --report reports/author16_replication_repeat

Требует результатов шага4 и archive_audit шага2.
Выход: REPORT_RU.md, analysis/*.csv/json/png.
Восстанавливает четыре заранее указанные модели и проверяет их scores/scaler/membership.
Папка analysis должна быть новой; существующие отчёты не перезаписываются.
При чтении CSV-порогов использовать pandas float_precision="round_trip".

## Что нужно для продолжения

Для анализа повторного запуска: REPORT_RU.md, audit.json, file_counts.csv,
execution_summary.json, frozen_plan.json, pair/seed/subset_summary.csv,
sensitivity_summary.csv, exact_unique_recall.csv, artifact_replay.csv и tests logs.

Для multi-flow нужны PCAP или точные абсолютные timestamps с client/capture IDs,
сопоставимые benign/malicious captures и происхождение записей.
В этих CSV time согласуется с duration, абсолютных timestamps нет.
Нет отдельных SC-RW/proxy/CIRA16 файлов и DGA-family IDs.
Поэтому основной multi-flow эксперимент по этому архиву не запускается.
