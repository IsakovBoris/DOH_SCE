# Multi-flow: протокол и команды PyCharm

Состояние на 18 октября 2026: код подготовлен, 145 тестов проходят, TensorFlow pipeline проверен на синтетическом примере. Основной эксперимент на CIRA ещё не запускался. В имеющихся трёх ZIP нет подтверждённого benign DoH. Подробный аудит — `reports/multiflow_preparation_20261018/cira_pcap_inventory/REPORT_RU.md`.

## 1. Рабочая папка и среда

Откройте Terminal в PyCharm и выполните:

```bash
cd /Users/Boris/Downloads/DIPLOMA/enviroment_pycharm/project
bash scripts/python_replication.sh scripts/00_check_environment.py
```

Все следующие команды запускаются из этой папки. Вход — существующая `.venv-ae-replication-arm64` и установленные зависимости; результат — версии в терминале. Обычно 2–10 секунд, менее 1 GB RAM, GPU не нужен. Обёртка ограничивает численные библиотеки одним потоком и сохраняет runtime/cache/tmp внутри проекта. Если среда отсутствует, используйте существующую инструкцию `docs/AUTOENCODER_REPLICATION_RU.md`; зависимости зафиксированы в `requirements.ae-replication.lock.txt`. Новый exporter не требует NFStream, tshark или установки дополнительного packet parser.

Для отдельных новых результатов объявите имя запуска:

```bash
RUN_ID=$(date +%Y%m%d_%H%M%S)
mkdir -p "reports/multiflow_user_${RUN_ID}"
```

Входов нет; результат — новая папка `reports/multiflow_user_<дата>`. Менее секунды и почти без ресурсов. Сохраните эту сессию терминала: последующие команды используют `RUN_ID`. При повторении используйте новое имя: scientific outputs не перезаписываются.

## 2. Тесты перед обработкой данных

```bash
bash scripts/python_replication.sh -m unittest discover -s tests -v > "reports/multiflow_user_${RUN_ID}/unit_tests.log" 2>&1
```

Вход — код и синтетические test fixtures, без обучения на CIRA или авторских CSV. Выход — `unit_tests.log`; в конце должны быть `Ran 145 tests` и `OK` для текущей версии. Измеренное время тестов 6.301 s; с запуском среды обычно 10–30 s, ориентировочно 0.5–2 GB RAM. Предупреждения protobuf о будущем Python 3.14 не означают провал на используемом Python 3.12.

## 3. Проверка конкретного PCAP внутри ZIP без распаковки

```bash
bash scripts/python_replication.sh scripts/21_export_temporal_pcaps.py inspect \
  --capture data/external/PCAPs/MaliciousDoH-dns2tcp-Pcap-001_600.zip \
  --zip-member 'dns2tcp_tunnel_1111_doh1_2020-03-31T21:54:32.055088.pcap' \
  --max-packets 5000 \
  --output-dir "reports/multiflow_user_${RUN_ID}/dns2tcp_inspection"
```

Вход — уже имеющийся ZIP и точное имя member. Выход — `dns2tcp_inspection/inspection.json`. Обычно 1–10 s, менее 300 MB RAM. Проверять `strict_issues`, `packets_read`, `timestamp_tick_ns`, `ip_endpoints`, `first_packet_utc`, `last_packet_utc`, `container_complete`. `ready:false` здесь правильно: ограниченное чтение не является научной проверкой пригодности, полным CRC audit или доказательством независимости captures. Имя member с временем не заменяет packet timestamp.

## 4. Полный программный self-check без реальных данных

```bash
bash scripts/python_replication.sh scripts/22_compare_multiflow.py \
  --config configs/multiflow_experiment.json \
  --synthetic-self-check \
  --output-dir "reports/multiflow_user_${RUN_ID}/synthetic_self_check"
```

Вход — явно сгенерированные искусственные captures, создаваемые только для проверки software. Выход — модели, manifest/records fixture, окна, калибровка, exposure, summary и paired bootstrap внутри новой папки. Обычно 10–60 s, 0.5–2 GB RAM, десятки MB диска, GPU не нужен. В `summary.json` обязательны `status:synthetic_self_check`, `research_data:false`, `fitting_performed:true`; должно быть 13 методов. Числа качества из этого каталога не использовать в дипломе как результат на CIRA. Synthetic override: 1 epoch и 10 IF trees вместо исследовательских 30 epochs/300 trees.

## 5. Что получить до реального экспорта

Добавьте оригинальный benign CIRA PCAP/ZIP браузерного DoH из Chrome/Firefox в `data/external/PCAPs/`. Для существующего двухинструментального пилота нужен Cloudflare: этот provider общий для доступных dns2tcp и dnscat2. Предпочтительно тот же resolver `1.1.1.1`; benign `104.16.*` требует явного описания различий endpoints. Iodine Cloudflare нужен для расширения до трёх инструментов. Не подменять benign файлами dnscat2 `txt-baseline`: 232 пустых, восемь непустых не подтверждены как DoH.

Нужны не только имена файлов:

- происхождение PCAP и роль наблюдаемого client/proxy;
- точные интервалы наблюдения с timezone и подтверждение непрерывности захвата; первые/последние client packets показывают активность, а не автоматически exposure;
- принадлежность файлов общему запуску/контроллеру/исходному capture, включая одновременные hosts и нарезанные части;
- labels сценария, provider, режим и сведения об augmentation/повторном экспорте;
- заранее назначенные capture-disjoint train/validation/test. Все связанные captures остаются вместе.

Если controller logs отсутствуют, можно документировать консервативные группы общего происхождения на основе проверяемых источников. Неизвестную независимость нельзя объявить подтверждённой. Если в результате остаётся одна группа, нужны новые независимые захваты; дробление одного файла не увеличивает число независимых повторов. Минимум для formal runner — benign в train/validation/test и минимум две независимые test-группы каждого класса. Это технический минимум, а не гарантия надёжной статистики; желательно существенно больше captures и часов benign monitoring.

## 6. Sidecar и унифицированный экспорт — после получения доказательств

`configs/multiflow_capture_plan.json` — пустой план, его текущая заметка про отсутствие PCAP устарела после добавления архивов; он не является готовым sidecar. Актуальный состав описан в отчёте CIRA. Создайте отдельный `configs/cira_multiflow_verified.json` с `captures` и документированными полями. Точный контракт находится в `src/doh_detection/temporal.py::MANIFEST_COLUMNS`, требования exporter — в `export_pcaps`.

Каждая запись должна содержать: `path`, `capture_id`, `client_id`, `client_ip`, `resolvers` вида `[{"ip":"1.1.1.1","ports":[443]}]`, явные monitoring bounds, split, source_dataset, provider, family, binary_label, independent_capture_id, augmentation_origin_id/status, comparison_group, traffic_regime, review_status/reviewed_by/reviewed_at_utc, а также пути к подлинным client/independence/augmentation/label/regime evidence. Все evidence и capture paths остаются внутри проекта. `review_status:verified` выставляется после содержательного review; наличие текстового файла само по себе не доказывает достоверность. Exporter вычисляет SHA256 и packet/connection evidence самостоятельно.

Exporter принимает исходный PCAP/PCAPNG как `path`; ZIP members сначала следует извлечь в отдельную новую папку `data/external/cira_selected/` только после выбора captures. Исходный ZIP сохраняется. Не нужно распаковывать все 1800 файлов. Текущий полный набор занимает 2.865 GB после распаковки; оставляйте запас минимум 5 GB на результаты, среду и временные файлы.

Команда ниже условная: требуемого verified sidecar пока нет, поэтому сейчас её выполнять нельзя.

```bash
bash scripts/python_replication.sh scripts/21_export_temporal_pcaps.py export \
  --config configs/cira_multiflow_verified.json \
  --output-dir "data/temporal/cira_${RUN_ID}"
```

Вход — выбранные исходные PCAP и проверенный sidecar. Выход — `records.parquet`, `censored_records.parquet`, `manifest.csv`, `audit.json`. Для пилота 10–100 MB ориентир секунды–минуты, 0.5–2 GB RAM; для всех 2.865 GB — минуты–десятки минут и несколько GB RAM/диска, без гарантии: finished records и generation identities хранятся в памяти. Сначала используйте небольшой поднабор. Проверить `strict_issues`, `errors`, `record_count`, `censored_record_count`, SHA, closure counts. Экспорт не обучает модель; `ready:false` в export audit сохраняется до отдельной проверки. Exit 2 означает blocker, который нельзя обходить ручным переименованием status.

## 7. Проверка temporal readiness — без обучения

```bash
bash scripts/python_replication.sh scripts/09_prepare_temporal.py \
  --manifest "data/temporal/cira_${RUN_ID}/manifest.csv" \
  --records "data/temporal/cira_${RUN_ID}/records.parquet" \
  --output-dir "reports/multiflow_user_${RUN_ID}/readiness"
```

Вход — результаты шага 6. Выход — `readiness/readiness.json`. Обычно секунды–минуты, включая повторный SHA capture-файлов, RAM пропорциональна flow table. Требуется `ready:true`, пустой `errors`, содержательное рассмотрение `warnings`. Этот флаг проверяет машинный контракт; он не заменяет review доказательств независимости, monitoring и labels. При false исправлять источник/metadata, а не выключать проверку. `--skip-capture-hash` никогда не даёт readiness.

## 8. Реальное сравнение — только после готовности

```bash
bash scripts/python_replication.sh scripts/22_compare_multiflow.py \
  --config configs/multiflow_experiment.json \
  --manifest "data/temporal/cira_${RUN_ID}/manifest.csv" \
  --records "data/temporal/cira_${RUN_ID}/records.parquet" \
  --output-dir "results/multiflow_cira_${RUN_ID}"
```

Вход — единая reviewed temporal dataset, неизменный план и split. Выход — отдельная папка моделей и результатов. Для небольшого пилота ориентир 5–30 минут, 1–4 GB RAM, CPU достаточно; на больших таблицах время/память может быть существенно выше. Измерений полного CIRA запуска пока нет, поэтому это оценки, а не обещание. Параметры: benign-only AE 16→62→9→62→16, Dense/BN/ReLU, linear output, Adam LR 0.001, batch32, 30 фиксированных эпох, последний checkpoint; behavior IF 300 trees, seed42, один поток. Порог каждого метода — benign validation, целевой бюджет 1 false alert/client-hour. Большой поток коротких flows увеличивает число flow decisions; именно поэтому один FPR без exposure недостаточен.

Методы: один flow AE; max/mean/alert_fraction frozen aggregation для 10/30/60 s; behavior-window IF для 10/30/60 s. Первичное окно 30 s зафиксировано, остальные — sensitivity. Train-only imputation/scaling и выбор доступных behavior features; labels/host/provider/IDs не входят в модель. Одинаковый для всех методов complete horizon, кратный LCM окон (60 s), с учётом пустых окон. Подготовка окон использует только завершённые записи, доступные к decision time.

`--allow-pilot` разрешает только явно помеченный малый test по числу групп. Он не снимает требования provenance, timestamps, benign training/calibration, capture isolation или evidence. Не используйте его как способ обойти плохую разметку.

## 9. Как читать результат

- `summary.json`: status, class counts, по каждому методу `point`, интервалы и `by_attack_family`. Главные показатели — false alerts/client-hour и capture-client detection rate; дополнительно benign decision FPR и число decisions. Разные decision units не делают raw FPR между flow и window напрямую сопоставимыми.
- `calibration.json`: пороги, benign часы, фактические calibration alerts, дискретность 1/часов. Малый benign exposure не позволяет точно оценить бюджет 1/h. Ноль calibration alerts не гарантирует ноль test alerts.
- `monitoring_exposure.csv`: одинаковые часы и исключённый хвост. Сверить часы независимо от наличия flows.
- `per_capture_metrics.csv`: alerts/decisions/detected и client-hours каждого capture/client, включая нулевую активность.
- `paired_bootstrap.json`: различия относительно flow baseline при одинаковых draws независимых captures; смотреть интервал, число валидных resamples и число групп.
- `window_audits.json`, `readiness.json`, `frozen_plan.json`, `prediction_protocol.json`: отсутствие overlap, источники/хеши/версии, training и calibration membership.
- `flow_scores.parquet`, `windows_10s/30s/60s.parquet`, `alert_events.parquet`: детальный разбор и воспроизведение.

Не называть долю positive decisions в attack capture recall отдельных атакующих flows: labels сценария не устанавливают метку каждого соединения. `episode_recall` и `attack_onset_detection_delay_seconds` остаются null. First alert since monitoring start не является задержкой от начала атаки. Доверительные интервалы — cluster bootstrap independent_capture_id, 500 повторов, условно на одной fitted модели; малое число captures даёт нестабильные интервалы, вырожденный CI не доказывает нулевую неопределённость.

## 10. Что прислать для следующего анализа

Сейчас: названия/размеры добавленных benign Cloudflare ZIP/PCAP, источник и доступные сведения о сессиях/monitoring; затем `inspection.json` и intake evidence. Не отправляйте весь многогигабайтный архив в чат, достаточно локального пути.

После review/export: `audit.json`, `manifest.csv`, `readiness.json`, перечень provenance evidence и class/capture counts. После разрешённого реального запуска: `summary.json`, `calibration.json`, `monitoring_exposure.csv`, `per_capture_metrics.csv`, `paired_bootstrap.json`, `frozen_plan.json`, `prediction_protocol.json`, `window_audits.json` и лог. Scores/windows и модели нужны для углублённого разбора ошибок, но необязательны для первого заключения.

## 11. Границы выводов

Own16 exporter — новый единый schema, не реконструкция неизвестного авторского NFStream16. Предыдущая author16 репликация остаётся отдельным reference и не переобучалась. Байтами считаются наблюдённые IP total lengths, включая headers/ACK/retransmissions; это не объём уникальных application data. TLS не расшифровывается, число DoH requests неизвестно. Completion rate не равен connection-start rate; completed-flow byte sums не являются настоящими packet-in-window счётчиками. EOF/midstream/single-FIN/safety-censored соединения исключаются, поэтому необходим анализ доли и class-dependent censoring. DGA Multiple Connections по CIRA tunnel captures не подтверждается. Cross-provider и cross-dataset остаются отдельными протоколами с самостоятельным benign целевого окружения.
