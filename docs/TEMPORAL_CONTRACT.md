# Подготовка к multi-flow: контракт и ограничения

Основной multi-flow эксперимент пока не запускается. `09_prepare_temporal.py` по умолчанию создаёт только отчёт о готовности. Шаблон manifest содержит **только заголовок**: ни одной выдуманной записи наблюдения. Заполнение поля `ready` или один флаг CLI не могут разрешить подготовку: программа каждый раз проверяет manifest, файлы доказательств, контрольные суммы исходников и temporal records. Машинные проверки подтверждают согласованность; истинность ручных доказательств требует проверки исследователем.

## Три будущих варианта

1. Flow-level: существующие модели, независимо зафиксированные признаки, preprocessing и порог.
2. Агрегация их предсказаний: `score_max`, `score_mean`, `score_count`, `alert_count`, `alert_fraction`.
3. Поведение в окне: число завершённых записей, объёмы, отношение out/in, длительности, доля коротких flows; при подтверждённых `connection_id` также число соединений и интервалы поступления завершённых соединений.

Модели 2 и 3 не обучаются этой командой. `fit_window_preprocessor` — подготовленный адаптер imputer/scaler: повторяет gate, принимает исключительно TRAIN windows, выбирает доступные колонки только по train, возвращает fitted pipeline и зафиксированный список колонок. Применять `transform` к validation/test следует с тем же списком. Любой будущий детектор обучается только после подтверждения готовности данных и согласования протокола; пороги — по validation, test — однократно. Для anomaly-детектора дополнительно отбирается только benign train.

## Manifest: одна строка на capture/client

Файл `configs/temporal_manifest.example.csv` является заголовком контракта. Отдельную рабочую копию создают вне `sources/`. Не исправлять исходные данные ради прохождения gate.

| Поля | Требование |
|---|---|
| `capture_id`, `client_id` | Идентификатор записи и подтверждённого клиента. Адрес/порт не являются модельными признаками. Одинаковые адреса разных записей не объединяются. |
| `source_dataset`, `provider`, `family`, `binary_label` | Подтверждённый источник, provider, семейство, 0/1. Один client capture должен иметь однозначную метку. Смешанные временные сегменты требуют отдельного расширения разметки. |
| `split` | train/validation/test назначены **до** окон. Вся capture, связанный исходник и augmentation origin остаются в одном split. |
| `independent_capture_id`, `augmentation_origin_id` | Группы общего исходного наблюдения. Их нельзя произвольно переименовать для обхода проверки. |
| `augmentation_status` | Только `original_only`. Неизвестные и размноженные последовательности блокируются. Требуется подтверждённое восстановление оригиналов. |
| `comparison_group` | Группа сопоставимых benign и malicious записей одного dataset/provider. Продолжительность и режим захвата, клиенты и нагрузка также должны быть исследованы вручную. |
| `capture_path`, `capture_sha256` | Реальный PCAP или точный исходный экспорт и его SHA256; одинаковые файлы не могут пересекать splits. Путь абсолютный либо от корня проекта. |
| `capture_start_utc`, `capture_end_utc` | Реальный интервал наблюдения данного клиента, с timezone. Это не min/max активности: для окон без flows нужна известная длительность мониторинга. |
| `timestamp_precision` | `second` или `subsecond`; исходные minute CSV блокируются. Все starts, совпавшие с границами минут, требуют расследования и не проходят gate. |
| `timestamp_provenance` | `pcap_packet` или `flow_export_exact`; нельзя восстанавливать точность случайными секундами. |
| `timestamp_evidence`, `client_evidence`, `independence_evidence`, `augmentation_evidence`, `label_evidence`, `regime_evidence` | Пути к существующим доказательствам/протоколам; placeholder и отсутствующие файлы запрещены. Проверить packet/export semantics и направление клиента. |
| `traffic_regime` | `benign`, `tunnel`, `dga_multiple_connections`, `other_confirmed`. Имя DGA-семейства не доказывает Multiple Connections. Нужны генератор/логи/разметка, подтверждающие отдельное соединение на запрос. |
| `review_status`, `reviewed_by`, `reviewed_at_utc` | `verified`, конкретный проверивший и timestamp проверки. Самопроизвольное заполнение без исследования не создаёт доказательства. |

## Temporal records: точный экспорт, CSV или Parquet

Обязательны: `flow_id,capture_id,client_id,flow_start,flow_end,available_at,out_bytes,in_bytes,profile_group,origin_group,split`.

- Все времена содержат `Z` или явный UTC offset; `flow_start <= flow_end <= available_at`.
- `available_at` — момент доступности полной записи для решения, с учётом экспорта/timeout. Полные байты незавершённого flow использовать нельзя.
- `out_bytes` и `in_bytes` задаются относительно **подтверждённого клиента**, а не автоматически направления строки CSV.
- `profile_group` связывает идентичные профили; `origin_group` связывает повторения исходной записи. Ни одна группа не пересекает splits. Идентичные temporal byte profiles блокируются до выяснения происхождения; автоматического удаления строк нет.
- Необязательный `connection_id` должен быть подтверждён, полон и уникален в capture/client. Несколько exports одного соединения требуют проверенной reassembly; код не считает их независимыми соединениями.
- Необязательные `anomaly_score`, `is_alert` приходят из frozen flow-level модели. При scores нужен дополнительный `prediction_evidence` в manifest: путь к протоколу, подтверждающему train-only fit, отсутствие target-group в обучении и validation-only выбор порога. Создатель экспорта отвечает за доказательство, а не за словесную декларацию.

Canonical dataset не имеет этих гарантий и намеренно не преобразуется в temporal records автоматически. `TimeStamp + Duration` из округлённого CSV не восстанавливает начало соединения.

## Причинность, окна и признаки

Используются неперекрывающиеся окна, привязанные к проверенному началу наблюдения клиента. В окно `[window_start, decision_time)` входят только записи с `available_at` в этом интервале, при проверке `available_at >= flow_end`. Запись ровно на правой границе попадает в следующее окно. Последнее неполное окно исключается; число исключённых записей приводится в readiness report. Пустые полные окна сохраняются. Для новой/иной ширины окна нужны отдельные output directories; ширину нельзя выбирать по test.

`record_completion_rate` — число полных записей в секунду; `connection_completion_rate` — число подтверждённых завершённых соединений в секунду. **Это не истинная частота начала TLS-соединений.** Для start rate нужны packet/handshake события и отдельный поток причинно доступных признаков. Интервалы здесь также относятся к arrivals завершённых соединений. Из DoH flows нельзя получить число запросов без подтверждённой разметки. `out_in_ratio` при нулевом inbound — NaN с отдельным `in_bytes_zero`; imputer обучается только на train.

`select_window_model_inputs(kind='behavior'|'scores')` использует allowlist, исключая labels, family, client/capture identifiers, provider, источник и split. Их сохраняют для стратифицированной оценки. Скользящие окна и mixed-label capture пока не поддерживаются; нельзя добавлять stride меньше window без purge и нового leakage audit.

## Команды (из корня проекта)

```bash
python scripts/09_prepare_temporal.py --output-dir reports/temporal_readiness_001
```

Без данных корректный результат — `ready: false`, причины в `readiness.json`; exit 0 означает успешное **исследование готовности**, а не готовность данных.

```bash
python scripts/09_prepare_temporal.py --manifest configs/temporal_manifest.reviewed.csv --records data/temporal/exact_records.parquet --output-dir reports/temporal_readiness_002
```

Хеширование читает каждый исходный файл полностью; стоимость зависит от размера PCAP. `--skip-capture-hash` ускоряет предварительный осмотр, но всегда блокирует готовность.

Только после проверки доказательств исследователем и успешного gate:

```bash
python scripts/09_prepare_temporal.py --manifest configs/temporal_manifest.reviewed.csv --records data/temporal/exact_records.parquet --prepare --window-seconds 30 --short-flow-seconds 1 --output-dir data/temporal/prepared_001
```

Создаёт `windows.parquet`, `window_schema.json`, `readiness.json`; при блокировке пишет только readiness и завершает exit 2. Никакой основной эксперимент/модель не запускается. Каталог результата должен быть новым; существующие результаты не перезаписываются. Выходы под `sources/` запрещены. Будущая оценка должна учитывать зависимость окон в capture: доверительные интервалы через bootstrap независимых capture, false alerts per client-hour, detection delay и episode-level recall; окно не является независимым повторением опыта.

## Что остаётся получить и проверить

Точные timestamps и часы exporter; PCAP/точные экспорты benign и malicious; карта клиента и capture; оригиналы до augmentation; сопоставимость benign/malicious среды; отдельное подтверждение DGA Multiple Connections; независимые captures для train/validation/test и слепого holdout. Наличие файла PCAP само по себе не доказывает готовность этих данных.


## Guarded model adapters

`src/doh_detection/window_models.py` provides future `fit_window_detector` and
`score_window_detector` adapters for Isolation Forest or Random Forest on either
behavior features or aggregated flow scores. Fit reruns the full gate, derives causal
windows, fits imputation/scaling on training windows only, and calibrates exclusively
on benign validation windows. IF training is benign-only; RF requires both labels.
No CLI in this preparation invokes these adapters on research data. They were tested
only with explicitly synthetic unit fixtures; this is not a multi-flow result.
Capture checksum spelling is normalized before group checks; nullable missing bytes
and scores fail closed rather than disappearing in pandas sums. Evidence paths cannot
leave the selected project directory. Future statistical comparisons still need the
separate capture-disjoint protocol and reviewed readiness evidence.
