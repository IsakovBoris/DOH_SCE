# Протокол репликации Autoencoder Monroy et al.

Источник: [arXiv:2310.11325v1](https://arxiv.org/html/2310.11325v1), разделы V–VII и Table II. Проверено18 октября2026.

Опубликовано: TensorFlow,16 NFStream признаков, encoder[16,62,9] и зеркальный decoder; Adam LR0.001, MSE, batch32,30 эпох; масштаб[0,1] и Batch Normalization. Пять benign-источников: AdGuard,Google,Quad9,Cloudflare/browser,Cloudflare/proxy; по2350 flows,5-fold1880/470;30 сочетаний источника и атак с30% malicious. Атаки: DGA SC/SC-RW/MC,dns2tcp,dnscat2,iodine. Пороги исследуются через ROC; архитектуры ранжируются по detection F1.

Не определены имена/порядок16 признаков, NFStream версия/сегментация, activations, размещение/параметры BN, fit scaler, clipping, seeds, splits, complete Adam config, независимость выбора архитектуры/порога от итоговой оценки. Дефолты современной библиотеки не подтверждают настройки авторов.

Reference30: название Dns-over-https traffic data,2023, без URL. Точная авторская Kaggle-страница и Autoencoder-код не идентифицированы. В обычных URI annotations локального PDF и распакованных Flate streams18 уникальных URI, без Kaggle. GitHub URI относится к baderj/domain_generation_algorithms, не Autoencoder. Скан ограничен и не заменяет полный PDF parser. После разрешённого повторного запроса public Kaggle API получены HTTP200 по4 запросам dns-over-https,DoH traffic,Monroy,Wahlstedt. Точный авторский набор среди результатов не идентифицирован; поиск не является исчерпывающим. Отсутствие/удаление артефактов не доказано.

[Zenodo3906526](https://zenodo.org/records/3906526) содержит заимствованный авторами benign Vekshin и PCAP, но покрывает лишь часть исходников. [Контакт автора](https://www.wichita.edu/profiles/academics/engineering/ECE/01_Faculty/Salinas-Sergio.php). Сообщения не отправлялись.

Canonical29 сохраняет DoHLyzer таблицы. Выбирать16 похожих колонок и называть их NFStream16 нельзя: отличаются статистики, направления, packet accounting и сегментация.

Текущий эксперимент называется **контролируемой адаптацией опубликованных настроек на canonical29**. Сеть[29,62,9,62,29], если не изменяется число входов; ReLU/linear и Dense→BN→activation — явные предположения. Все версии и конфигурации сохраняются. Scalers fit только на train, BN statistics update только training=True. Calibration и checkpoint selection разделены по группам. Новый pipeline не оценивает final test и external unseen.

**original_replication_ready=false.** Нужны авторские16-признаковые таблицы либо PCAP с документированными extraction settings, schema, provenance пяти benign-источников и режимов DGA, код/activations/BN/scaler, splits/seeds и threshold selection. Без них возможна частичная адаптация с указанными предположениями.

Первичная документация: [BN](https://www.tensorflow.org/api_docs/python/tf/keras/layers/BatchNormalization),[Dense](https://www.tensorflow.org/api_docs/python/tf/keras/layers/Dense),[Adam](https://www.tensorflow.org/api_docs/python/tf/keras/optimizers/Adam). Используемые значения BN momentum0.99/epsilon0.001, Adam betas0.9/0.999 иepsilon1e-7 являются настройками нашей реализации.
