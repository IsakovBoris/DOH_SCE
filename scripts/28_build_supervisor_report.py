#!/usr/bin/env python3
"""Create the unified supervisor overview from frozen scientific artifacts."""
from pathlib import Path
import csv,json,os
ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/"reports/supervisor_package_20261018"
os.environ["MPLCONFIGDIR"]=str(ROOT/".runtime/matplotlib-supervisor")
os.environ["MPLBACKEND"]="Agg"
from xml.sax.saxutils import escape
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image,Preformatted,KeepTogether
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.enums import TA_LEFT,TA_CENTER
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.pagesizes import A4

E=WORK/'staging/DoH_Research/evidence'
OUT=ROOT/'deliverables/supervisor_20261018'
OUT.mkdir(parents=True,exist_ok=True)
FIG=WORK/'figures';FIG.mkdir(parents=True,exist_ok=True)
font=Path('/System/Library/Fonts/Supplemental')
pdfmetrics.registerFont(TTFont('ArialResearch',str(font/'Arial.ttf')))
pdfmetrics.registerFont(TTFont('ArialResearchBold',str(font/'Arial Bold.ttf')))
pdfmetrics.registerFontFamily('ArialResearch',normal='ArialResearch',bold='ArialResearchBold',italic='ArialResearch',boldItalic='ArialResearchBold')
NAVY=colors.HexColor('#12314A');TEAL=colors.HexColor('#087F8C');MUTED=colors.HexColor('#536779');RED=colors.HexColor('#B54048');PALE=colors.HexColor('#EEF4F7');GOLD=colors.HexColor('#B97516')
W,H=A4;WIDTH=W-96
styles=getSampleStyleSheet()
styles.add(ParagraphStyle(name='BodyR',fontName='ArialResearch',fontSize=10.3,leading=15,spaceAfter=9,textColor=NAVY))
styles.add(ParagraphStyle(name='SmallR',fontName='ArialResearch',fontSize=8.5,leading=12,spaceAfter=7,textColor=MUTED))
styles.add(ParagraphStyle(name='TitleR',fontName='ArialResearchBold',fontSize=23,leading=29,spaceAfter=15,textColor=NAVY))
styles.add(ParagraphStyle(name='SubR',fontName='ArialResearchBold',fontSize=12.3,leading=17,spaceAfter=9,textColor=TEAL))
styles.add(ParagraphStyle(name='TableR',fontName='ArialResearch',fontSize=8.8,leading=12,textColor=NAVY))
styles.add(ParagraphStyle(name='TableHeadR',fontName='ArialResearchBold',fontSize=8.8,leading=12,textColor=colors.white))
styles.add(ParagraphStyle(name='CoverR',fontName='ArialResearchBold',fontSize=33,leading=41,spaceAfter=20,textColor=NAVY))
styles.add(ParagraphStyle(name='BigR',fontName='ArialResearchBold',fontSize=22,leading=29,textColor=TEAL))
styles.add(ParagraphStyle(name='CodeR',fontName='Courier',fontSize=8.4,leading=12,spaceAfter=9,textColor=NAVY))
S=[];page_count=0

def load(name):return json.loads((E/name).read_text())
def rows(name):return list(csv.DictReader((E/name).open()))
def P(text,style='BodyR'):return Paragraph(escape(str(text)),styles[style])
def para(text,style='BodyR'):S.append(P(text,style))
def heading(text):para(text,'SubR')
def page(title,kicker=None):
 global page_count
 if page_count:S.append(PageBreak())
 page_count+=1
 if kicker:para(kicker.upper(),'SmallR')
 para(title,'TitleR')
def table(data,widths=None):
 data=[[P(value,'TableHeadR' if i==0 else 'TableR') for value in row] for i,row in enumerate(data)]
 t=Table(data,colWidths=widths or [WIDTH/len(data[0])]*len(data[0]),hAlign='LEFT',repeatRows=1)
 t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),NAVY),('VALIGN',(0,0),(-1,-1),'TOP'),('LEFTPADDING',(0,0),(-1,-1),8),('RIGHTPADDING',(0,0),(-1,-1),8),('TOPPADDING',(0,0),(-1,-1),7),('BOTTOMPADDING',(0,0),(-1,-1),7),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,PALE]),('LINEBELOW',(0,0),(-1,0),.7,TEAL)]))
 S.extend([t,Spacer(1,10)])
def picture(name,width=WIDTH,height=None):
 im=Image(str(FIG/name))
 if height is None:height=width*im.imageHeight/im.imageWidth
 im.drawWidth=width;im.drawHeight=height;S.extend([im,Spacer(1,8)])
def pct(v,d=2):return f"{100*float(v):.{d}f}%"
def integer(v):return f"{int(v):,}".replace(',',' ')

main=load('main_metrics.json');rf=main['random_forest'];loto=load('loto_metrics.json');sens=load('threshold_sensitivity.json');summary=load('project_summary.json');candidate=rows('rf_optimization_candidates.csv');providers=rows('author16_provider.csv');counts=json.loads((E.parent/'data/processed/canonical_flows.summary.json').read_text())
page('Обнаружение вредоносного DoH-трафика','Ознакомительный отчет / исследовательский проект')
para('Данные, код, воспроизводимость и результаты экспериментов','SubR')
S.append(Spacer(1,22))
para('Как меняется качество детектора, когда после обучения на известных инструментах ему предъявляют неизвестные атаки?','CoverR')
S.append(Spacer(1,10))
table([['379 015 flows','29 признаков','10 семейств атак'],['Один canonical dataset','Три baseline-модели','Known / unseen проверки']],[WIDTH/3]*3)
heading('Главный результат')
para('Random Forest обнаруживает 99,97% известных CIRA-атак при benign FPR 0,71%. Перенос на неизвестные атаки неоднороден: recall dnstt составляет 24,96%, Zloader - 70,00%.')
para('Отдельная репликация Autoencoder на авторских данных дала медиану F1 0,9840. Она охватывает 8 из 30 сочетаний статьи и не эквивалентна эксперименту на canonical29.')
para('Срез проекта: 18 октября 2026. Подготовлено для обсуждения с научным руководителем. Все результаты взяты из сохраненных запусков; планируемые этапы отмечены отдельно.','SmallR')

page('Что сделано и что пока не доказано','1 / Картина проекта')
para('DoH (DNS-over-HTTPS) передает DNS-запросы внутри HTTPS. Проект исследует обнаружение вредоносных DNS-туннелей и DGA-трафика по статистическим признакам зашифрованных соединений. Flow - запись об одном сетевом потоке; multi-flow объединяет несколько потоков клиента за временное окно.')
para('Исследование разделено на три линии: проверка канонической таблицы; обнаружение известных и неизвестных атак; отдельная репликация публикации в ее пространстве признаков.')
para('Recall - доля обнаруженных атак. Benign FPR - доля нормальных потоков, ошибочно отмеченных как атаки. Эти метрики рассматриваются вместе, отдельно для каждого семейства.','SmallR')
table([['Направление','Состояние и вывод'],['Canonical dataset','Собран и исторически точно сопоставлен предоставленным CSV. Проверка сборки не доказывает истинность исходной разметки.'],['Основной flow-level эксперимент','RF, AE и IF оценены на одинаковых test rows; рабочие пороги калибруются по benign.'],['Неизвестные инструменты','Выполнены внешняя HKD-проверка и три CIRA leave-one-tool-out эксперимента.'],['Репликация Autoencoder','На author16 получено высокое качество для доступного подмножества; точная репликация всех сочетаний не заявляется.'],['Улучшения RF','Восемь вариантов проверены; внутренний FPR-критерий не пройден. Исходный baseline сохранен.'],['Multi-flow','Реализован и протестирован код, но основного эксперимента на реальных последовательностях нет.'],['Добавление dnstt в train','Согласованный следующий этап. Еще не выполнен.']],[135,WIDTH-135])
heading('Практическая цель следующего этапа')
para('Проверить, может ли модель выучить проблемное семейство после получения его примеров, и улучшает ли это обнаружение остальных неизвестных атак. Результат на добавленном семействе будет оценкой известной атаки, а не zero-shot переноса.')

page('Канонический набор данных','2 / Состав и происхождение')
para('379 015 строк: 19 807 benign и 359 208 malicious. Benign составляет около 5,23%; поэтому высокая pooled accuracy или precision может скрывать пропуски отдельных атак.')
data=[['Источник','Семейство','Flows','Роль']]
for f,n in counts['family_counts'].items():
 source='CIRA' if f in ['normal','dns2tcp','dnscat2','iodine'] else ('Tunnel-HKD' if f in ['dnstt','tcp-over-dns','tuns'] else 'DGA-HKD')
 data.append([source,f,integer(n),'benign' if f=='normal' else ('known' if source=='CIRA' else 'unseen')])
table(data,[100,140,90,WIDTH-330])
para('Схема: 29 численных traffic features, пять metadata-полей и четыре annotations. Адреса, порты, timestamps, family и dataset не подаются модели как признаки. Они используются для учета происхождения, группировки и оценки.','SmallR')
para('Авторские 16-feature CSV рассматриваются отдельно: совпадение названий некоторых характеристик не устанавливает эквивалентность extractor, направлений, timeouts и packet accounting.')

page('Качество данных и защита от утечек','3 / Что проверяет аудит')
heading('Проверенная сборка')
para('Исторический аудит подтвердил точное соответствие всех 379 015 канонических строк выбранным исходным CSV по принятому правилу сборки. SHA256 фиксирует непрерывность файлов. Это не является независимой проверкой upstream labels и условий генерации.')
heading('Повторы и пропуски')
para('В canonical сохранены исходные значения и повторяемость. В трех HKD tunnel families 105 160 строк соответствуют 5258 точным профилям, каждый повторен 20 раз. Эти повторы нельзя считать 20 независимыми клиентами или captures.')
para('Сохранены 690 missing cells в 345 rows; в канонической таблице нет бесконечных значений. Сентинелы и экстремальные rates исследовались отдельно; замена и imputation, когда применяются, обучаются только на train.')
heading('Групповые и фактические inputs')
para('Связанные session/profile components целиком остаются в одном partition. Дополнительно проверяются фактические float32 vectors после preprocessing: их совпадения между train, selection, calibration и test блокируют обучение.')
heading('Граница достоверности')
para('Session IDs - исследовательская группировка, а не подтвержденные независимые acquisition runs. Неизвестные связи augmentation могут сохраняться. Confidence intervals условны на наблюдаемой группировке и fitted модели.')
para('Три исходных HKD ZIP позднее отсутствуют в рабочем проекте. Историческая проверка canonical остается сохраненным доказательством, но повторить source-to-canonical comparison только по передаваемому пакету нельзя. Raw PCAP и исходные большие CSV-архивы не включены.','SmallR')

page('Протокол основного эксперимента','4 / Train - selection - calibration - test')
table([['Часть','Использование'],['Original train','188 745 CIRA rows до балансировки. RF: 14 033 normal + 14 033 известных malicious. AE/IF: только 14 033 normal.'],['Validation selection','1512 benign rows для model selection; известные attack development rows используются только в специально описанных сериях.'],['Validation calibration','1445 отдельных benign rows для рабочего порога; attack test не выбирает порог.'],['Общий test','149 825 rows: 37 636 известных CIRA attacks, 2817 CIRA benign и 109 372 внешних attacks.']],[145,WIDTH-145])
heading('Принципы сравнения')
para('Train-only preprocessing. RF обучается с балансировкой классов и почти равным числом примеров известных семейств. AE и IF обучаются только на benign; их нельзя описывать как обученные на известных атаках.')
para('Целевой empirical calibration FPR - 1%. Предсказание positive при score > threshold. Для основного RF threshold = 0,1775; фактический test FPR = 20 / 2817 = 0,71%.')
para('Для всех трех моделей test rows совпадают. Изменения representations и float32 conversion дополнительно проходят проверку пересечений.')
heading('Как называть результат')
para('Этот benchmark уже исследовался в проекте. Повторное обучение дает воспроизводимый основной development-анализ, но не создает новый слепой test. Внешний HKD тест одновременно меняет семейство атаки и dataset.')

page('Результаты трех baseline-моделей','5 / Одинаковый test, разные принципы обучения')
picture('models.png')
data=[['Модель','Known recall','HKD tunnels','DGA','Benign FPR']]
for name,label in [('random_forest','Random Forest'),('autoencoder','Autoencoder'),('isolation_forest','Isolation Forest')]:
 r=main[name];data.append([label,*[pct(r['endpoints'][key]['recall']) for key in ['known_CIRA','unseen_tunnel_tools','DGA']],pct(r['benign_reference']['false_positive_rate'])])
table(data,[125,95,95,80,WIDTH-395])
para('RF сохраняется как основной supervised baseline. Низкие показатели one-class моделей на canonical29 не означают, что Autoencoder вообще непригоден: далее показан отдельный результат на настоящих author16 данных.')
para('Benign reference во всех HKD endpoints - CIRA. Независимого HKD benign нет, поэтому target-HKD FPR неизвестен. Это внешняя проверка переноса, а не полноценный cross-dataset эксперимент с обоими классами.','SmallR')

page('Семейства, которые скрывает среднее','6 / RF per-family результаты')
picture('families.png')
data=[['Семейство','Attack rows','Recall','Conditional 95% CI']]
for f in ['dnstt','Zloader','tcp-over-dns','tuns']:
 row=rf['by_family'][f];u=row['recall_uncertainty'];data.append([f,integer(row['attack_rows']),pct(row['recall']),pct(u['ci_lower'])+' - '+pct(u['ci_upper'])])
table(data,[115,95,95,WIDTH-305])
para('Все семьи используют одни и те же 2817 CIRA benign rows. Показатели flow weighted: исходная повторяемость HKD сохраняет свой вес. Bootstrap пересэмплирует связанные группы, не отдельные независимые пакеты. Вырожденный CI у 100% recall не доказывает нулевую population uncertainty.','SmallR')

page('Рабочий порог меняет обнаружение','7 / Компромисс recall и false positives')
picture('tradeoff.png')
data=[['Threshold','Benign FPR','dnstt recall','Zloader recall']]
for key in ['validation_p99','validation_p97.5','validation_p95']:
 row=sens[key];data.append([str(row['threshold']),pct(row['benign_fpr']),pct(row['recall']['dnstt']),pct(row['recall']['Zloader'])])
table(data,[105,110,135,WIDTH-350])
para('Пороги заранее получены из benign validation. Снижение порога до 0,095 дает recall dnstt 93,79% и Zloader 94,15%, но test FPR возрастает до 2,31%: 65 false positives вместо 20 на тех же 2817 benign flows.')
para('Для dnstt ROC-AUC = 0,9879, для Zloader = 0,9937 против CIRA benign. Ранжирование остается сильным, но приемлемая рабочая точка зависит от допустимых ложных тревог. Улучшение recall ценой FPR не считается улучшением модели при прежнем бюджете.')

page('Неизвестный инструмент внутри CIRA','8 / Leave-one-tool-out')
data=[['Исключенный tool','Attack rows','Recall','Benign FPR','Benign rows']]
for f in ['dns2tcp','dnscat2','iodine']:
 r=loto[f]['endpoints']['fold_held_out_tool'];data.append([f,integer(r['attack_rows']),pct(r['recall']),pct(r['benign_fpr']),integer(r['benign_rows'])])
table(data,[120,95,90,100,WIDTH-405])
heading('Что исключалось')
para('Полное семейство атаки и все связанные с ним components исключаются из train и validation. RF обучается на normal и двух остальных CIRA-инструментах. Held-out tool проверяется только в test.')
heading('Что проверяется')
para('Так можно оценить неизвестный инструмент без одновременной смены dataset. Главный endpoint - fold_held_out_tool; pooled score содержит также знакомые атаки и не заменяет эту оценку.')
heading('Чего эти числа не доказывают')
para('Высокий recall трех исключенных CIRA tools не доказывает перенос на HKD. Между folds отличаются benign reference и пороги. Folds не являются независимыми повторениями acquisition runs, а capture dependence остается неизвестной.')
para('Сравнивать нужно recall вместе с FPR и числом групп. Например, при исключенном iodine benign FPR 1,68%, хотя calibration target был 1%. Это иллюстрирует ограниченность калибровки на конечной benign выборке.')

page('Autoencoder: отдельная репликация','9 / Canonical29 и author16 - разные задачи')
para('Попытки воспроизвести архитектуру статьи на canonical29 сопровождались диагностикой learning rate, preprocessing, нормального окружения и runtime. Сама архитектура не устранила разрыв. Затем получен авторский ZIP, что позволило провести отдельную репликацию в настоящем 16-feature пространстве.')
table([['Параметр','Доступная author16 постановка'],['Данные','416 853 rows: 31 201 benign и 385 652 DGA flows. Четыре normal providers; два DGA режима SC/MC.'],['Архитектура','16 -> 62 -> 9 -> 62 -> 16; Adam/MSE; LR0.001; batch32; 30 фиксированных epochs.'],['Splits','2350 уникальных raw32 normal groups на provider: 5 folds по1880train/470test; еще470calibration groups вне когорты.'],['Primary серия','4 providers x5 folds x3 seeds =60 fits. Дополнительные diagnostics дают92 исследовательских fits.'],['Выбор порога','Benign calibration при FPR1%; oracle test maxF1 сохраняется отдельно и не является рабочим порогом.'],['Предположения','Activation, BN details, initializer и часть training settings не восстановлены из авторского кода.']],[125,WIDTH-125])
para('Median/average колонки, численно совпадающие в данных, сохранены. Imputation и MinMax обучаются только на train, без clipping. Test и calibration не используются даже для monitoring модели.','SmallR')

page('Результат на авторских признаках','10 / Высокое качество, ограниченная репликация')
table([['Оценка','Наше доступное подмножество','Опубликованная оценка'],['Median F1','0,98401','0,99359'],['Median ROC-AUC','0,99926','Не сравнивается здесь'],['Сочетания','8:4normal sources x2DGA режима','30 сочетаний'],['Доля malicious для F1','201 malicious +470 benign:29,955%','Около30%']],[125,185,WIDTH-310])
data=[['Normal provider','SC recall','MC recall','Benign FPR','F1 SC / MC']]
for provider in ['AdGuard','Cloudflare','Google','Quad9']:
 pair={r['attack_mode']:r for r in providers if r['provider']==provider};sc=pair['DGA_SC'];mc=pair['DGA_MC']
 data.append([provider,pct(sc['recall_all']),pct(mc['recall_all']),pct(sc['fpr']),f"{float(sc['f1']):.4f} / {float(mc['f1']):.4f}"])
table(data,[100,90,90,95,WIDTH-375])
heading('Дубликаты и короткие соединения')
para('В DGA MC 58,51% дополнительных повторов. Средний recall по исходным MC flows - 98,24%, по точным уникальным векторам - 96,41%. Повторы влияют на вес результата, но не объясняют высокий recall полностью.')
para('Высокое обнаружение MC здесь не подтверждает универсальную неэффективность flow-level на коротких соединениях. Проблема зависит от трафика, признаков и постановки. Авторские CSV не содержат client/capture IDs и абсолютных timestamps для построения последовательностей.')
para('Canonical29 и author16 одновременно отличаются данными, извлечением, нормальным окружением, scaling и оценкой. Количественно приписать весь разрыв одному параметру, например learning rate, нельзя.','SmallR')

page('Попытка улучшить RF: отрицательный результат','11 / Увеличение coverage, регуляризация, relative features')
para('Восемь кандидатов выбраны заранее: balanced/weighted-all coverage xтри уровня сложности и два варианта с четырьмя относительными признаками. Каждый проверен на трех внутренних CIRA development LOTO folds; внешний HKD не выбирал конфигурацию.')
data=[['Кандидат','Worst recall','Mean benign FPR','Допуск <=1%']]
for r in sorted(candidate,key=lambda r:float(r['mean_benign_fpr'])):
 data.append([r['candidate_id'],pct(r['worst_family_recall']),pct(r['mean_benign_fpr']),'Нет'])
table(data,[220,90,115,WIDTH-425])
para('Ни один кандидат не прошел внутреннее FPR-ограничение. Минимум составил 1,57%. Вариант leaf20/depth12 оценен далее как диагностический fallback; после одного final fit он уступил baseline: dnstt24,31% против24,96%; Zloader68,41% против70%; benign test FPR0,92% против0,71%.')
para('В проблемном inner fold 463 из2334benign test rows имеют rate>1,000,000; в calibration таких rows0из2331. Две связанные группы занимают1353test rows. Это различие покрытия benign режимов; причинный вклад rates отдельно не измерялся.')
para('Исходный RF не заменен. Вся серия:24inner fits+1final,11,5минут CPU,около5MB новых результатов; candidate models не сохранялись.','SmallR')

page('Multi-flow: реализованный код и границы','12 / Эксперимент на реальных последовательностях впереди')
table([['Ветка','Что подготовлено'],['Flow-level','Единый собственный PCAP16 extractor и baseline AE; это не author NFStream16.'],['Агрегация scores','Frozen max/mean/alert_fraction для окон10/30/60s. Пустые окна остаются в exposure.'],['Behavioral model','IF на оконных completed-flow признаках; primary30s, sensitivity10/60s.'],['Время и причинность','Точные packet ticks; decision использует available_at. EOF/midstream/single-FIN и прочие censored connections исключаются.'],['Оценка','Одинаковый monitoring horizon, thresholds по benign validation, false alerts/client-hour и capture-group bootstrap.']],[130,WIDTH-130])
para('Получены три CIRA ZIP с1800PCAP: dns2tcp и dnscat2. Проверены inventory, archive SHA и representative packets. Есть микросекундные timestamps; filename time с ними расходится. Внутри текущих архивов нет подтвержденного benign DoH.')
para('txt-baseline не заменяет normal:232из240файлов пустые, восемь остальных не подтверждены как DoH. Недостаточно оснований для независимых capture/session groups, monitoring exposure и DGA Multiple Connections ground truth.')
para('Software pipeline прошел synthetic E2E, но научного результата multi-flow на реальных последовательностях нет. Completion rate не равен истинному connection-start/request rate; TLS request counts не восстанавливаются из этих признаков.','SmallR')

page('Как читать и воспроизводить код','13 / Один вход вместо десятков команд')
table([['Слой','Основные файлы'],['Данные и протокол','schema.py, split_data.py, protocols.py, canonical_verification.py'],['Обучение и оценка','preprocess.py, train.py, evaluate.py, research_metrics.py'],['Исследования','author16.py, ae_replication.py, rf_improvement.py'],['Temporal подготовка','pcap_export.py, temporal.py, multiflow_experiment.py'],['Переносимый запуск','run.py +README:overview,verify,reproduce,loto,optimize,author16']],[155,WIDTH-155])
heading('Быстрое повторение основного RF')
S.append(Preformatted(chr(10).join(['python3.12 -m venv .venv','source .venv/bin/activate','python -m pip install -r requirements.txt','python run.py verify','python run.py reproduce --require-reference']),styles['CodeR']))
para('Команды запускаются в распакованной папке DoH_Research. Окружение не передается. Один canonical Parquet и compact memberships восстанавливают исходные split/session/validation roles; модель обучается заново и сравнивается со сводными метриками. Все149825test rows сохраняются.')
para('Пакет содержит полный source code, настройки, tests и компактные evidence. Исключены PCAP, venv, caches, история сотен моделей и большие source CSV-архивы. Полное повторение optional серий создает новые результаты только по явной команде.')
para('В полном проекте пройдены191test. Focused46tests RF/relative features можно запустить через python run.py tests. SHA256 и проверка воспроизведения отделены от самих научных выводов.','SmallR')

page('Что обсудить с научным руководителем','14 / Следующий эксперимент и ограничения')
heading('Ближайший этап - расширение базы известных атак')
para('1. Сохранить текущий RF и его zero-shot результаты. Разделить dnstt по связанным группам на train/validation/test; добавить в обучение только training-часть.')
para('2. Проверить held-out dnstt как уже известную атаку; отдельно проверить прежние CIRA families, normal и все еще неизвестные Zloader/другие families. Порог остается benign-calibrated.')
para('3. При добавлении следующего семейства сохранить новые неизвестные families для отдельной оценки. Рост recall на включенном семействе не называть улучшением zero-shot generalization.')
heading('Вопросы для согласования')
para('Какой false-positive budget считать приемлемым? Является ли основной целью неизвестный tool в CIRA, внешний dataset или постепенное пополнение известных атак? Как оценивать перенос на редкие benign режимы? Какие данные нужны именно для проверки multi-flow гипотезы?')
heading('Основные источники')
refs=[('1','S. A. Salinas Monroy, A. K. Gupta, G. Wahlstedt. Detection of Malicious DNS-over-HTTPS Traffic: An Anomaly Detection Approach using Autoencoders. arXiv:2310.11325,2023.','https://arxiv.org/abs/2310.11325'),('2','UNB / Canadian Institute for Cybersecurity. CIRA-CIC-DoHBrw-2020: описание данных и генерации.','https://www.unb.ca/cic/datasets/dohbrw-2020.html'),('3','M. MontazeriShatoori, L. Davidson, G. Kaur, A. H. Lashkari. Detection of DoH Tunnels using Time-series Classification of Encrypted Traffic. IEEE Cyber Science and Technology Congress,2020.','https://www.unb.ca/cic/datasets/dohbrw-2020.html'),('4','Authors DNS-over-HTTPS Traffic Data, Kaggle version6. Опубликованная авторская ссылка и SHA256 сохранены в evidence.','https://www.kaggle.com/datasets/c476aa5f595a6534dacc6da7765f4330a9cff48f317836b89d4551f86ec0f1f7')]
for number,text,url in refs:S.append(Paragraph(escape('['+number+'] '+text)+f' <link href="{url}" color="#087F8C">Открыть источник</link>',styles['SmallR']))
para('Источники собственных чисел: evidence/main_metrics.json, loto_metrics.json, author16_provider.csv, rf_optimization_candidates.csv и verification excerpts. Исходные research reports сохранены внутри evidence/original_reports.','SmallR')

def decorate(c,doc):
 c.saveState();c.setFillColor(TEAL);c.rect(0,H-10,W,10,fill=1,stroke=0)
 c.setFont('ArialResearch',8);c.setFillColor(MUTED);c.drawString(48,H-29,'DoH Research | Обзор проекта и результатов | 18.10.2026')
 c.setStrokeColor(colors.HexColor('#CFDCE5'));c.line(48,40,W-48,40)
 c.setFont('ArialResearch',8);c.drawString(48,27,'Исследовательский срез. Выполненные результаты отделены от плана.')
 c.drawRightString(W-48,27,str(doc.page));c.restoreState()
path=OUT/'DoH_Project_Overview_RU.pdf'
if path.exists():print('Updating this task generated PDF preview')
doc=SimpleDocTemplate(str(path),pagesize=A4,rightMargin=48,leftMargin=48,topMargin=52,bottomMargin=53,title='Обнаружение вредоносного DoH-трафика: обзор проекта',author='DoH Research',subject='Canonical data, known/unseen experiments, author16 replication and research limitations')
doc.build(S,onFirstPage=decorate,onLaterPages=decorate)
from pypdf import PdfReader
reader=PdfReader(path)
texts=[page.extract_text() or '' for page in reader.pages]
checks=dict(path=str(path),pages=len(reader.pages),planned_pages=page_count,all_pages_have_text=all(len(t)>100 for t in texts),bytes=path.stat().st_size,required_claims_present=all(token in '\n'.join(texts) for token in ['379','24,96','0,984','191','dnstt']))
(WORK/'pdf_checks.json').write_text(json.dumps(checks,indent=2,ensure_ascii=False)+'\n')
print(json.dumps(checks,indent=2,ensure_ascii=False))
