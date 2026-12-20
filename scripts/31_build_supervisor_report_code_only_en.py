#!/usr/bin/env python3
"""Create the English supervisor overview for the code-only handoff."""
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
OUT=ROOT/'deliverables/supervisor_code_only_20261020'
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
def integer(v):return f"{int(v):,}"

main=load('main_metrics.json');rf=main['random_forest'];loto=load('loto_metrics.json');sens=load('threshold_sensitivity.json');summary=load('project_summary.json');candidate=rows('rf_optimization_candidates.csv');providers=rows('author16_provider.csv');counts=json.loads((E.parent/'data/processed/canonical_flows.summary.json').read_text())
page('Detecting Malicious DoH Traffic','Research project / supervisor overview')
para('Data, code, reproducibility and experimental results','SubR')
S.append(Spacer(1,22))
para('How does a detector trained on known tools respond to previously unseen attacks?','CoverR')
S.append(Spacer(1,10))
table([['379,015 flows','29 features','10 attack families'],['One canonical dataset','Three baseline models','Known / unseen evaluation']],[WIDTH/3]*3)
heading('Main finding')
para('Random Forest detects 99.97% of known CIRA attacks at a benign false-positive rate of 0.71%. Transfer to unseen attacks varies sharply: recall is 24.96% for dnstt and 70.00% for Zloader.')
para("A separate Autoencoder replication using the authors' data achieved a median F1 of 0.9840. It covers 8 of the paper's 30 combinations and is distinct from the canonical29 experiment.")
para('Project snapshot: 18 October 2026. Prepared for discussion with the academic supervisor. All results come from saved runs; planned work is identified explicitly. Code-only handoff edition prepared on 20 October 2026.','SmallR')

page('Completed Work and Open Questions','1 / Project overview')
para('DoH (DNS-over-HTTPS) carries DNS queries inside HTTPS. This project studies the detection of malicious DNS tunnels and DGA (domain generation algorithm) traffic using statistical features of encrypted connections. A flow is a record of one network flow; multi-flow analysis combines several flows from a client within a time window.')
para("The research has three strands: validating the canonical table; detecting known and unseen attacks; and separately replicating a publication in the authors' feature space.")
para('Recall is the fraction of attacks detected. Benign FPR is the fraction of benign flows incorrectly flagged as attacks. These metrics are assessed together and separately for each attack family.','SmallR')
table([['Research strand','Status and interpretation'],['Canonical dataset','Built and historically matched exactly to the supplied CSV files. Correct assembly does not validate the original labels.'],['Main flow-level experiment','RF, AE and IF evaluated on identical test rows; operational thresholds calibrated using benign data.'],['Unseen tools','External HKD evaluation and three CIRA leave-one-tool-out experiments completed.'],['Autoencoder replication','Strong results on the available author16 subset; a complete replication of all combinations is not claimed.'],['RF improvements','Eight variants evaluated; none met the internal FPR criterion. The original baseline is retained.'],['Multi-flow','Code implemented and tested; the main experiment on real sequences has not been run.'],['Adding dnstt to training','Agreed next step; not yet performed.']],[135,WIDTH-135])
heading('Practical objective of the next stage')
para('Test whether the model can learn the difficult family once examples become available, and whether this helps detect the remaining unseen attacks. Performance on the added family will measure a known attack rather than zero-shot transfer.')

page('The Canonical Dataset','2 / Composition and provenance')
para('379,015 rows: 19,807 benign and 359,208 malicious. Benign traffic accounts for approximately 5.23%; high pooled accuracy or precision can therefore conceal missed attacks in individual families.')
data=[['Source','Family','Flows','Role']]
for f,n in counts['family_counts'].items():
 source='CIRA' if f in ['normal','dns2tcp','dnscat2','iodine'] else ('Tunnel-HKD' if f in ['dnstt','tcp-over-dns','tuns'] else 'DGA-HKD')
 data.append([source,f,integer(n),'benign' if f=='normal' else ('known' if source=='CIRA' else 'unseen')])
table(data,[100,140,90,WIDTH-330])
para('Schema: 29 numerical traffic features, five metadata fields and four annotations. Addresses, ports, timestamps, family and dataset identifiers are excluded from model inputs. They support provenance tracking, grouping and evaluation.','SmallR')
para("The authors' 16-feature CSV files are considered separately. Matching names for some statistics do not establish equivalent extractors, directions, timeouts or packet accounting.")

page('Data Quality and Leakage Controls','3 / Scope of the audit')
heading('Verified assembly')
para('A historical audit confirmed that all 379,015 canonical rows matched the selected source CSV files exactly under the adopted assembly rule. SHA256 hashes track file continuity. This is not an independent validation of upstream labels or traffic generation conditions.')
heading('Duplicates and missing values')
para('The canonical table preserves original values and multiplicities. Across the three HKD tunnel families, 105,160 rows represent 5,258 exact profiles, each repeated 20 times. These repetitions cannot be treated as 20 independent clients or captures.')
para('The table retains 690 missing cells across 345 rows and contains no infinite values. Sentinel values and extreme rates were studied separately; replacement and imputation, where applied, are fitted using training data only.')
heading('Group isolation and actual model inputs')
para('Related session/profile components remain entirely within one partition. The actual float32 vectors after preprocessing are also checked: matches across training, selection, calibration and test block training.')
heading('Limits of the evidence')
para('Session IDs are research groupings, not verified independent acquisition runs. Undocumented augmentation relationships may remain. Confidence intervals are conditional on the observed grouping and the fitted model.')
para('Three original HKD ZIP files were no longer present in the working project at a later check. The historical canonical audit remains recorded evidence, but the source-to-canonical comparison cannot be rerun from this handoff alone. Raw PCAPs and large source CSV archives are excluded.','SmallR')

page('Main Experimental Protocol','4 / Train - selection - calibration - test')
table([['Partition','Use'],['Original training set','188,745 CIRA rows before balancing. RF: 14,033 benign + 14,033 known malicious rows. AE/IF: 14,033 benign rows only.'],['Validation: selection','1,512 benign rows for model selection; known-attack development rows are used only in explicitly described studies.'],['Validation: calibration','1,445 separate benign rows for the operational threshold; attack test data do not select the threshold.'],['Shared test set','149,825 rows: 37,636 known CIRA attacks, 2,817 CIRA benign flows and 109,372 external attacks.']],[145,WIDTH-145])
heading('Comparison principles')
para('Preprocessing is fitted on training data only. RF uses balanced classes and nearly equal counts from the known attack families. AE and IF train only on benign traffic; they must not be described as trained on known attacks.')
para('The target empirical calibration FPR is 1%. A prediction is positive when score > threshold. For the main RF, threshold = 0.1775; the observed test FPR is 20 / 2,817 = 0.71%.')
para('All three models use the same test rows. Changes in representation and float32 conversion undergo additional overlap checks.')
heading('How to interpret this benchmark')
para('This benchmark has already been explored during the project. Retraining provides a reproducible main development analysis, not a new blind test. External HKD evaluation changes both the attack family and the dataset.')

page('Results of the Three Baseline Models','5 / Shared test set, different training objectives')
picture('models.png')
data=[['Model','Known recall','HKD tunnels','DGA','Benign FPR']]
for name,label in [('random_forest','Random Forest'),('autoencoder','Autoencoder'),('isolation_forest','Isolation Forest')]:
 r=main[name];data.append([label,*[pct(r['endpoints'][key]['recall']) for key in ['known_CIRA','unseen_tunnel_tools','DGA']],pct(r['benign_reference']['false_positive_rate'])])
table(data,[125,95,95,80,WIDTH-395])
para('RF is retained as the main supervised baseline. Poor one-class results on canonical29 do not establish that Autoencoders are generally unsuitable: a separate result on the actual author16 data follows.')
para('Every HKD endpoint uses CIRA as the benign reference. No independent HKD benign data are available, so the target-HKD FPR is unknown. This is an external transfer evaluation, not a complete cross-dataset experiment with both classes.','SmallR')

page('Attack Families Hidden by the Average','6 / RF results by family')
picture('families.png')
data=[['Family','Attack rows','Recall','Conditional 95% CI']]
for f in ['dnstt','Zloader','tcp-over-dns','tuns']:
 row=rf['by_family'][f];u=row['recall_uncertainty'];data.append([f,integer(row['attack_rows']),pct(row['recall']),pct(u['ci_lower'])+' - '+pct(u['ci_upper'])])
table(data,[115,95,95,WIDTH-305])
para('All families use the same 2,817 CIRA benign reference rows. Metrics are flow-weighted, preserving the original HKD multiplicities. The bootstrap resamples related groups rather than individual rows. A degenerate interval at 100% recall does not establish zero uncertainty in the population.','SmallR')

page('The Operational Threshold Matters','7 / Recall and false-positive trade-off')
picture('tradeoff.png')
data=[['Threshold','Benign FPR','dnstt recall','Zloader recall']]
for key in ['validation_p99','validation_p97.5','validation_p95']:
 row=sens[key];data.append([str(row['threshold']),pct(row['benign_fpr']),pct(row['recall']['dnstt']),pct(row['recall']['Zloader'])])
table(data,[105,110,135,WIDTH-350])
para('Thresholds were derived in advance from benign validation data. Lowering the threshold to 0.095 raises dnstt recall to 93.79% and Zloader recall to 94.15%, but test FPR rises to 2.31%: 65 false positives instead of 20 on the same 2,817 benign flows.')
para('Against CIRA benign traffic, ROC-AUC is 0.9879 for dnstt and 0.9937 for Zloader. Ranking remains strong, but the acceptable operating point depends on the false-positive budget. Higher recall obtained by increasing FPR is not a model improvement at the original budget.')

page('An Unseen Tool Within CIRA','8 / Leave-one-tool-out evaluation')
data=[['Held-out tool','Attack rows','Recall','Benign FPR','Benign rows']]
for f in ['dns2tcp','dnscat2','iodine']:
 r=loto[f]['endpoints']['fold_held_out_tool'];data.append([f,integer(r['attack_rows']),pct(r['recall']),pct(r['benign_fpr']),integer(r['benign_rows'])])
table(data,[120,95,90,100,WIDTH-405])
heading('What was excluded')
para('An entire attack family and all related components are excluded from training and validation. RF trains on benign traffic and the other two CIRA tools. The held-out tool appears only in the test set.')
heading('What this tests')
para('This evaluates an unseen tool without simultaneously changing the dataset. The primary endpoint is fold_held_out_tool; a pooled score also includes familiar attacks and does not replace that endpoint.')
heading('What these results do not establish')
para('High recall for the three held-out CIRA tools does not establish transfer to HKD. Benign reference sets and thresholds differ across folds. The folds are not independent acquisition runs, and dependence between captures remains unknown.')
para('Recall must be considered together with FPR and group counts. For example, the iodine fold has a benign FPR of 1.68% despite a 1% calibration target, illustrating the limits of calibration on a finite benign sample.')

page('Autoencoder: A Separate Replication','9 / Canonical29 and author16 address different settings')
para("Attempts to reproduce the paper's architecture on canonical29 included diagnostics of learning rate, preprocessing, the benign environment and runtime. Architecture alone did not close the gap. Obtaining the authors' ZIP then enabled a separate replication in the actual 16-feature space.")
table([['Parameter','Available author16 setting'],['Data','416,853 rows: 31,201 benign and 385,652 DGA flows. Four benign providers; two DGA modes, SC and MC.'],['Architecture','16 -> 62 -> 9 -> 62 -> 16; Adam/MSE; learning rate 0.001; batch size 32; 30 fixed epochs.'],['Splits','2,350 unique raw32 benign groups per provider: five folds with 1,880 training / 470 test groups; another 470 calibration groups outside that cohort.'],['Primary study','4 providers x 5 folds x 3 seeds = 60 fits. Additional diagnostics bring the total to 92 research fits.'],['Threshold selection','Benign calibration at 1% FPR; oracle test max-F1 is recorded separately and is not the operational threshold.'],['Assumptions',"Activation, batch-normalization details, initialization and some training settings were not recovered from the authors' code."]],[125,WIDTH-125])
para('SC denotes Single Connection and MC denotes Multiple Connections. Numerically identical median/average columns are retained. Imputation and MinMax scaling are fitted on training data only, without clipping. Neither test nor calibration data are used even for training monitoring.','SmallR')

page("Results in the Authors' Feature Space",'10 / Strong performance, partial replication')
table([['Measure','Our available subset','Published result'],['Median F1','0.98401','0.99359'],['Median ROC-AUC','0.99926','Not compared here'],['Combinations','8: 4 benign sources x 2 DGA modes','30 combinations'],['Malicious share for F1','201 malicious + 470 benign: 29.955%','Approximately 30%']],[125,185,WIDTH-310])
data=[['Benign provider','SC recall','MC recall','Benign FPR','F1 SC / MC']]
for provider in ['AdGuard','Cloudflare','Google','Quad9']:
 pair={r['attack_mode']:r for r in providers if r['provider']==provider};sc=pair['DGA_SC'];mc=pair['DGA_MC']
 data.append([provider,pct(sc['recall_all']),pct(mc['recall_all']),pct(sc['fpr']),f"{float(sc['f1']):.4f} / {float(mc['f1']):.4f}"])
table(data,[100,90,90,95,WIDTH-375])
heading('Duplicates and short connections')
para('In DGA MC, 58.51% of rows are duplicate occurrences beyond the unique vectors. Mean recall is 98.24% over the original MC flows and 96.41% over exact unique vectors. Duplicates affect weighting but do not fully explain the high recall.')
para("Strong MC detection here does not support a universal failure of flow-level detection on short connections. The outcome depends on traffic, features and the evaluation setting. The authors' CSV files lack client/capture IDs and absolute timestamps needed to reconstruct sequences.")
para('Canonical29 and author16 differ simultaneously in data, extraction, benign environment, scaling and evaluation. The entire gap cannot be quantitatively attributed to one parameter such as learning rate.','SmallR')

page('RF Improvements: A Negative Result','11 / Coverage, regularization and relative features')
para('Eight candidates were specified in advance: balanced/weighted-all coverage at three complexity levels, plus two variants with four relative features. Each was assessed on three internal CIRA development LOTO folds; external HKD results did not select the configuration.')
data=[['Candidate','Worst recall','Mean benign FPR','Pass <=1%']]
for r in sorted(candidate,key=lambda r:float(r['mean_benign_fpr'])):
 data.append([r['candidate_id'],pct(r['worst_family_recall']),pct(r['mean_benign_fpr']),'No'])
table(data,[220,90,115,WIDTH-425])
para('No candidate met the internal FPR constraint; the minimum was 1.57%. The leaf20/depth12 variant was then evaluated as a diagnostic fallback. After one final fit it underperformed the baseline: dnstt 24.31% vs 24.96%; Zloader 68.41% vs 70.00%; benign test FPR 0.92% vs 0.71%.')
para('In the problematic inner fold, 463 of 2,334 benign test rows have a rate > 1,000,000, compared with 0 of 2,331 calibration rows. Two related groups account for 1,353 test rows. This is a difference in coverage of benign regimes; the causal contribution of rates was not isolated.')
para('The original RF was retained. Total study: 24 inner fits + 1 final fit, 11.5 minutes of CPU runtime and approximately 5 MB of new results; candidate models were not saved.','SmallR')

page('Multi-flow: Implementation and Limits','12 / The experiment on real sequences remains ahead')
table([['Branch','Prepared implementation'],['Flow-level','A shared in-house PCAP16 extractor and baseline AE; this is not the author NFStream16 extractor.'],['Score aggregation','Frozen max/mean/alert_fraction for 10/30/60-second windows. Empty windows remain in exposure accounting.'],['Behavioral model','IF on window features from completed flows; primary window 30 s, sensitivity checks at 10/60 s.'],['Time and causality','Exact packet ticks; decisions use available_at. EOF, midstream, single-FIN and other censored connections are excluded.'],['Evaluation','Shared monitoring horizon, thresholds from benign validation, false alerts per client-hour and capture-group bootstrap.']],[130,WIDTH-130])
para('Three CIRA ZIP archives contain 1,800 PCAP files for dns2tcp and dnscat2. Inventory, archive hashes and representative packets were checked. Microsecond timestamps are available but disagree with filename times. The current archives contain no verified benign DoH traffic.')
para('The txt-baseline does not replace benign traffic: 232 of 240 files are empty; the remaining eight are not confirmed as DoH. Evidence is insufficient to establish independent capture/session groups, monitoring exposure or DGA Multiple Connections ground truth.')
para('The software pipeline passed synthetic end-to-end checks, but no scientific multi-flow result on real sequences is available. Completion rate is not the actual connection-start or request rate; these features do not recover TLS request counts.','SmallR')

page('Reading and Reproducing the Code','13 / One entry point for the handoff')
table([['Layer','Main files'],['Data and protocol','schema.py, split_data.py, protocols.py, canonical_verification.py'],['Training and evaluation','preprocess.py, train.py, evaluate.py, research_metrics.py'],['Research studies','author16.py, ae_replication.py, rf_improvement.py'],['Temporal preparation','pcap_export.py, temporal.py, multiflow_experiment.py'],['Portable entry point','run.py + README: overview, verify, attach-data, verify-data, reproduce and optional studies']],[155,WIDTH-155])
heading('Reproduce the RF after attaching external data')
S.append(Preformatted(chr(10).join(['python3.12 -m venv .venv','source .venv/bin/activate','python -m pip install -r requirements.txt','python run.py attach-data '+chr(92),'  --canonical /path/to/canonical_flows.parquet '+chr(92),'  --membership /path/to/shared_membership.parquet','python run.py verify','python run.py verify-data','python run.py reproduce --require-reference']),styles['CodeR']))
para('Run these commands in the extracted DoH_Research directory. Datasets and row-level split assignments are supplied separately. DATA_REQUIREMENTS.json lists the exact canonical table, membership file, paths and SHA256 values. attach-data copies reviewed inputs into this directory without changing the originals. Retraining preserves all 149,825 test rows.')
para('The ZIP contains source code, configurations, tests and aggregate results. Canonical rows, split memberships, the author dataset ZIP, PCAPs, models and environments are excluded. overview, verify and focused tests need no datasets. reproduce, loto and optimize require the two main inputs; author16 needs its separate ZIP and TensorFlow.')
para('The original project passed 191 tests. Run the 46 focused tests with python run.py tests. verify checks package integrity; verify-data checks external input identity. Reference scientific results remain the historical completed runs, not new experiments.','SmallR')

page('Discussion with the Supervisor','14 / Next experiment and research limitations')
heading('Next stage: expanding the set of known attacks')
para('1. Preserve the current RF and its zero-shot results. Split dnstt by related groups into training, validation and test sets; add only the training portion to model training.')
para('2. Evaluate held-out dnstt as a known attack. Separately assess the original CIRA families, benign traffic and still-unseen Zloader/other families. Keep the threshold calibrated on benign data.')
para('3. When adding another family, reserve further unseen families for separate evaluation. Higher recall on an included family must not be described as improved zero-shot generalization.')
heading('Questions to agree on')
para('What false-positive budget is acceptable? Is the primary goal an unseen CIRA tool, transfer to an external dataset or incremental expansion of known attacks? How should transfer to rare benign regimes be assessed? Which data are specifically needed to test the multi-flow hypothesis?')
heading('Key references')
refs=[('1','S. A. Salinas Monroy, A. K. Gupta, G. Wahlstedt. Detection of Malicious DNS-over-HTTPS Traffic: An Anomaly Detection Approach using Autoencoders. arXiv:2310.11325, 2023.','https://arxiv.org/abs/2310.11325'),('2','UNB / Canadian Institute for Cybersecurity. CIRA-CIC-DoHBrw-2020: dataset and traffic generation description.','https://www.unb.ca/cic/datasets/dohbrw-2020.html'),('3','M. MontazeriShatoori, L. Davidson, G. Kaur, A. H. Lashkari. Detection of DoH Tunnels using Time-series Classification of Encrypted Traffic. IEEE Cyber Science and Technology Congress, 2020.','https://www.unb.ca/cic/datasets/dohbrw-2020.html'),('4',"Authors' DNS-over-HTTPS Traffic Data, Kaggle version 6. The published author link and SHA256 are recorded in evidence.",'https://www.kaggle.com/datasets/c476aa5f595a6534dacc6da7765f4330a9cff48f317836b89d4551f86ec0f1f7')]
for number,text,url in refs:S.append(Paragraph(escape('['+number+'] '+text)+f' <link href="{url}" color="#087F8C">Open source</link>',styles['SmallR']))
para('Sources for project results: evidence/main_metrics.json, loto_metrics.json, author16_provider.csv, rf_optimization_candidates.csv and verification excerpts. Original research reports are retained in evidence/original_reports.','SmallR')

def decorate(c,doc):
 c.saveState();c.setFillColor(TEAL);c.rect(0,H-10,W,10,fill=1,stroke=0)
 c.setFont('ArialResearch',8);c.setFillColor(MUTED);c.drawString(48,H-29,'DoH Research | Project and Results Overview | 18 October 2026')
 c.setStrokeColor(colors.HexColor('#CFDCE5'));c.line(48,40,W-48,40)
 c.setFont('ArialResearch',8);c.drawString(48,27,'Research snapshot. Completed results are distinguished from planned work.')
 c.drawRightString(W-48,27,str(doc.page));c.restoreState()
path=OUT/'DoH_Project_Overview_EN.pdf'
if path.exists():print('Updating this task generated English PDF preview')
doc=SimpleDocTemplate(str(path),pagesize=A4,rightMargin=48,leftMargin=48,topMargin=52,bottomMargin=53,title='Detecting Malicious DoH Traffic: Project Overview',author='DoH Research',subject='Canonical data, known/unseen experiments, author16 replication and research limitations')
doc.build(S,onFirstPage=decorate,onLaterPages=decorate)
from pypdf import PdfReader
import re
reader=PdfReader(path)
texts=[p.extract_text() or '' for p in reader.pages]
combined='\n'.join(texts)
checks=dict(path=str(path),language='en',pages=len(reader.pages),planned_pages=page_count,all_pages_have_text=all(len(t)>100 for t in texts),bytes=path.stat().st_size,required_claims_present=all(token in combined for token in ['379,015','24.96','0.984','191','dnstt','149,825']),no_cyrillic=not bool(re.search(r'[\u0400-\u04ff]',combined)))
assert checks['pages']==checks['planned_pages']==15,checks
assert checks['all_pages_have_text'] and checks['required_claims_present'] and checks['no_cyrillic'],checks
(ROOT/'reports/supervisor_code_only_20261020/pdf_checks_en.json').write_text(json.dumps(checks,indent=2,ensure_ascii=False)+'\n')
print(json.dumps(checks,indent=2,ensure_ascii=False))
