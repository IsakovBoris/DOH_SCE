#!/usr/bin/env python3
"""Export the latest English overview to editable Word from the same content."""
from pathlib import Path
import ast,csv,hashlib,html,json,re,zipfile
from xml.sax.saxutils import escape
from docx import Document
from docx.shared import Pt,RGBColor
from docx.enum.table import WD_TABLE_ALIGNMENT,WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH,WD_BREAK,WD_LINE_SPACING,WD_TAB_ALIGNMENT
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
ROOT=Path(__file__).resolve().parents[1]
PDF=ROOT/'deliverables/supervisor_code_only_20261020/DoH_Project_Overview_EN.pdf'
SOURCE=ROOT/'scripts/31_build_supervisor_report_code_only_en.py'
E=ROOT/'reports/supervisor_package_20261018/staging/DoH_Research/evidence'
FIG=ROOT/'reports/supervisor_package_20261018/figures'
WORK=ROOT/'reports/supervisor_code_only_20261020/word_export'
OUT=PDF.with_suffix('.docx')
WIDTH=595.2755905511812-96
PAGES=[]

class CaptureStory:
 def append(self,value):
  if value[0]=='space':return
  if value[0]=='code':PAGES[-1]['content'].append(dict(kind='code',text=value[1]));return
  if value[0]=='rich':
   text=value[1];m=re.search(r'<link href="([^"]+)"[^>]*>(.*?)</link>',text)
   if m:PAGES[-1]['content'].append(dict(kind='reference',text=html.unescape(text[:m.start()]).rstrip(),url=m.group(1),label=html.unescape(m.group(2))))
   else:PAGES[-1]['content'].append(dict(kind='paragraph',text=html.unescape(re.sub('<[^>]+>','',text)),style='SmallR'))
  else:raise ValueError(value)

def page(title,kicker=None):PAGES.append(dict(title=title,kicker=kicker,content=[]))
def para(text,style='BodyR'):PAGES[-1]['content'].append(dict(kind='paragraph',text=str(text),style=style))
def heading(text):PAGES[-1]['content'].append(dict(kind='heading',text=text))
def table(data,widths=None):PAGES[-1]['content'].append(dict(kind='table',rows=[[str(v) for v in row] for row in data],widths=widths or [WIDTH/len(data[0])]*len(data[0])))
def picture(name,width=WIDTH,height=None):PAGES[-1]['content'].append(dict(kind='image',name=name,width=width,height=height))
def load(name):return json.loads((E/name).read_text())
def rows(name):
 with (E/name).open() as f:return list(csv.DictReader(f))
def pct(v,d=2):return f'{100*float(v):.{d}f}%'
def integer(v):return f'{int(v):,}'

def content():
 tree=ast.parse(SOURCE.read_text())
 start=next(i for i,node in enumerate(tree.body) if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='main' for t in node.targets))
 end=next(i for i,node in enumerate(tree.body) if isinstance(node,ast.FunctionDef) and node.name=='decorate')
 selected=ast.Module(body=tree.body[start:end],type_ignores=[])
 namespace=dict(globals(),S=CaptureStory(),styles={'CodeR':None,'SmallR':None},Spacer=lambda *args:('space',),Preformatted=lambda text,style:('code',text),Paragraph=lambda text,style:('rich',text))
 exec(compile(selected,str(SOURCE),'exec'),namespace)
 assert len(PAGES)==15
 assert sum(item['kind']=='image' for p in PAGES for item in p['content'])==3
 return PAGES

def child(parent,name,**attributes):
 item=OxmlElement(name)
 for key,value in attributes.items():item.set(qn(key),str(value))
 parent.append(item);return item

def font(run,size=None,bold=False,color='000000',family='Arial'):
 run.font.name=family
 rp=run._element.get_or_add_rPr()
 rf=rp.rFonts
 if rf is None:rf=OxmlElement('w:rFonts');rp.insert(0,rf)
 for name in ('ascii','hAnsi','eastAsia','cs'):rf.set(qn('w:'+name),family)
 if size is not None:run.font.size=Pt(size)
 run.bold=bold;run.font.color.rgb=RGBColor.from_string(color)
 return run

def para_format(p,size=10.3,line=14.7,after=8,before=0,keep=False):
 pf=p.paragraph_format;pf.space_before=Pt(before);pf.space_after=Pt(after);pf.line_spacing_rule=WD_LINE_SPACING.EXACTLY;pf.line_spacing=Pt(line);pf.keep_with_next=keep;pf.widow_control=True
 return p

def hyperlink(p,label,url):
 rel=p.part.relate_to(url,RT.HYPERLINK,is_external=True)
 link=OxmlElement('w:hyperlink');link.set(qn('r:id'),rel)
 run=child(link,'w:r');rp=child(run,'w:rPr');child(rp,'w:color',**{'w:val':'087F8C'});child(rp,'w:u',**{'w:val':'single'});child(rp,'w:sz',**{'w:val':'17'});child(rp,'w:rFonts',**{'w:ascii':'Arial','w:hAnsi':'Arial'});child(run,'w:t').text=label;p._p.append(link)

HEADINGS={
 'Autoencoder: A Separate Replication':'Separate Autoencoder Replication',
 "Results in the Authors' Feature Space":'Results Using the Published Feature Set',
 'RF Improvements: A Negative Result':'RF Improvements and the Negative Result',
 'Multi-flow: Implementation and Limits':'Multi Flow Implementation and Limits',
 'Next stage: expanding the set of known attacks':'Expanding the Set of Known Attacks'
}

def add_table(doc,item):
 data=item['rows'];widths=item['widths']
 t=doc.add_table(rows=0,cols=len(data[0]));t.alignment=WD_TABLE_ALIGNMENT.LEFT;t.autofit=False
 props=t._tbl.tblPr
 borders=child(props,'w:tblBorders')
 for side in ('top','left','bottom','right','insideH','insideV'):child(borders,'w:'+side,**{'w:val':'single','w:sz':'4','w:color':'D9D9D9'})
 margins=child(props,'w:tblCellMar')
 for side,value in [('top',85),('bottom',85),('left',120),('right',120)]:child(margins,'w:'+side,**{'w:w':str(value),'w:type':'dxa'})
 for c,w in zip(t.columns,widths):c.width=Pt(w)
 for index,values in enumerate(data):
  row=t.add_row();rp=row._tr.get_or_add_trPr();child(rp,'w:cantSplit')
  if index==0:child(rp,'w:tblHeader')
  for col,(cell,value) in enumerate(zip(row.cells,values)):
   cell.width=Pt(widths[col]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
   pr=cell._tc.get_or_add_tcPr();child(pr,'w:shd',**{'w:fill':'12314A' if index==0 else ('EEF4F7' if index%2==0 else 'FFFFFF'),'w:val':'clear'})
   p=cell.paragraphs[0];para_format(p,line=11.7,after=0)
   is_numeric=bool(re.fullmatch(r'[\d\s,.%/<>+=-]+',value))
   p.alignment=WD_ALIGN_PARAGRAPH.CENTER if is_numeric or (len(values)>2 and col>0 and len(value)<25) else WD_ALIGN_PARAGRAPH.LEFT
   font(p.add_run(value),size=8.8,bold=index==0,color='FFFFFF' if index==0 else '12314A')
 p=doc.add_paragraph();para_format(p,line=3,after=3);font(p.add_run(''),size=3)


def build():
 pages=content();WORK.mkdir(parents=True,exist_ok=True)
 before=hashlib.sha256(PDF.read_bytes()).hexdigest()
 doc=Document();sec=doc.sections[0]
 sec.page_width=Pt(595.2755905511812);sec.page_height=Pt(841.8897637795277)
 sec.left_margin=sec.right_margin=Pt(48);sec.top_margin=Pt(52);sec.bottom_margin=Pt(53);sec.header_distance=Pt(24);sec.footer_distance=Pt(24)
 for name in ('Normal','Title','Subtitle','Heading 1','Heading 2','Heading 3','Header','Footer'):
  st=doc.styles[name];st.font.name='Arial';st.font.color.rgb=RGBColor(0,0,0)
  for role in ('ascii','hAnsi','eastAsia','cs'):st.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:'+role),'Arial')
 normal=doc.styles['Normal'];normal.font.size=Pt(10.3);normal.paragraph_format.line_spacing=Pt(14.7);normal.paragraph_format.space_after=Pt(8)
 for name,size,leading,after in [('Title',23,29,13),('Heading 1',22,27,13),('Heading 2',12.3,17,8)]:
  st=doc.styles[name];st.font.size=Pt(size);st.font.bold=True;st.paragraph_format.line_spacing=Pt(leading);st.paragraph_format.space_after=Pt(after);st.paragraph_format.space_before=Pt(0);st.paragraph_format.keep_with_next=True
 if 'Research Code' not in doc.styles:doc.styles.add_style('Research Code',WD_STYLE_TYPE.PARAGRAPH)
 code=doc.styles['Research Code'];code.font.name='Courier New';code.font.size=Pt(8.4);code.paragraph_format.line_spacing=Pt(12);code.paragraph_format.space_after=Pt(9)
 defaults=doc.styles.element.find(qn('w:docDefaults'))
 if defaults is not None:
  rdefault=defaults.find(qn('w:rPrDefault'))
  if rdefault is not None:
   rp=rdefault.find(qn('w:rPr'))
   if rp is not None:child(rp,'w:lang',**{'w:val':'en-US'})
 header=sec.header.paragraphs[0];para_format(header,line=10,after=0)
 font(header.add_run('DoH Research | Project and Results Overview | 18 October 2026'),size=8)
 footer=sec.footer.paragraphs[0];para_format(footer,line=10,after=0)
 footer.paragraph_format.tab_stops.add_tab_stop(Pt(WIDTH),WD_TAB_ALIGNMENT.RIGHT)
 font(footer.add_run('Research snapshot. Completed results are distinguished from planned work.\t'),size=8)
 field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');rr=child(field,'w:r');child(rr,'w:t').text='1';footer._p.append(field)
 for index,page_data in enumerate(pages):
  kicker=doc.add_paragraph()
  if index:kicker.paragraph_format.page_break_before=True
  para_format(kicker,line=11.5,after=8,keep=True)
  font(kicker.add_run((page_data['kicker'] or '').upper()),size=8.5,color='536779')
  title=doc.add_paragraph(style='Title' if index==0 else 'Heading 1')
  font(title.add_run(HEADINGS.get(page_data['title'],page_data['title'])),bold=True)
  for item in page_data['content']:
   kind=item['kind']
   if kind=='paragraph':
    style=item.get('style');p=doc.add_paragraph()
    if style=='CoverR':
     para_format(p,line=34,after=19,before=12,keep=True);font(p.add_run(item['text']),size=28,bold=True)
    elif style=='SubR':
     para_format(p,line=17,after=10,keep=True);font(p.add_run(item['text']),size=12.3,bold=True)
    elif style=='SmallR':
     para_format(p,line=11.5,after=7);font(p.add_run(item['text']),size=8.5,color='536779')
    else:para_format(p);font(p.add_run(item['text']),size=10.3,color='12314A')
   elif kind=='heading':
    p=doc.add_paragraph(style='Heading 2');font(p.add_run(HEADINGS.get(item['text'],item['text'])),bold=True)
   elif kind=='table':add_table(doc,item)
   elif kind=='image':
    p=doc.add_paragraph();para_format(p,line=14.7,after=7,keep=False)
    p.paragraph_format.line_spacing_rule=WD_LINE_SPACING.SINGLE;p.paragraph_format.line_spacing=1.0
    picture=font(p.add_run()).add_picture(str(FIG/item['name']),width=Pt(min(item['width'],WIDTH)))
    picture._inline.docPr.set('descr',{'models.png':'Recall of Random Forest Autoencoder and Isolation Forest on the shared test set','families.png':'Random Forest recall by attack family','tradeoff.png':'Recall versus benign false positive rate for dnstt and Zloader'}[item['name']])
   elif kind=='code':
    p=doc.add_paragraph(style='Research Code');p.paragraph_format.keep_together=True
    font(p.add_run(item['text']),size=8.4,family='Courier New')
   elif kind=='reference':
    p=doc.add_paragraph();para_format(p,line=11.5,after=7)
    font(p.add_run(item['text']+' '),size=8.5,color='536779');hyperlink(p,item['label'],item['url'])
   else:raise ValueError(kind)
 doc.core_properties.title='Detecting Malicious DoH Traffic'
 doc.core_properties.subject='English project overview exported to editable Word'
 doc.core_properties.author='DoH Research';doc.core_properties.keywords='DoH canonical dataset unseen attacks Autoencoder multi flow'
 for style_name in ('Title','Subtitle','Heading 1','Heading 2','Heading 3','Header'):
  for border in doc.styles[style_name].element.xpath('./w:pPr/w:pBdr'):border.getparent().remove(border)
 for paragraph in doc.paragraphs:
  if paragraph.style.name=='Title':
   for border in paragraph._p.xpath('./w:pPr/w:pBdr'):border.getparent().remove(border)
 doc.save(OUT)
 with zipfile.ZipFile(OUT) as z:
  xml=z.read('word/document.xml').decode()
  from lxml import etree
  tree=etree.fromstring(xml.encode());ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
  alltext=' '.join(tree.xpath('//w:t/text()',namespaces=ns))
  normalized=' '.join(alltext.split())
  missing=[]
  for p in pages:
   expected=[HEADINGS.get(p['title'],p['title'])]
   for item in p['content']:
    if item['kind'] in ('paragraph','heading','code','reference'):expected.append(HEADINGS.get(item['text'],item['text']))
    elif item['kind']=='table':expected.extend(value for row in item['rows'] for value in row)
   missing.extend(text for text in expected if ' '.join(text.split()) not in normalized)
  assert not missing,missing
  images=[n for n in z.namelist() if n.startswith('word/media/')]
  assert len(images)==3,images
  tables=len(doc.tables)
 assert hashlib.sha256(PDF.read_bytes()).hexdigest()==before,'Source PDF changed'
 report=dict(path=str(OUT),source_pdf=str(PDF),source_pdf_sha256=before,bytes=OUT.stat().st_size,source_sections=len(pages),native_tables=tables,embedded_figures=len(images),all_source_text_preserved=True,source_pdf_unchanged=True,heading_style_adjustments=HEADINGS)
 (WORK/'content_verification.json').write_text(json.dumps(report,indent=2)+'\n')
 (WORK/'source_content.json').write_text(json.dumps(pages,indent=2)+'\n')
 print(json.dumps(report,indent=2))
if __name__=='__main__':build()
