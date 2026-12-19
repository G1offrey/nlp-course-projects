import re
import zipfile
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn

OUT = Path(r'D:/日常文件/课程作业/自然语言处理大作业/表示对齐与评测_自然语言处理大作业.docx')
SRC = Path(r'D:/日常文件/课程作业/自然语言处理大作业/大作业_源.md')
d = Document(OUT)
paras = [p.text for p in d.paragraphs]
table_text = [c.text for t in d.tables for r in t.rows for c in r.cells]
all_text = '\n'.join(paras + table_text)

print('paragraphs', len(paras), 'tables', len(d.tables), 'sections', len(d.sections))
print('images', len(d.inline_shapes))
print('直引号', all_text.count('"'), '反引号', all_text.count('`'), 'U+3000', all_text.count('\u3000'))
print('汉字', len(re.findall(r'[\u4e00-\u9fff]', all_text)))
print('章节', [p for p in paras if re.match(r'^\d[^0-9]', p)])
print('表题', [p for p in paras if p.startswith('表')])
print('图题', [p for p in paras if p.startswith('图')])
print('参考文献条目', len([p for p in paras if re.match(r'^\[\d+\]', p)]))

with zipfile.ZipFile(OUT) as z:
    xml = z.read('word/document.xml').decode('utf-8')
    styles = z.read('word/styles.xml').decode('utf-8')
    print('autoSpaceDE=0', 'w:autoSpaceDE w:val="0"' in styles)
    print('autoSpaceDN=0', 'w:autoSpaceDN w:val="0"' in styles)
    print('keepNext', xml.count('<w:keepNext'))
    print('cantSplit', xml.count('<w:cantSplit'))
    print('tblHeader', xml.count('<w:tblHeader'))
    print('PAGE field', 'PAGE' in xml or 'PAGE' in z.read('word/footer1.xml').decode('utf-8'))
