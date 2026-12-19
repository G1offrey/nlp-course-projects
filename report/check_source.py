import re
from pathlib import Path

p = Path(r'D:/日常文件/课程作业/自然语言处理大作业/大作业_源.md')
s = p.read_text(encoding='utf-8')
lines = s.split('\n')
print('汉字', len(re.findall(r'[\u4e00-\u9fff]', s)))
print('直引号', s.count('"'), '左引号', s.count('\u201c'), '右引号', s.count('\u201d'), '反引号', s.count('`'))
print('U+3000', s.count('\u3000'))
for name, stop in [('Abstract', 'Key words'), ('Background', None)]:
    idx = next((i for i, l in enumerate(lines) if l.startswith(name) or l.startswith('## ' + name)), None)
    if idx is None:
        print(name, 'NOT FOUND')
        continue
    block = []
    for l in lines[idx + 1:]:
        if stop and l.startswith(stop):
            break
        if not stop and l.startswith('## '):
            break
        block.append(l)
    if name == 'Abstract':
        block.insert(0, lines[idx].split('\u3000', 1)[-1])
    txt = ' '.join(block)
    words = re.findall(r"[A-Za-z0-9]+(?:[-'./][A-Za-z0-9]+)*", txt)
    print(name, 'words', len(words))
for i, l in enumerate(lines, 1):
    for m in re.finditer(r'[\u4e00-\u9fff][ \t]+[A-Za-z0-9]|[A-Za-z0-9][ \t]+[\u4e00-\u9fff]', l):
        print('CJK_SPACE', i, repr(m.group()))
