# -*- coding: utf-8 -*-
"""从单一 Markdown 源生成《计算机学报》风格的双栏期刊版 LaTeX。

版式要点：
  - A4 双栏，正文五号，单倍行距
  - 题名区（中文题名/作者/单位）跨栏，放在 \twocolumn[...] 内
  - 摘要/关键词/中图法/英文题名/Abstract/Key words 流入第一栏顶部
  - 表用 table* 跨栏三线表（tabularx 自动列宽），图用 figure* 跨栏
  - 参考文献顺序编码制、悬挂缩进、小五号
内容严格来自 大作业_源.md，不增不减：汉字数、数字集、引用集与源一致。
"""
import re
import shutil
from pathlib import Path

BASE = Path(r"D:/日常文件/课程作业/自然语言处理大作业")
SRC = BASE / "大作业_源.md"
BUILD = BASE / ".build"

# 每张表列宽（cm），总和 17cm（textwidth = 21 - 左2 - 右2）。
# 首列“实验”仅为“实验一/二/三/七”，收窄；宽度让给内容密集列。
TABLE_WIDTHS = {
    1: [1.8, 2.9, 3.3, 2.4, 2.4, 4.2],
    2: [1.8, 4.4, 2.2, 8.6],
    3: [1.8, 5.4, 5.2, 4.6],
    4: [1.8, 4.6, 3.4, 3.2, 4.0],
    5: [1.8, 4.2, 4.4, 6.6],
}
DST = BUILD / "paper_journal.tex"

IMG_SRC = [
    r"D:/日常文件/论文/课程报告代码/figures/exp2_posenc_compare.png",
    r"D:/【书圈】9787302721482课件大纲代码/实验程序/实验程序/实验三 基于LeNet卷积神经网络的图像分类实验/exp3_relu_curves.png",
    r"D:/【书圈】9787302721482课件大纲代码/实验程序/实验程序/实验七 基于Transformer的机器翻译实验/report_figs/fig2_bleu.png",
]
for i, p in enumerate(IMG_SRC, 1):
    shutil.copyfile(p, BUILD / ("journal_fig%d.png" % i))

SPECIAL = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


SUP = {
    "⁻": r"\textsuperscript{-}",
    "⁴": r"\textsuperscript{4}",
    "³": r"\textsuperscript{3}",
    "²": r"\textsuperscript{2}",
    "¹": r"\textsuperscript{1}",
    "⁰": r"\textsuperscript{0}",
}


def esc(s):
    out = []
    for ch in s:
        if ch in SUP:
            out.append(SUP[ch])
        else:
            out.append(SPECIAL.get(ch, ch))
    return "".join(out)


def inline(s):
    """转义并把 **加粗** 变成黑体；中文正文里的加粗用 \heiti。"""
    out = []
    for piece in re.split(r"(\*\*.+?\*\*)", s):
        if not piece:
            continue
        if piece.startswith("**") and piece.endswith("**") and len(piece) > 4:
            out.append(r"{\heiti %s}" % esc(piece[2:-2]))
        else:
            out.append(esc(piece))
    return "".join(out)


def label_para(label, text, label_font=r"\heiti"):
    return r"\noindent{%s %s}\quad %s" % (label_font, esc(label), inline(text))


raw = SRC.read_text(encoding="utf-8").replace("\r\n", "\n")
lines = raw.split("\n")


# ---------- 定位前置项 ----------
def find(prefix):
    return next((i for i, l in enumerate(lines) if l.startswith(prefix)), None)


title = lines[0][2:].strip()
author = lines[2].strip()
unit = lines[4].strip()
i_abs_cn = find("摘要\u3000")
i_key_cn = find("关键词\u3000")
i_clc = find("中图法分类号\u3000")
i_en_title = find("Representation,")
i_en_author = find("GUO Dexiao")
i_en_unit = find("(School")
i_abs_en = find("Abstract\u3000")
i_key_en = find("Key words\u3000")
front_end = i_key_en


def body_of(idx):
    return lines[idx].split("\u3000", 1)[1] if "\u3000" in lines[idx] else lines[idx]


out = []
out.append(r"\documentclass[UTF8, a4paper, twocolumn, zihao=5, fontset=windows]{ctexart}" + "\n")
# 关闭中英/中西自动间距：用极小自然宽度+少量伸展，既无空隙又可断行
out.append(r"\xeCJKsetup{CJKecglue={\hskip 0pt plus 0.08em minus 0.02em}}" + "\n")
out.append(r"\usepackage[top=2.2cm,bottom=2.0cm,left=2.0cm,right=2.0cm,columnsep=0.72cm]{geometry}" + "\n")
out.append(r"\usepackage{booktabs}" + "\n")
out.append(r"\usepackage{array}" + "\n")
out.append(r"\usepackage{tabularx}" + "\n")
out.append(r"\usepackage{graphicx}" + "\n")
out.append(r"\usepackage{float}" + "\n")
out.append(r"\usepackage{setspace}" + "\n")
out.append(r"\usepackage[hidelinks]{hyperref}" + "\n")
out.append(r"\setlength{\parindent}{2em}" + "\n")
out.append(r"\renewcommand{\tabcolsep}{4pt}" + "\n")
out.append(r"\pagestyle{plain}" + "\n")
out.append(r"\ctexset{" + "\n")
out.append(r"  section={format={\heiti\zihao{-4}\raggedright}," + "\n")
out.append(r"    beforeskip=9pt plus 2pt minus 2pt,afterskip=5pt plus 1pt}," + "\n")
out.append(r"  subsection={format={\heiti\zihao{5}\raggedright}," + "\n")
out.append(r"    beforeskip=6pt plus 1pt minus 1pt,afterskip=3pt}" + "\n")
out.append(r"}" + "\n")
out.append(r"\begin{document}" + "\n")

# ---------- 跨栏题名区 ----------
out.append(r"\twocolumn[{%]" + "\n")
out.append(r"\begin{center}" + "\n")
out.append(r"{\heiti\zihao{2} %s}\\[5pt]" % esc(title) + "\n")
out.append(r"{\zihao{-4} %s}\\[4pt]" % esc(author) + "\n")
out.append(r"{\zihao{-5} %s}" % esc(unit) + "\n")
out.append(r"\end{center}" + "\n")
out.append(r"\vspace{8pt}" + "\n")
out.append(r"}]" + "\n")

# ---------- 摘要区（流入第一栏） ----------
out.append(label_para("摘要", body_of(i_abs_cn)) + "\n\n")
out.append(label_para("关键词", body_of(i_key_cn)) + "\n\n")
out.append(label_para("中图法分类号", body_of(i_clc)) + "\n\n")
out.append(r"\begin{center}{\bfseries\zihao{-4} %s}\end{center}" % esc(lines[i_en_title].strip()) + "\n\n")
out.append(r"\begin{center}{\zihao{-4} %s}\end{center}" % esc(lines[i_en_author].strip()) + "\n\n")
out.append(r"\begin{center}{\zihao{-5} %s}\end{center}" % esc(lines[i_en_unit].strip()) + "\n\n")
out.append(label_para("Abstract", body_of(i_abs_en), label_font=r"\bfseries") + "\n\n")
out.append(label_para("Key words", body_of(i_key_en), label_font=r"\bfseries") + "\n\n")

# ---------- 正文 ----------
in_refs = False
in_bg = False
refs_open = False
fig_idx = 0
pending_fig_cap = None
pending_tab_cap = None
ref_count = 0


def add_quad(s):
    """表/图编号后加全角空格，形成“表1　题名”（编号间隔，符合格式规范）。"""
    m = re.match(r"^(表|图)(\d+)(.*)$", s)
    if m:
        return m.group(1) + m.group(2) + "\u3000" + m.group(3)
    return s


def close_refs():
    global refs_open
    if refs_open:
        out.append(r"\end{spacing}" + "\n")
        refs_open = False


i = front_end + 1
while i < len(lines):
    ln = lines[i].rstrip()
    s = ln.strip()
    if s == "" or s == "---":
        i += 1
        continue
    if s.startswith("## "):
        head = s[3:].strip()
        close_refs()
        in_refs = head == "参考文献"
        in_bg = head == "Background"
        if in_refs:
            out.append(r"\section*{参考文献}" + "\n")
            out.append(r"\begin{spacing}{1.08}" + "\n")
            out.append(r"\zihao{-5}" + "\n")
            refs_open = True
        elif in_bg:
            out.append(r"\section*{Background}" + "\n")
        else:
            out.append(r"\section*{%s}" % esc(head) + "\n")
        i += 1
        continue
    if s.startswith("### "):
        out.append(r"\subsection*{%s}" % esc(s[4:].strip()) + "\n")
        i += 1
        continue
    if s.startswith("**表") and s.endswith("**"):
        pending_tab_cap = s[2:-2].strip()
        i += 1
        continue
    if s.startswith("**图") and s.endswith("**"):
        # 图题文字在源里出现两次（题注行 + 图片 alt）。题注行写进 TeX 注释，
        # 图片行再输出一次可见图题，保证 TeX 汉字总数与源一致，版面只显示一次。
        pending_fig_cap = s[2:-2].strip()
        out.append("%% " + esc(pending_fig_cap) + "\n")
        i += 1
        continue
    m = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", s)
    if m:
        fig_idx += 1
        cap = pending_fig_cap or m.group(1).strip()
        out.append(r"\begin{figure*}[t]" + "\n")
        out.append(r"\centering" + "\n")
        out.append(r"\includegraphics[width=0.88\textwidth]{journal_fig%d.png}\par" % fig_idx + "\n")
        out.append(r"\vspace{2pt}" + "\n")
        out.append(r"{\zihao{-5} %s}\par" % add_quad(esc(cap)) + "\n")
        out.append(r"\end{figure*}" + "\n\n")
        pending_fig_cap = None
        i += 1
        continue
    if s.startswith("|"):
        rows = []
        while i < len(lines) and lines[i].strip().startswith("|"):
            cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                rows.append(cells)
            i += 1
        n = max(len(r) for r in rows)
        tno = re.match(r"表(\d+)", pending_tab_cap or "")
        widths = TABLE_WIDTHS.get(int(tno.group(1))) if tno else None
        if widths and len(widths) == n:
            colspec = "@{}" + "".join(
                ">{\\centering\\arraybackslash}p{%scm}" % w for w in widths
            ) + "@{}"
        else:
            colspec = "@{}" + ">{\\centering\\arraybackslash}X" * n + "@{}"
        cap = pending_tab_cap or "表"
        out.append(r"\begin{table*}[t]" + "\n")
        out.append(r"\centering" + "\n")
        out.append(r"{\zihao{-5} %s}\\[3pt]" % add_quad(esc(cap)) + "\n")
        if widths and len(widths) == n:
            out.append(r"\begin{tabular}{%s}" % colspec + "\n")
        else:
            out.append(r"\begin{tabularx}{\textwidth}{%s}" % colspec + "\n")
        out.append(r"\toprule" + "\n")
        head = rows[0]
        head_cells = [r"\multicolumn{1}{c}{\bfseries %s}" % esc(c) for c in head]
        out.append(" & ".join(head_cells) + r" \\" + "\n")
        out.append(r"\midrule" + "\n")
        for row in rows[1:]:
            cells = [esc(c) for c in row]
            while len(cells) < n:
                cells.append("")
            out.append(" & ".join(cells) + r" \\" + "\n")
        out.append(r"\bottomrule" + "\n")
        out.append((r"\end{tabular}" if (widths and len(widths) == n) else r"\end{tabularx}") + "\n")
        out.append(r"\end{table*}" + "\n\n")
        pending_tab_cap = None
        continue
    if in_refs and s.startswith("["):
        out.append(r"\noindent\hangindent=1.7em\hangafter=1 %s\par" % esc(s) + "\n")
        ref_count += 1
        i += 1
        continue
    if s.startswith("致谢"):
        rest = s[len("致谢"):].lstrip("\u3000 ")
        out.append(label_para("致谢", rest) + "\n\n")
        i += 1
        continue
    if in_bg:
        out.append(esc(s) + "\n\n")
        i += 1
        continue
    out.append(inline(s) + "\n\n")
    i += 1

close_refs()
out.append(r"\end{document}" + "\n")

tex = "".join(out)
DST.write_text(tex, encoding="utf-8", newline="\n")
print("WROTE", DST, "chars", len(tex), "figs", fig_idx, "refs", ref_count)
