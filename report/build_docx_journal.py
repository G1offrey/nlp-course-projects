# -*- coding: utf-8 -*-
"""从单一 Markdown 源生成《计算机学报》风格的双栏 Word。

版式：
  - 题名区（题名/作者/单位/中英摘要/关键词）单栏跨页宽
  - 正文双栏（连续分节符切换栏数）
  - 表/图跨双栏（临时切到单栏节放置）
  - 三线表、页码域、关闭 autoSpaceDE/DN
  - 中文宋体/黑体，西文 Times New Roman
内容严格来自 大作业_源.md（已去 AI 味），不增不减。
"""
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from PIL import Image

SRC = Path(r"D:/日常文件/课程作业/自然语言处理大作业/大作业_源.md")
OUT = Path(r"D:/日常文件/课程作业/自然语言处理大作业/表示对齐与评测_自然语言处理大作业_双栏期刊版.docx")
BUILD = Path(r"D:/日常文件/课程作业/自然语言处理大作业/.build")


def set_font(run, cn, en, size, bold=False, italic=False):
    run.font.name = en
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.rFonts
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:eastAsia"), cn)
    rFonts.set(qn("w:ascii"), en)
    rFonts.set(qn("w:hAnsi"), en)


def add_para(doc, text, cn="宋体", en="Times New Roman", size=10.5,
             bold=False, align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent=0,
             before=0, after=0, line=1.25, keep=False):
    p = doc.add_paragraph()
    p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = line
    pf.first_line_indent = Pt(size * indent)
    pf.keep_with_next = keep
    pf.widow_control = True
    if text:
        set_font(p.add_run(text), cn, en, size, bold)
    return p


def disable_auto_space(doc):
    styles = doc.styles.element
    old = styles.find(qn("w:docDefaults"))
    if old is not None:
        styles.remove(old)
    dd = OxmlElement("w:docDefaults")
    pPrDefault = OxmlElement("w:pPrDefault")
    pPr = OxmlElement("w:pPr")
    for name in ("autoSpaceDE", "autoSpaceDN"):
        el = OxmlElement("w:" + name)
        el.set(qn("w:val"), "0")
        pPr.append(el)
    pPrDefault.append(pPr)
    dd.append(pPrDefault)
    styles.insert(0, dd)


def add_page_number(paragraph):
    run = paragraph.add_run()
    for tag, val in [("fldChar", "begin"), ("instrText", None), ("fldChar", "end")]:
        el = OxmlElement("w:" + tag)
        if tag == "instrText":
            el.set(qn("xml:space"), "preserve")
            el.text = " PAGE "
        else:
            el.set(qn("w:fldCharType"), val)
        run._r.append(el)
    set_font(run, "宋体", "Times New Roman", 9)


def set_columns(section, num):
    sectPr = section._sectPr
    cols = sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sectPr.insert_element_before(
            cols, "w:formProt", "w:vAlign", "w:noEndnote", "w:titlePg",
            "w:textDirection", "w:bidi", "w:rtlGutter", "w:docGrid",
            "w:printerSettings", "w:sectPrChange")
    # 清掉可能存在的 column 子元素，保持等宽
    for child in list(cols):
        cols.remove(child)
    cols.set(qn("w:num"), str(num))
    cols.set(qn("w:space"), "420")
    cols.set(qn("w:equalWidth"), "1")


def add_label_body(doc, label, text, cn="宋体", en="Times New Roman", size=9):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.2
    p.paragraph_format.space_after = Pt(3)
    set_font(p.add_run(label), "黑体" if cn == "宋体" else en, en, size, bold=True)
    set_font(p.add_run("\u3000" if cn == "宋体" else " "), cn, en, size)
    set_font(p.add_run(text), cn, en, size)


def set_cell_margins(cell):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = tcPr.first_child_found_in("w:tcMar")
    if tcMar is None:
        tcMar = OxmlElement("w:tcMar")
        tcPr.append(tcMar)
    for m, v in [("top", 30), ("start", 50), ("bottom", 30), ("end", 50)]:
        node = tcMar.find(qn("w:" + m))
        if node is None:
            node = OxmlElement("w:" + m)
            tcMar.append(node)
        node.set(qn("w:w"), str(v))
        node.set(qn("w:type"), "dxa")


def add_figure(doc, caption, path):
    img = Image.open(path).convert("RGB")
    name = "color_j_%03d.png" % (abs(hash(str(path))) % 1000)
    dest = BUILD / name
    img.save(dest)
    p = add_para(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER, before=4, after=0, keep=True)
    p.add_run().add_picture(str(dest), width=Pt(430))
    add_para(doc, caption, cn="宋体", en="Times New Roman", size=9,
             align=WD_ALIGN_PARAGRAPH.CENTER, after=6, line=1.0)


def main():
    lines = SRC.read_text(encoding="utf-8").split("\n")
    doc = Document()

    # 页边距与中英间距
    sec0 = doc.sections[0]
    sec0.page_width = Cm(21)
    sec0.page_height = Cm(29.7)
    sec0.top_margin = Cm(2.2)
    sec0.bottom_margin = Cm(2.0)
    sec0.left_margin = Cm(2.0)
    sec0.right_margin = Cm(2.0)
    sec0.header_distance = Cm(1.0)
    sec0.footer_distance = Cm(1.0)
    disable_auto_space(doc)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(10.5)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    set_columns(sec0, 1)  # 题名区单栏

    # ---------- 题名区（单栏） ----------
    title = lines[0][2:].strip()
    add_para(doc, title, cn="黑体", en="Times New Roman", size=18, bold=True,
             align=WD_ALIGN_PARAGRAPH.CENTER, after=8, line=1.0)
    add_para(doc, lines[2].strip(), cn="仿宋_GB2312", en="Times New Roman", size=13,
             align=WD_ALIGN_PARAGRAPH.CENTER, after=4, line=1.0)
    add_para(doc, lines[4].strip(), cn="宋体", en="Times New Roman", size=8.5,
             align=WD_ALIGN_PARAGRAPH.CENTER, after=8, line=1.0)
    for l in lines[6:12]:
        if "\u3000" in l:
            label, text = l.split("\u3000", 1)
            add_label_body(doc, label, text)
    add_para(doc, "", line=1.0)

    en_title = next(l for l in lines if l.startswith("Representation,"))
    add_para(doc, en_title, cn="Times New Roman", en="Times New Roman", size=12,
             bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, after=4, line=1.0)
    add_para(doc, "GUO Dexiao", cn="Times New Roman", en="Times New Roman", size=10.5,
             align=WD_ALIGN_PARAGRAPH.CENTER, after=2, line=1.0)
    add_para(doc, "(School of Information Science and Engineering, Henan University of Technology, Zhengzhou 450001, China)",
             cn="Times New Roman", en="Times New Roman", size=8.5,
             align=WD_ALIGN_PARAGRAPH.CENTER, after=6, line=1.0)
    for l in lines:
        if l.startswith("Abstract\u3000") or l.startswith("Key words\u3000"):
            label, text = l.split("\u3000", 1)
            add_label_body(doc, label, text, cn="Times New Roman", en="Times New Roman", size=9.5)

    # 页码只加在第一节；后续节默认链接到前一节页脚，不再重复插入
    add_page_number(sec0.footer.paragraphs[0])

    # ---------- 切到双栏正文 ----------
    sec = doc.add_section(WD_SECTION.CONTINUOUS)
    set_columns(sec, 2)

    in_refs = False
    in_bg = False
    cur_cols = 2
    pending_tab_cap = None

    def ensure_cols(n):
        nonlocal sec, cur_cols
        if cur_cols != n:
            sec = doc.add_section(WD_SECTION.CONTINUOUS)
            set_columns(sec, n)
            cur_cols = n

    last_key = find_last = None
    front_end = next(i for i, l in enumerate(lines) if l.startswith("Key words"))
    i = front_end + 1
    sec_no = 0
    while i < len(lines):
        ln = lines[i].rstrip()
        s = ln.strip()
        if s == "" or s == "---":
            i += 1
            continue
        if s.startswith("## "):
            head = s[3:].strip()
            in_refs = head == "参考文献"
            in_bg = head == "Background"
            if in_refs:
                shown = "参考文献"
            elif in_bg:
                shown = "Background"
            else:
                sec_no += 1
                shown = head if re.match(r"^\d", head) else "%d%s" % (sec_no, head)
            ensure_cols(2)
            add_para(doc, shown, cn="黑体", en="Times New Roman", size=11, bold=True,
                     before=10, after=5, keep=True)
            i += 1
            continue
        if s.startswith("### "):
            ensure_cols(2)
            add_para(doc, s[4:].strip(), cn="黑体", en="Times New Roman", size=10.5,
                     bold=True, before=7, after=4, keep=True)
            i += 1
            continue
        if s.startswith("**表") and s.endswith("**"):
            pending_tab_cap = s[2:-2].strip()
            i += 1
            continue
        if s.startswith("**图") and s.endswith("**"):
            i += 1
            continue
        m = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", s)
        if m:
            ensure_cols(1)  # 图跨栏
            cap, path = m.group(1).strip(), m.group(2).strip()
            img = Image.open(path).convert("RGB")
            name = "jcolor_%03d.png" % (abs(hash(path)) % 1000)
            dest = BUILD / name
            img.save(dest)
            p = add_para(doc, "", align=WD_ALIGN_PARAGRAPH.CENTER, before=4, after=0, keep=True)
            p.add_run().add_picture(str(dest), width=Pt(455))
            add_para(doc, cap, cn="宋体", en="Times New Roman", size=9,
                     align=WD_ALIGN_PARAGRAPH.CENTER, after=6, line=1.0)
            i += 1
            continue
        if s.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                row = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(set(c) <= set("-: ") for c in row):
                    rows.append(row)
                i += 1
            ensure_cols(1)  # 表跨栏
            if pending_tab_cap:
                # 表题：编号与题名之间用全角空格（编号间隔）
                mt = re.match(r"^(表\d+)(.*)$", pending_tab_cap)
                cap = mt.group(1) + "\u3000" + mt.group(2) if mt else pending_tab_cap
                add_para(doc, cap, cn="黑体", en="Times New Roman", size=9, bold=True,
                         align=WD_ALIGN_PARAGRAPH.CENTER, before=6, after=3,
                         line=1.0, keep=True)
                tno = re.match(r"表(\d+)", pending_tab_cap or "")
                pending_tab_cap = None
            add_table(doc, rows, TABLE_WIDTHS.get(int(tno.group(1))) if tno else None)
            continue
        if in_refs and s.startswith("["):
            ensure_cols(2)
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Pt(18)
            p.paragraph_format.first_line_indent = Pt(-18)
            p.paragraph_format.line_spacing = 1.12
            p.paragraph_format.space_after = Pt(1)
            set_font(p.add_run(s), "宋体", "Times New Roman", 8.5)
            i += 1
            continue
        if s.startswith("致谢"):
            ensure_cols(2)
            add_label_body(doc, "致谢", s[2:].lstrip("\u3000 "))
            i += 1
            continue
        if in_bg:
            ensure_cols(2)
            add_para(doc, s, cn="Times New Roman", en="Times New Roman", size=8.5,
                     indent=2.33, after=4, line=1.15)
            i += 1
            continue
        ensure_cols(2)
        add_para(doc, s, indent=2)
        i += 1

    doc.core_properties.title = title
    doc.core_properties.author = "郭德孝"
    doc.save(OUT)
    print("SAVED", OUT, "sections", len(doc.sections), "body_sections", sec_no)


# 每张表的列宽（cm），按表题编号索引，总和 17cm = A4 21 - 左2 - 右2。
# 首列“实验”内容仅“实验一/二/三/七”，收窄；宽度让给内容密集列。
TABLE_WIDTHS = {
    1: [1.8, 2.9, 3.3, 2.4, 2.4, 4.2],   # 实验/任务/数据规模/评价指标/最终结果/评分标准
    2: [1.8, 4.4, 2.2, 8.6],              # 实验/模型/参数量/关键配置
    3: [1.8, 5.4, 5.2, 4.6],              # 实验/初始做法/本文修改/修改动机
    4: [1.8, 4.6, 3.4, 3.2, 4.0],         # 实验/干预/干预前/干预后/变化
    5: [1.8, 4.2, 4.4, 6.6],              # 实验/对照基线指标/中间量/中间量揭示的问题
}


def add_table(doc, rows, widths=None):
    ncol = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=ncol)
    table.alignment = 1
    table.autofit = False
    if widths and len(widths) == ncol:
        for row in table.rows:
            for j, w in enumerate(widths):
                row.cells[j].width = Cm(w)
        for j, w in enumerate(widths):
            table.columns[j].width = Cm(w)
    # 三线表边框
    tblPr = table._tbl.tblPr
    old = tblPr.find(qn("w:tblBorders"))
    if old is not None:
        tblPr.remove(old)
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom", "insideH"):
        el = OxmlElement("w:" + edge)
        el.set(qn("w:val"), "single")
        el.set(qn("w:sz"), "8" if edge != "insideH" else "4")
        el.set(qn("w:space"), "0")
        el.set(qn("w:color"), "000000")
        borders.append(el)
    for edge in ("left", "right", "insideV"):
        el = OxmlElement("w:" + edge)
        el.set(qn("w:val"), "nil")
        borders.append(el)
    tblPr.append(borders)
    for i, row in enumerate(rows):
        trPr = table.rows[i]._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if i == 0:
            th = OxmlElement("w:tblHeader")
            th.set(qn("w:val"), "true")
            trPr.append(th)
        for j in range(ncol):
            cell = table.cell(i, j)
            cell.text = ""
            set_cell_margins(cell)
            # 单元格垂直居中
            from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.alignment = 1  # 全部水平居中（表头与数据行一致）
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            set_font(p.add_run(row[j] if j < len(row) else ""), "宋体", "Times New Roman", 8, bold=(i == 0))


if __name__ == "__main__":
    main()
