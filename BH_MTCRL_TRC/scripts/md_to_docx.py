"""Convert the Markdown manuscript into a Word document.

Handles the subset of Markdown actually used in ``manuscript/chinese``: heading
levels, paragraphs, bullet and numbered lists, pipe tables, bold spans and the
display-math blocks (kept verbatim as centred text; Word does not render LaTeX).
Figure files from ``figures/png`` are appended as a captioned appendix so that the
Word draft is self-contained.

Usage:
    python scripts/md_to_docx.py --md manuscript/chinese/manuscript_zh.md \
        --out manuscript/chinese/manuscript_zh.docx
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
CJK = "宋体"
LATIN = "Times New Roman"

FIGURES = [
    ("fig01_framework.png", "图 1 科学问题与 BH-MTCRL 总体框架"),
    ("fig02_behavior.png", "图 2 驾驶行为异质性分类与微观轨迹分布"),
    ("fig03_multiscale.png", "图 3 多时间尺度路径与信号双策略协同架构"),
    ("fig04_counterfactual.png", "图 4 反事实信用分配与联合价值网络结构"),
    ("fig05_network.png", "图 5 长沙 4×4 路网、需求与信号交叉口分布"),
    ("fig06_discharge_calibration.png", "图 6 不同驾驶行为组成下的排队消散与动态放行能力"),
    ("fig07_performance_matrix.png", "图 7 各方法交通效率与碳排放综合性能矩阵"),
    ("fig08_spacetime.png", "图 8 走廊车辆轨迹与信号相位时空图"),
    ("fig09_carbon_spatial.png", "图 9 路网碳排放空间分布及变化"),
    ("fig10_response_surface.png", "图 10 自动驾驶渗透率与驾驶行为组成的协同减排响应曲面"),
    ("fig11_decomposition.png", "图 11 路径诱导与信号控制的独立收益和交互收益"),
    ("fig12_efficiency_emission.png", "图 12 交通效率与碳排放的权衡"),
    ("fig13_ablation.png", "图 13 消融实验与泛化性能"),
    ("fig14_counterfactual_validation.png", "图 14 反事实价值预测验证及模型误差"),
    ("fig15_computational.png", "图 15 算法计算效率与模型规模"),
]


def set_font(run, size: float = 10.5, bold: bool = False) -> None:
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = LATIN
    run._element.rPr.rFonts.set(qn("w:eastAsia"), CJK)


def add_rich(par, text: str) -> None:
    """Add text, honouring **bold** spans."""
    for i, chunk in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if not chunk:
            continue
        set_font(par.add_run(chunk), bold=(i % 2 == 1))


def flush_table(doc: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    ncol = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=ncol)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j in range(ncol):
            cell = table.cell(i, j)
            cell.text = ""
            par = cell.paragraphs[0]
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER if i == 0 else WD_ALIGN_PARAGRAPH.LEFT
            txt = re.sub(r"<br\s*/?>", " ", row[j] if j < len(row) else "")
            add_rich(par, txt)
            for run in par.runs:
                run.font.size = Pt(8.5)
                run.font.bold = (i == 0)
    doc.add_paragraph()


def convert(md_path: Path, out_path: Path, with_figures: bool = True) -> None:
    lines = md_path.read_text(encoding="utf-8").splitlines()
    doc = Document()
    section = doc.sections[0]
    section.left_margin = section.right_margin = Cm(2.4)

    style = doc.styles["Normal"]
    style.font.name = LATIN
    style.font.size = Pt(10.5)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), CJK)
    style.paragraph_format.line_spacing = 1.35
    style.paragraph_format.first_line_indent = Pt(0)

    buf: list[str] = []

    def flush_par() -> None:
        if buf:
            par = doc.add_paragraph()
            par.paragraph_format.first_line_indent = Pt(21)
            add_rich(par, " ".join(buf))
            buf.clear()

    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:\-|]+\|$", lines[i + 1].strip()):
            flush_par()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not re.match(r"^[\s:\-|]+$", lines[i].strip().strip("|")):
                    rows.append(cells)
                i += 1
            flush_table(doc, rows)
            continue
        if line.startswith("#"):
            flush_par()
            m = re.match(r"^(#+)\s+(.*)$", line)
            level, text = len(m.group(1)), m.group(2)
            if level == 1:
                par = doc.add_paragraph()
                par.alignment = WD_ALIGN_PARAGRAPH.CENTER
                set_font(par.add_run(text), size=16, bold=True)
            else:
                h = doc.add_heading(level=min(level - 1, 3))
                h.paragraph_format.first_line_indent = Pt(0)
                run = h.add_run(text)
                set_font(run, size={2: 14, 3: 12, 4: 11}.get(level, 11), bold=True)
            i += 1
            continue
        if line.startswith(">"):
            flush_par()
            par = doc.add_paragraph()
            par.paragraph_format.left_indent = Cm(0.8)
            add_rich(par, line.lstrip("> ").strip())
            for run in par.runs:
                run.font.size = Pt(9)
                run.font.italic = True
            i += 1
            continue
        if re.match(r"^[-*]\s+", line):
            flush_par()
            par = doc.add_paragraph(style="List Bullet")
            par.paragraph_format.first_line_indent = Pt(0)
            add_rich(par, re.sub(r"^[-*]\s+", "", line))
            i += 1
            continue
        if re.match(r"^\d+\.\s+", line):
            flush_par()
            par = doc.add_paragraph(style="List Number")
            par.paragraph_format.first_line_indent = Pt(0)
            add_rich(par, re.sub(r"^\d+\.\s+", "", line))
            i += 1
            continue
        if line.strip() in ("---", ""):
            flush_par()
            if line.strip() == "---":
                doc.add_paragraph()
            i += 1
            continue
        if line.startswith("\\[") or line.startswith("$$"):
            flush_par()
            block = [line]
            i += 1
            while i < len(lines) and not (lines[i].startswith("\\]") or lines[i].startswith("$$")):
                block.append(lines[i].strip())
                i += 1
            if i < len(lines):
                block.append(lines[i])
                i += 1
            par = doc.add_paragraph()
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            set_font(par.add_run(" ".join(b.strip("\\[]$ ") for b in block)))
            continue
        buf.append(line.strip())
        i += 1
    flush_par()

    if with_figures:
        doc.add_page_break()
        h = doc.add_heading(level=1)
        set_font(h.add_run("附录：主要图件"), size=14, bold=True)
        for name, caption in FIGURES:
            p = ROOT / "figures" / "png" / name
            if not p.exists():
                continue
            doc.add_picture(str(p), width=Cm(16))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap = doc.add_paragraph()
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            set_font(cap.add_run(caption), size=9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))
    print(f"saved {out_path} ({out_path.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    convert(Path(args.md), Path(args.out), with_figures=not args.no_figures)
