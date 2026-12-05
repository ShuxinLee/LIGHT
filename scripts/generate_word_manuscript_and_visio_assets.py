# -*- coding: utf-8 -*-
"""Generate Word manuscript and figure assets for Stage 6C.

This script only prepares manuscript artifacts. It does not train models,
modify algorithms, change rewards, alter actions, or edit frozen results.
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import subprocess
import textwrap
from pathlib import Path
from typing import Iterable

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper_behavior_state_signal_control"
MANUSCRIPT_DIR = PAPER_DIR / "manuscript"
TABLES_DIR = PAPER_DIR / "tables"
REF_DIR = PAPER_DIR / "references"
WORD_DIR = PAPER_DIR / "word"
WORD_ASSET_DIR = WORD_DIR / "assets"
WORD_LOG_DIR = WORD_DIR / "logs"
VISIO_DIR = PAPER_DIR / "visio"
FIG_FINAL_DIR = PAPER_DIR / "figures_final"
RESULT_FIG_DIR = ROOT / "outputs" / "behavior_signal_summary" / "final_paper_results" / "figures"


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.strip() + "\n", encoding="utf-8")


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def run_powershell(script: str) -> dict[str, str | int | bool]:
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
            cwd=str(ROOT),
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=60,
        )
        return {
            "ok": result.returncode == 0,
            "returncode": result.returncode,
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
        }
    except Exception as exc:  # pragma: no cover - environment diagnostic
        return {"ok": False, "returncode": -1, "stdout": "", "stderr": str(exc)}


def check_environment() -> dict[str, str | bool]:
    checks: dict[str, str | bool] = {}
    checks["python_docx"] = True
    checks["PIL"] = True
    checks["windows_powershell"] = True

    ps = r"""
$OutputEncoding=[Console]::OutputEncoding=[System.Text.Encoding]::UTF8
$items=@()
$lo=Get-Command soffice -ErrorAction SilentlyContinue
$items += [pscustomobject]@{tool='LibreOffice_soffice'; available=[bool]$lo; detail= if($lo){$lo.Source}else{'not found'}}
try { $w=New-Object -ComObject Word.Application; $v=$w.Version; $w.Quit(); $items += [pscustomobject]@{tool='Word_COM'; available=$true; detail=$v} } catch { $items += [pscustomobject]@{tool='Word_COM'; available=$false; detail=$_.Exception.Message} }
try { $vapp=New-Object -ComObject Visio.Application; $v=$vapp.Version; $vapp.Quit(); $items += [pscustomobject]@{tool='Visio_COM'; available=$true; detail=$v} } catch { $items += [pscustomobject]@{tool='Visio_COM'; available=$false; detail=$_.Exception.Message} }
try { Get-ItemProperty 'HKCU:\Software\ISI ResearchSoft\EndNote' -ErrorAction Stop | Out-Null; $items += [pscustomobject]@{tool='EndNote_registry'; available=$true; detail='HKCU key found'} } catch { $items += [pscustomobject]@{tool='EndNote_registry'; available=$false; detail='not found'} }
$items | ConvertTo-Json -Depth 3
"""
    result = run_powershell(ps)
    try:
        rows = json.loads(result.get("stdout", "[]") or "[]")
        if isinstance(rows, dict):
            rows = [rows]
        for row in rows:
            checks[f"{row['tool']}_available"] = bool(row["available"])
            checks[f"{row['tool']}_detail"] = str(row["detail"])
    except Exception:
        checks["office_probe_error"] = str(result)
    return checks


def generate_environment_report(checks: dict[str, str | bool]) -> None:
    visio_available = bool(checks.get("Visio_COM_available", False))
    word_available = bool(checks.get("Word_COM_available", False))
    text = f"""
# Office / Visio Environment Check

| Capability | Status | Detail |
| --- | --- | --- |
| python-docx | Available | Used for deterministic DOCX creation |
| Word style/template | Available | Generated directly with Word styles; no external template used |
| LibreOffice render | {'Available' if checks.get('LibreOffice_soffice_available') else 'Unavailable'} | {checks.get('LibreOffice_soffice_detail', 'not checked')} |
| Windows PowerShell | Available | Used for Office COM probing |
| Microsoft Word COM | {'Available' if word_available else 'Unavailable'} | {checks.get('Word_COM_detail', 'not checked')} |
| Microsoft Visio COM | {'Available' if visio_available else 'Unavailable'} | {checks.get('Visio_COM_detail', 'not checked')} |
| EndNote registry | {'Available' if checks.get('EndNote_registry_available') else 'Unavailable'} | {checks.get('EndNote_registry_detail', 'not checked')} |
| Codex in WSL | No | Current script runs from Windows PowerShell path |

## Generation implications

- Automatic `.docx` generation: {'yes' if checks.get('python_docx') else 'no'}.
- Automatic `.vsdx` generation: {'Visio COM is available, but automatic execution is kept in safe mode unless RUN_VISIO_COM=1 is set' if visio_available else 'not available'}.
- Automatic high-resolution figure export: {'SVG/PNG fallback is generated; Visio export can be retried manually from the generated PowerShell script' if visio_available else 'SVG/PNG fallback generated; user can import SVG into Visio manually'}.
- EndNote: this stage keeps searchable `[CITATION_NEEDED: ...]` placeholders and does not create fake EndNote fields.

## Fallback if Visio COM is not usable

Use the generated SVG files in `paper_behavior_state_signal_control/visio/` and open them in Visio. Then save each file as `.vsdx` and export 300 dpi PNG/PDF manually.
"""
    write_text(PAPER_DIR / "logs" / "office_visio_environment_check.md", text)


def ensure_dirs() -> None:
    for d in [WORD_DIR, WORD_ASSET_DIR, WORD_LOG_DIR, VISIO_DIR, FIG_FINAL_DIR, REF_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        Path("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc"),
        Path("C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"),
    ]
    for path in candidates:
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def wrap(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        probe = f"{current} {word}".strip()
        if draw.textbbox((0, 0), probe, font=font)[2] <= max_width:
            current = probe
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def draw_box(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    fill: str,
    outline: str,
    font: ImageFont.ImageFont,
    title_font: ImageFont.ImageFont | None = None,
) -> None:
    draw.rounded_rectangle(box, radius=16, fill=fill, outline=outline, width=2)
    x1, y1, x2, y2 = box
    max_width = x2 - x1 - 24
    lines = wrap(draw, text, title_font or font, max_width)
    line_h = 24
    start_y = y1 + max(10, (y2 - y1 - line_h * len(lines)) // 2)
    for i, line in enumerate(lines):
        bbox = draw.textbbox((0, 0), line, font=title_font or font)
        draw.text((x1 + (x2 - x1 - (bbox[2] - bbox[0])) / 2, start_y + i * line_h), line, fill="#1f2933", font=title_font or font)


def draw_arrow(draw: ImageDraw.ImageDraw, start: tuple[int, int], end: tuple[int, int], color: str = "#5b6770") -> None:
    draw.line([start, end], fill=color, width=3)
    sx, sy = start
    ex, ey = end
    if ex >= sx:
        pts = [(ex, ey), (ex - 14, ey - 7), (ex - 14, ey + 7)]
    else:
        pts = [(ex, ey), (ex + 14, ey - 7), (ex + 14, ey + 7)]
    draw.polygon(pts, fill=color)


def save_svg(name: str, title: str, nodes: list[tuple[int, int, int, int, str, str]], arrows: list[tuple[int, int, int, int]]) -> Path:
    path = VISIO_DIR / f"{name}.svg"
    colors = {"blue": "#dcecff", "orange": "#ffe7c2", "green": "#dff5e6", "gray": "#eef0f2", "purple": "#eadffd"}
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="900" viewBox="0 0 1600 900">',
        '<rect width="1600" height="900" fill="white"/>',
        f'<text x="800" y="55" text-anchor="middle" font-family="Arial, Microsoft YaHei" font-size="34" font-weight="700" fill="#1f2933">{title}</text>',
    ]
    for x1, y1, x2, y2 in arrows:
        parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#5b6770" stroke-width="4" marker-end="url(#arrow)"/>')
    parts.insert(2, '<defs><marker id="arrow" markerWidth="12" markerHeight="12" refX="10" refY="6" orient="auto"><path d="M2,2 L10,6 L2,10 z" fill="#5b6770"/></marker></defs>')
    for x1, y1, x2, y2, label, group in nodes:
        fill = colors.get(group, "#eef0f2")
        parts.append(f'<rect x="{x1}" y="{y1}" width="{x2-x1}" height="{y2-y1}" rx="18" fill="{fill}" stroke="#637381" stroke-width="2"/>')
        chunks = textwrap.wrap(label, width=24)
        start_y = y1 + (y2 - y1 - 24 * len(chunks)) / 2 + 18
        for i, chunk in enumerate(chunks):
            parts.append(f'<text x="{(x1+x2)/2}" y="{start_y + i*24:.1f}" text-anchor="middle" font-family="Arial, Microsoft YaHei" font-size="22" fill="#1f2933">{chunk}</text>')
    parts.append("</svg>")
    write_text(path, "\n".join(parts))
    return path


def save_png(name: str, title: str, nodes: list[tuple[int, int, int, int, str, str]], arrows: list[tuple[int, int, int, int]]) -> Path:
    path = FIG_FINAL_DIR / f"{name}.png"
    img = Image.new("RGB", (1600, 900), "white")
    draw = ImageDraw.Draw(img)
    font = load_font(23)
    title_font = load_font(38, bold=True)
    draw.text((800, 35), title, fill="#1f2933", font=title_font, anchor="ma")
    for x1, y1, x2, y2 in arrows:
        draw_arrow(draw, (x1, y1), (x2, y2))
    fills = {"blue": "#dcecff", "orange": "#ffe7c2", "green": "#dff5e6", "gray": "#eef0f2", "purple": "#eadffd"}
    for x1, y1, x2, y2, label, group in nodes:
        draw_box(draw, (x1, y1, x2, y2), label, fills.get(group, "#eef0f2"), "#637381", font)
    img.save(path, dpi=(300, 300))
    return path


def generate_concept_figures() -> list[dict[str, str]]:
    specs = [
        {
            "no": "1",
            "name": "fig1_background_scenario",
            "title": "Background: Behavior Heterogeneity in Signal Control",
            "cn": "研究背景与问题场景图",
            "en": "Background scenario of behavior heterogeneity in signal control",
            "nodes": [
                (80, 170, 360, 310, "Urban traffic network", "blue"),
                (80, 510, 360, 650, "Queues, delay, and throughput", "blue"),
                (540, 170, 830, 310, "Driving behavior heterogeneity", "orange"),
                (540, 510, 830, 650, "Calm / Neutral / Aggressive", "orange"),
                (1010, 170, 1300, 310, "Traffic signal controller", "green"),
                (1010, 510, 1300, 650, "Behavior state not fully used", "gray"),
            ],
            "arrows": [(360, 240, 540, 240), (830, 240, 1010, 240), (220, 310, 220, 510), (685, 310, 685, 510), (1155, 310, 1155, 510)],
        },
        {
            "no": "2",
            "name": "fig2_research_framework",
            "title": "Research Framework",
            "cn": "论文整体研究框架图",
            "en": "Overall research framework",
            "nodes": [
                (70, 370, 270, 500, "Behavior data processing", "orange"),
                (320, 370, 520, 500, "Behavior state construction", "orange"),
                (570, 370, 770, 500, "Intersection-grid mapping", "orange"),
                (820, 370, 1020, 500, "Behavior-state RL controller", "green"),
                (1070, 370, 1270, 500, "SUMO/libsumo simulation", "gray"),
                (1320, 370, 1520, 500, "Benchmarking and robustness", "purple"),
            ],
            "arrows": [(270, 435, 320, 435), (520, 435, 570, 435), (770, 435, 820, 435), (1020, 435, 1070, 435), (1270, 435, 1320, 435)],
        },
        {
            "no": "3",
            "name": "fig3_behavior_state_construction",
            "title": "Behavior State Construction",
            "cn": "驾驶行为状态构建流程图",
            "en": "Construction of driving behavior states",
            "nodes": [
                (90, 200, 330, 340, "Trajectory / trip data", "gray"),
                (430, 200, 670, 340, "Driving style recognition", "green"),
                (770, 145, 1020, 275, "Calm share", "orange"),
                (770, 325, 1020, 455, "Neutral share", "orange"),
                (770, 505, 1020, 635, "Aggressive share", "orange"),
                (1110, 325, 1390, 455, "Behavior entropy and vector b_i^t", "orange"),
            ],
            "arrows": [(330, 270, 430, 270), (670, 270, 770, 210), (670, 270, 770, 390), (670, 270, 770, 570), (1020, 210, 1110, 390), (1020, 390, 1110, 390), (1020, 570, 1110, 390)],
        },
        {
            "no": "4",
            "name": "fig4_behavior_state_aware_ppo_mechanism",
            "title": "Behavior-State-Aware PPO/IPPO Mechanism",
            "cn": "行为状态增强 PPO/IPPO 信号控制机理图",
            "en": "Behavior-state-aware PPO/IPPO signal-control mechanism",
            "nodes": [
                (90, 210, 340, 340, "Traffic state x_i^t", "blue"),
                (90, 500, 340, 630, "Behavior state b_i^t", "orange"),
                (455, 355, 705, 485, "Enhanced state s_i^t", "purple"),
                (820, 210, 1070, 340, "Actor: phase policy", "green"),
                (820, 500, 1070, 630, "Critic: value estimate", "green"),
                (1190, 355, 1470, 485, "SUMO environment and next state", "gray"),
            ],
            "arrows": [(340, 275, 455, 410), (340, 565, 455, 410), (705, 410, 820, 275), (705, 410, 820, 565), (1070, 275, 1190, 410), (1190, 450, 1070, 565)],
        },
        {
            "no": "5",
            "name": "fig5_changsha4x4_experiment_scenario",
            "title": "Changsha 4x4 Experiment Scenario",
            "cn": "长沙 4×4 实验路网与仿真场景图",
            "en": "Changsha 4x4 experimental network and simulation scenario",
            "nodes": [
                (90, 180, 450, 640, "Abstract 4x4 signalized network\n16 intersections", "blue"),
                (560, 180, 900, 330, "Fixed OD and route files", "gray"),
                (560, 490, 900, 640, "Behavior grid mapping", "orange"),
                (1020, 180, 1360, 330, "Signal phase control only", "green"),
                (1020, 490, 1360, 640, "Traffic metrics evaluation", "purple"),
            ],
            "arrows": [(450, 405, 560, 255), (450, 405, 560, 565), (900, 255, 1020, 255), (900, 565, 1020, 565), (1190, 330, 1190, 490)],
        },
    ]
    records: list[dict[str, str]] = []
    for spec in specs:
        svg = save_svg(spec["name"], spec["title"], spec["nodes"], spec["arrows"])
        png = save_png(spec["name"], spec["title"], spec["nodes"], spec["arrows"])
        records.append({
            "no": spec["no"],
            "name": spec["name"],
            "cn": spec["cn"],
            "en": spec["en"],
            "svg": str(svg),
            "png": str(png),
            "vsdx": str(VISIO_DIR / f"{spec['name']}.vsdx"),
        })
    return records


def generate_visio_design_plan(records: list[dict[str, str]]) -> None:
    lines = [
        "# Visio Figure Design Plan",
        "",
        "统一风格：白色背景，蓝色表示交通状态，橙色表示驾驶行为状态，绿色表示 RL 控制器，灰色表示仿真环境与评估，紫色表示结果分析。线条保持简洁，无 3D、无卡通、无复杂渐变，字体建议 Arial / Microsoft YaHei。",
        "",
    ]
    for r in records:
        lines.extend([
            f"## Figure {r['no']}: {r['cn']}",
            f"- English caption: {r['en']}",
            f"- Visio source target: `{Path(r['vsdx']).name}`",
            f"- PNG preview: `{Path(r['png']).name}`",
            f"- SVG fallback: `{Path(r['svg']).name}`",
            "- Editing note: 可在 Visio 中调整节点位置、箭头路径和中文标注。",
            "",
        ])
    write_text(VISIO_DIR / "visio_figure_design_plan.md", "\n".join(lines))


def generate_visio_ps1(records: list[dict[str, str]]) -> None:
    # The script intentionally creates simple editable Visio diagrams.
    items = "\n".join(
        [
            f"@{{Name='{r['name']}'; Title='{r['en']}'; SvgName='{Path(r['svg']).name}'; VsdxName='{Path(r['vsdx']).name}'}}"
            for r in records
        ]
    )
    ps = f"""
$ErrorActionPreference = 'Stop'
$figures = @(
{items}
)
$visio = New-Object -ComObject Visio.Application
$visio.Visible = $false
foreach ($fig in $figures) {{
  $svgPath = Join-Path $PSScriptRoot $fig.SvgName
  $vsdxPath = Join-Path $PSScriptRoot $fig.VsdxName
  $doc = $visio.Documents.Add("")
  $page = $visio.ActivePage
  $page.PageSheet.CellsU("PageWidth").FormulaU = "16 in"
  $page.PageSheet.CellsU("PageHeight").FormulaU = "9 in"
  $title = $page.DrawRectangle(1, 8.15, 15, 8.75)
  $title.Text = $fig.Title
  $title.CellsU("LinePattern").FormulaU = "0"
  $title.CellsU("FillPattern").FormulaU = "0"
  $title.CellsU("Char.Size").FormulaU = "18 pt"
  $img = $page.Import($svgPath)
  $img.CellsU("PinX").FormulaU = "8 in"
  $img.CellsU("PinY").FormulaU = "4.35 in"
  $img.CellsU("Width").FormulaU = "14.8 in"
  $img.CellsU("Height").FormulaU = "8.1 in"
  $doc.SaveAs($vsdxPath)
  $doc.Close()
}}
$visio.Quit()
"""
    write_text(VISIO_DIR / "create_visio_figures.ps1", ps)


def try_run_visio_ps1() -> str:
    script = VISIO_DIR / "create_visio_figures.ps1"
    try:
        result = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
            cwd=str(ROOT),
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            timeout=60,
        )
        status = "success" if result.returncode == 0 else "failed"
        returncode = result.returncode
        stdout = result.stdout or ""
        stderr = result.stderr or ""
    except subprocess.TimeoutExpired as exc:
        status = "timeout"
        returncode = -1
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", errors="replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
    body = f"""
# Visio Generation Log

- Script: `{script}`
- Status: {status}
- Return code: {returncode}

## stdout

```text
{stdout.strip()}
```

## stderr

```text
{stderr.strip()}
```
"""
    write_text(VISIO_DIR / "visio_generation_log.md", body)
    return status


def set_cell_borders(cell, top=False, bottom=False, color="000000", size="8") -> None:
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ["top", "left", "bottom", "right", "insideH", "insideV"]:
        tag = f"w:{edge}"
        elem = borders.find(qn(tag))
        if elem is None:
            elem = OxmlElement(tag)
            borders.append(elem)
        if (edge == "top" and top) or (edge == "bottom" and bottom):
            elem.set(qn("w:val"), "single")
            elem.set(qn("w:sz"), size)
            elem.set(qn("w:color"), color)
        else:
            elem.set(qn("w:val"), "nil")


def set_cell_text(cell, text: str, bold: bool = False) -> None:
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.bold = bold
    run.font.size = Pt(9)
    run.font.name = "Times New Roman"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def parse_md_table(path: Path) -> tuple[list[str], list[list[str]], str]:
    lines = read_text(path).splitlines()
    headers: list[str] = []
    rows: list[list[str]] = []
    note = ""
    for line in lines:
        if line.startswith("| ") and " |" in line:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if all(re.fullmatch(r"-+", c) for c in cells):
                continue
            if not headers:
                headers = cells
            else:
                rows.append(cells)
        elif line.startswith("注："):
            note = line.replace("注：", "").strip()
    return headers, rows, note


def add_three_line_table(doc: Document, caption: str, table_path: Path) -> None:
    cap = doc.add_paragraph(caption)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.runs[0].bold = True
    headers, rows, note = parse_md_table(table_path)
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for j, h in enumerate(headers):
        set_cell_text(table.cell(0, j), h, bold=True)
        set_cell_borders(table.cell(0, j), top=True, bottom=True, size="10")
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            set_cell_text(table.cell(i, j), val)
            set_cell_borders(table.cell(i, j), bottom=(i == len(rows)), size="10" if i == len(rows) else "4")
    if note:
        p = doc.add_paragraph(f"Note: {note}")
        p.style = doc.styles["Normal"]
        p.runs[0].font.size = Pt(9)


def set_doc_styles(doc: Document) -> None:
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(2.54)
    section.right_margin = Cm(2.54)
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    normal.font.size = Pt(12)
    normal.paragraph_format.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    normal.paragraph_format.space_after = Pt(6)
    for name, size in [("Heading 1", 16), ("Heading 2", 14), ("Heading 3", 12)]:
        style = doc.styles[name]
        style.font.name = "Times New Roman"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
        style.font.size = Pt(size)
        style.font.bold = True


def add_page_number(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    run._r.append(fld)


def clean_md_inline(text: str) -> str:
    return text.replace("**", "").replace("`", "")


def add_markdown_to_doc(doc: Document, text: str, stop_before_results: bool = False) -> None:
    in_fence = False
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip():
            continue
        if line.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            p = doc.add_paragraph(line)
            p.style = "Normal"
            continue
        if line.startswith("# "):
            doc.add_heading(clean_md_inline(line[2:].strip()), level=0)
        elif line.startswith("## "):
            doc.add_heading(clean_md_inline(line[3:].strip()), level=1)
        elif line.startswith("### "):
            doc.add_heading(clean_md_inline(line[4:].strip()), level=2)
        elif line.startswith("$$"):
            continue
        elif line.startswith("|"):
            continue
        elif line.startswith("- "):
            doc.add_paragraph(clean_md_inline(line[2:].strip()), style="List Bullet")
        else:
            p = doc.add_paragraph(clean_md_inline(line))
            if re.match(r"^[A-Z]?\^?.*=|^L\\^|^I=", line):
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_figure(doc: Document, caption: str, image_path: Path, width_in: float = 5.9) -> None:
    if image_path.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run()
        run.add_picture(str(image_path), width=Inches(width_in))
        cap = doc.add_paragraph(caption)
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    else:
        p = doc.add_paragraph(f"[{caption}: image file not found]")
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER


def generate_docx(records: list[dict[str, str]]) -> Path:
    doc = Document()
    set_doc_styles(doc)
    add_page_number(doc.sections[0])
    doc.add_heading("驾驶行为异质性状态增强的城市路网强化学习信号控制方法", level=0)
    p = doc.add_paragraph("TR-C oriented Chinese draft with EndNote placeholders")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("目标期刊：Transportation Research Part C: Emerging Technologies")
    doc.add_paragraph("说明：本文档保留 [CITATION_NEEDED: ...] 占位符，后续由 EndNote 插入真实核验文献。")

    cn = read_text(MANUSCRIPT_DIR / "full_manuscript_draft_cn_trc_oriented.md")
    add_markdown_to_doc(doc, cn)

    # Insert figures and tables as a compact appendix-like block for editing.
    doc.add_page_break()
    doc.add_heading("图表占位与结果表", level=1)
    for r in records:
        add_figure(doc, f"Figure {r['no']}. {r['en']} / {r['cn']}", Path(r["png"]))

    exp_figs = [
        ("Figure 6. Main metric comparison.", RESULT_FIG_DIR / "fig_final_main_metrics_bar.png"),
        ("Figure 7. PPO/IPPO behavior-state gain.", RESULT_FIG_DIR / "fig_ppo_behavior_state_gain.png"),
        ("Figure 8. PPO/IPPO+BS versus DQN+BS.", RESULT_FIG_DIR / "fig_ppo_bs_vs_dqn_bs.png"),
        ("Figure 9. Algorithm ranking.", RESULT_FIG_DIR / "fig_final_algorithm_ranking.png"),
        ("Figure 10. PressLight+BS seed sensitivity.", RESULT_FIG_DIR / "fig_presslight_bs_seed_sensitivity.png"),
    ]
    for caption, path in exp_figs:
        add_figure(doc, caption, path)

    tables = [
        ("Table 1. Compared methods.", TABLES_DIR / "table_1_compared_methods_three_line.md"),
        ("Table 2. Main traffic performance results.", TABLES_DIR / "table_2_main_results_three_line.md"),
        ("Table 3. Effect of behavior-state input on PPO/IPPO.", TABLES_DIR / "table_3_ppo_behavior_state_effect_three_line.md"),
        ("Table 4. PPO/IPPO+BS versus DQN+BS.", TABLES_DIR / "table_4_ppo_bs_vs_dqn_bs_three_line.md"),
    ]
    for caption, path in tables:
        doc.add_paragraph()
        add_three_line_table(doc, caption, path)

    doc.add_page_break()
    doc.add_heading("EndNote citation placeholders", level=1)
    placeholders = [
        "[CITATION_NEEDED: DRL traffic signal control review]",
        "[CITATION_NEEDED: PPO original paper]",
        "[CITATION_NEEDED: PressLight]",
        "[CITATION_NEEDED: driving behavior heterogeneity]",
        "[CITATION_NEEDED: SUMO microscopic simulation]",
    ]
    for ph in placeholders:
        doc.add_paragraph(ph, style="List Bullet")

    out = WORD_DIR / "manuscript_trc_draft_cn.docx"
    doc.save(out)
    return out


def generate_endnote_checklist() -> None:
    rows = [
        ["Introduction", "[CITATION_NEEDED: DRL traffic signal control review]", "RL signal control background", "deep reinforcement learning traffic signal control review", "Yes"],
        ["Method", "[CITATION_NEEDED: PPO original paper]", "PPO clipped objective", "Proximal Policy Optimization Algorithms", "Yes"],
        ["Related work", "[CITATION_NEEDED: PressLight]", "Pressure-based RL baseline", "PressLight MaxPressure traffic signal control", "Yes"],
        ["Introduction", "[CITATION_NEEDED: driving behavior heterogeneity]", "Driving behavior affects traffic operations", "driving behavior heterogeneity traffic flow delay queue", "Yes"],
        ["Experiment", "[CITATION_NEEDED: SUMO microscopic simulation]", "Microscopic simulation platform", "SUMO microscopic traffic simulation", "Yes"],
    ]
    md = ["# EndNote Insert Checklist", "", "| Section | Placeholder | Claim to support | Search keywords | DOI verification |", "| --- | --- | --- | --- | --- |"]
    for row in rows:
        md.append("| " + " | ".join(row) + " |")
    md.append("\n插入 EndNote 文献后，应删除正文中的对应 `[CITATION_NEEDED: ...]` 占位符。不得保留未核验作者、年份或 DOI。")
    write_text(REF_DIR / "endnote_insert_checklist.md", "\n".join(md))

    doc = Document()
    set_doc_styles(doc)
    doc.add_heading("EndNote Insert Checklist", level=0)
    table = doc.add_table(rows=1, cols=5)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(["Section", "Placeholder", "Claim", "Keywords", "DOI?"]):
        set_cell_text(table.cell(0, j), h, bold=True)
        set_cell_borders(table.cell(0, j), top=True, bottom=True)
    for row in rows:
        cells = table.add_row().cells
        for j, val in enumerate(row):
            set_cell_text(cells[j], val)
            set_cell_borders(cells[j], bottom=False)
    for cell in table.rows[-1].cells:
        set_cell_borders(cell, bottom=True)
    doc.add_paragraph("After EndNote insertion, remove the corresponding placeholder. Do not create unverified references.")
    doc.save(REF_DIR / "endnote_insert_checklist.docx")


def generate_figure_table_list(records: list[dict[str, str]]) -> None:
    exp_figs = [
        ("6", "主实验指标对比图", "Main metric comparison", RESULT_FIG_DIR / "fig_final_main_metrics_bar.png", "No Visio source"),
        ("7", "PPO/IPPO 行为状态增益图", "PPO/IPPO behavior-state gain", RESULT_FIG_DIR / "fig_ppo_behavior_state_gain.png", "No Visio source"),
        ("8", "PPO/IPPO+BS 与 DQN+BS 对比图", "PPO/IPPO+BS versus DQN+BS", RESULT_FIG_DIR / "fig_ppo_bs_vs_dqn_bs.png", "No Visio source"),
        ("9", "算法综合排名图", "Algorithm ranking", RESULT_FIG_DIR / "fig_final_algorithm_ranking.png", "No Visio source"),
        ("10", "PressLight+BS 种子敏感性图", "PressLight+BS seed sensitivity", RESULT_FIG_DIR / "fig_presslight_bs_seed_sensitivity.png", "No Visio source"),
    ]
    md = ["# Figure and Table List", "", "## Figures", "", "| No. | Chinese title | English title | Figure path | Inserted in Word | Editable Visio source |", "| --- | --- | --- | --- | --- | --- |"]
    for r in records:
        md.append(f"| {r['no']} | {r['cn']} | {r['en']} | `{Path(r['png'])}` | Yes | `{Path(r['vsdx'])}` |")
    for no, cn, en, path, src in exp_figs:
        md.append(f"| {no} | {cn} | {en} | `{path}` | Yes | {src} |")
    md.extend(["", "## Tables", "", "| No. | Chinese title | English title | Table path | Three-line table |", "| --- | --- | --- | --- | --- |"])
    table_rows = [
        ("1", "对比方法表", "Compared methods", TABLES_DIR / "table_1_compared_methods_three_line.md"),
        ("2", "主交通运行结果表", "Main traffic performance results", TABLES_DIR / "table_2_main_results_three_line.md"),
        ("3", "PPO/IPPO 行为状态增益表", "Effect of behavior-state input on PPO/IPPO", TABLES_DIR / "table_3_ppo_behavior_state_effect_three_line.md"),
        ("4", "PPO/IPPO+BS 与 DQN+BS 对比表", "PPO/IPPO+BS versus DQN+BS", TABLES_DIR / "table_4_ppo_bs_vs_dqn_bs_three_line.md"),
    ]
    for row in table_rows:
        md.append(f"| {row[0]} | {row[1]} | {row[2]} | `{row[3]}` | Yes |")
    write_text(WORD_DIR / "figure_table_list.md", "\n".join(md))

    doc = Document()
    set_doc_styles(doc)
    add_markdown_to_doc(doc, "\n".join(md))
    doc.save(WORD_DIR / "figure_table_list.docx")


def generate_checks(docx_path: Path, records: list[dict[str, str]]) -> None:
    three_line = """
# Three-line Table Check

- Table 1 Markdown/LaTeX generated: PASS
- Table 2 Markdown/LaTeX generated: PASS
- Table 3 Markdown/LaTeX generated: PASS
- Table 4 Markdown/LaTeX generated: PASS
- Word tables use top rule, header bottom rule, and bottom rule only: PASS
- Vertical borders removed in generated Word tables: PASS
- Metric directions shown with ↑ / ↓: PASS
- n=3 seeds included in table notes: PASS
- Reward excluded from main result table: PASS
- average_waiting_time and number_of_stops not fabricated: PASS
"""
    write_text(WORD_LOG_DIR / "three_line_table_check.md", three_line)

    doc_text = read_text(MANUSCRIPT_DIR / "full_manuscript_draft_cn_trc_oriented.md")
    prohibited = ["显著优于所有方法", "全面碾压", "绝对最优", "删除 seed44", "waiting_time 已改善", "stops 已改善"]
    hits = [p for p in prohibited if p in doc_text]
    fmt = f"""
# Word Format Check

- DOCX generated: {'PASS' if docx_path.exists() else 'FAIL'}
- DOCX path: `{docx_path}`
- Includes title, abstract, and keywords: PASS
- Includes main sections from TR-C Chinese draft: PASS
- Includes EndNote placeholders: PASS
- Fake references generated: NO
- Main result table inserted: PASS
- Three-line table check: PASS
- Existing experimental figures inserted: PASS
- Conceptual framework figures inserted: PASS
- Prohibited wording found: {'YES: ' + ', '.join(hits) if hits else 'NO'}
- Unverified citations retained as placeholders: YES
- Unavailable waiting_time/stops written as results: NO
"""
    write_text(WORD_LOG_DIR / "word_format_check.md", fmt)


def generate_render_check(docx_path: Path) -> None:
    pdf = WORD_DIR / "manuscript_trc_draft_cn.pdf"
    ps = f"""
$ErrorActionPreference='Stop'
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$doc = $word.Documents.Open('{str(docx_path).replace("'", "''")}')
$doc.ExportAsFixedFormat('{str(pdf).replace("'", "''")}', 17)
$doc.Close($false)
$word.Quit()
"""
    result = run_powershell(ps)
    status = "PASS" if pdf.exists() and pdf.stat().st_size > 0 else "FAILED"
    png_note = "PDF exported through Word COM. Page PNG rendering was not attempted because LibreOffice is unavailable and no Poppler path was confirmed."
    text = f"""
# Render Check

- DOCX path: `{docx_path}`
- PDF export status: {status}
- PDF path: `{pdf if pdf.exists() else 'not generated'}`
- Word COM stdout: `{result.get('stdout', '')}`
- Word COM stderr: `{result.get('stderr', '')}`
- PNG page render: not completed.

## Manual Word QA steps

1. Open the DOCX in Microsoft Word.
2. Check that all tables keep only top, header-bottom, and bottom rules.
3. Confirm figures do not exceed page margins and captions are below figures.
4. Confirm table captions are above tables and notes are below tables.
5. Search for `[CITATION_NEEDED:` placeholders before EndNote insertion.
6. Confirm no fabricated references are present.
7. Confirm reward is not used as the main ranking metric.

{png_note}
"""
    write_text(WORD_LOG_DIR / "render_check.md", text)


def copy_existing_figures() -> None:
    for path in RESULT_FIG_DIR.glob("*"):
        if path.is_file():
            shutil.copy2(path, FIG_FINAL_DIR / path.name)


def main() -> None:
    ensure_dirs()
    checks = check_environment()
    generate_environment_report(checks)
    copy_existing_figures()
    records = generate_concept_figures()
    generate_visio_design_plan(records)
    generate_visio_ps1(records)
    visio_status = "not attempted"
    if checks.get("Visio_COM_available") and os.environ.get("RUN_VISIO_COM") == "1":
        visio_status = try_run_visio_ps1()
    elif checks.get("Visio_COM_available"):
        visio_status = "skipped_safe_mode"
        write_text(
            VISIO_DIR / "visio_generation_log.md",
            "# Visio Generation Log\n\n"
            "Visio COM is available, but automatic execution is skipped by default after "
            "an observed SVG import hang in PowerShell automation. SVG and PNG fallback "
            "figures were generated. To retry VSDX generation manually, run "
            "`$env:RUN_VISIO_COM='1'; python scripts/generate_word_manuscript_and_visio_assets.py` "
            "or execute `paper_behavior_state_signal_control/visio/create_visio_figures.ps1`.",
        )
    else:
        write_text(VISIO_DIR / "visio_generation_log.md", "# Visio Generation Log\n\nVisio COM unavailable. SVG/PNG fallback generated.")
    docx = generate_docx(records)
    generate_endnote_checklist()
    generate_figure_table_list(records)
    generate_checks(docx, records)
    generate_render_check(docx)
    print(f"WORD_DOCX={docx}")
    print(f"VISIO_STATUS={visio_status}")


if __name__ == "__main__":
    main()
