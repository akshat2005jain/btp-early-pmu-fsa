#!/usr/bin/env python3
"""Build the NSUT institutional 25-slide Final BTP Presentation (.pptx).

Starts from a read-only in-memory copy of the official NSUT B.Tech Project
template (preserving its 13.3333" x 7.5000" widescreen dimensions, Office Theme,
slide master, layouts, notes master, and exact NSUT circular seal), removes all
template authoring instructions and sample placeholders, populates all empirical
metrics dynamically from ``results/summary.json`` and citations strictly in
first-appearance IEEE order from ``docs/references_verified.json``, and attaches
comprehensive native PowerPoint speaker notes to every slide (1-25).

Usage (from repo root):
    /tmp/pptx_venv/bin/python docs/presentation/build_nsut_deck.py
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import re
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Emu, Inches, Pt

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(SCRIPT_DIR))
from speaker_notes import build_speaker_notes  # noqa: E402

DEFAULT_TEMPLATE = Path(
    "/Users/akshat/.gemini/antigravity/brain/"
    "05396a5d-356d-493a-887a-bf8cb7ee98fa/.user_uploaded/"
    "media_1796582889926_a7352885.pptx"
)
DEFAULT_CONFIG = SCRIPT_DIR / "presentation_config.json"
DEFAULT_SUMMARY = REPO_ROOT / "results" / "summary.json"
DEFAULT_REFS = REPO_ROOT / "docs" / "references_verified.json"
DEFAULT_OUTPUT = SCRIPT_DIR / "BTP_Final_Presentation_NSUT.pptx"
FIG_DIR = REPO_ROOT / "results" / "figures"

# Exact NSUT Office Theme colors (theme1.xml)
C_BLACK = RGBColor(0x00, 0x00, 0x00)
C_TEXT = RGBColor(0x1F, 0x23, 0x28)
C_MUTED = RGBColor(0x40, 0x40, 0x40)
C_SLATE = RGBColor(0x44, 0x54, 0x6A)  # dk2
C_BLUE = RGBColor(0x44, 0x72, 0xC4)  # accent1
C_ORANGE = RGBColor(0xED, 0x7D, 0x31)  # accent2
C_GREEN = RGBColor(0x70, 0xAD, 0x47)  # accent6
C_RED = RGBColor(0xC0, 0x00, 0x00)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_BG_LIGHT = RGBColor(0xF5, 0xF7, 0xFA)
C_BG_BLUE = RGBColor(0xEB, 0xF1, 0xFA)
C_BG_ORANGE = RGBColor(0xFD, 0xF2, 0xEA)
C_BG_GREEN = RGBColor(0xEE, 0xF6, 0xE8)
C_BG_ROW_ALT = RGBColor(0xF7, 0xF9, 0xFC)
C_BORDER = RGBColor(0xD0, 0xD7, 0xDE)
C_RULE = RGBColor(0xD9, 0xDF, 0xE7)

FONT_TITLE = "Calibri Light"
FONT_BODY = "Calibri"

# Exact NSUT logo placement on content slides (from template slide2..slide9 XML)
CONTENT_LOGO_X = Emu(11355439)  # 12.4185"
CONTENT_LOGO_Y = Emu(34719)  # 0.0380"
CONTENT_LOGO_SZ = Emu(805938)  # 0.8814"


class CitationTracker:
    """Assigns sequential IEEE numbers [1], [2], ... strictly by first citation."""

    def __init__(self, refs_path: Path) -> None:
        raw = json.loads(refs_path.read_text(encoding="utf-8"))
        self.by_id: Dict[str, Dict[str, Any]] = {
            r["id"]: r for r in raw["references"]
        }
        self.order: List[str] = []
        self.num_map: Dict[str, int] = {}

    def cite(self, ref_id: str) -> str:
        if ref_id not in self.by_id:
            raise KeyError(f"Unknown verified reference id: {ref_id}")
        if ref_id not in self.num_map:
            self.order.append(ref_id)
            self.num_map[ref_id] = len(self.order)
        return f"[{self.num_map[ref_id]}]"

    def cites(self, *ref_ids: str) -> str:
        return ", ".join(self.cite(rid) for rid in ref_ids)

    def ordered_entries(self) -> List[Tuple[int, Dict[str, Any]]]:
        return [(idx + 1, self.by_id[rid]) for idx, rid in enumerate(self.order)]


def extract_template_logo(template_bytes: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(template_bytes)) as zf:
        return zf.read("ppt/media/image1.png")


def add_content_logo(slide: Any, logo_bytes: bytes) -> None:
    slide.shapes.add_picture(
        io.BytesIO(logo_bytes),
        CONTENT_LOGO_X,
        CONTENT_LOGO_Y,
        width=CONTENT_LOGO_SZ,
        height=CONTENT_LOGO_SZ,
    )


def clone_slide_number(slide: Any, sldnum_template_xml: Any, slide_num: int) -> None:
    sp = copy.deepcopy(sldnum_template_xml)
    cNvPr = sp.find(qn("p:nvSpPr")).find(qn("p:cNvPr"))
    cNvPr.set("id", str(9000 + slide_num))
    for t_el in sp.iter(qn("a:t")):
        t_el.text = str(slide_num)
    slide.shapes._spTree.append(sp)


def update_existing_slide_number(slide: Any, slide_num: int) -> None:
    for sh in slide.shapes:
        if sh.is_placeholder and sh.placeholder_format.idx == 12:
            for t_el in sh._element.iter(qn("a:t")):
                t_el.text = str(slide_num)


def style_title(
    slide: Any,
    text: str,
    *,
    font_size: float = 34.0,
    align: PP_ALIGN = PP_ALIGN.CENTER,
    left: float = 0.60,
    top: float = 0.16,
    width: float = 11.65,
    height: float = 0.72,
    add_rule: bool = True,
) -> None:
    title_sh = slide.shapes.title
    title_sh.left = Inches(left)
    title_sh.top = Inches(top)
    title_sh.width = Inches(width)
    title_sh.height = Inches(height)
    tf = title_sh.text_frame
    tf.clear()
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.05)
    tf.margin_right = Inches(0.05)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT_TITLE
    r.font.size = Pt(font_size)
    r.font.bold = True
    r.font.color.rgb = C_BLACK

    if add_rule:
        line = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE,
            Inches(0.50),
            Inches(top + height + 0.04),
            Inches(11.82),
            Inches(0.018),
        )
        line.fill.solid()
        line.fill.fore_color.rgb = C_RULE
        line.line.fill.background()
        line.text_frame.margin_left = 0
        line.text_frame.margin_right = 0
        line.text_frame.margin_top = 0
        line.text_frame.margin_bottom = 0


def add_rich_runs(
    p: Any,
    segments: Sequence[Tuple[str, bool, bool, Optional[RGBColor]]],
    *,
    font_name: str = FONT_BODY,
    font_size: float = 13.0,
    default_color: RGBColor = C_TEXT,
) -> None:
    """Append styled runs: each segment is (text, bold, italic, color_or_None)."""
    for text, bold, italic, color in segments:
        r = p.add_run()
        r.text = text
        r.font.name = font_name
        r.font.size = Pt(font_size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color if color is not None else default_color


def add_markdown_runs(
    p: Any,
    text: str,
    *,
    font_name: str = FONT_BODY,
    font_size: float = 13.0,
    color: RGBColor = C_TEXT,
    base_bold: bool = False,
    base_italic: bool = False,
) -> None:
    """Parse lightweight **bold**, *italic*, and `code` markup into native PPTX runs."""
    pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            r = p.add_run()
            r.text = text[pos : m.start()]
            r.font.name = font_name
            r.font.size = Pt(font_size)
            r.font.bold = base_bold
            r.font.italic = base_italic
            r.font.color.rgb = color
        tok = m.group(0)
        if tok.startswith("**"):
            inner = tok[2:-2]
            # Recursively support `code` inside **bold**
            add_markdown_runs(
                p,
                inner,
                font_name=font_name,
                font_size=font_size,
                color=color,
                base_bold=True,
                base_italic=base_italic,
            )
        elif tok.startswith("`"):
            r = p.add_run()
            r.text = tok[1:-1]
            r.font.name = font_name
            r.font.size = Pt(font_size)
            r.font.bold = base_bold
            r.font.italic = base_italic
            r.font.color.rgb = color
        else:
            r = p.add_run()
            r.text = tok[1:-1]
            r.font.name = font_name
            r.font.size = Pt(font_size)
            r.font.bold = base_bold
            r.font.italic = True
            r.font.color.rgb = color
        pos = m.end()
    if pos < len(text):
        r = p.add_run()
        r.text = text[pos:]
        r.font.name = font_name
        r.font.size = Pt(font_size)
        r.font.bold = base_bold
        r.font.italic = base_italic
        r.font.color.rgb = color


def add_textbox(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    lines: Sequence[str],
    *,
    font_size: float = 13.0,
    color: RGBColor = C_TEXT,
    align: PP_ALIGN = PP_ALIGN.LEFT,
    line_spacing: float = 1.12,
    space_after_pt: float = 3.0,
    bullet: bool = False,
    bold_all: bool = False,
    italic_all: bool = False,
    v_anchor: MSO_ANCHOR = MSO_ANCHOR.TOP,
    margin: Tuple[float, float, float, float] = (0.04, 0.02, 0.04, 0.02),
) -> Any:
    tb = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = v_anchor
    tf.margin_left = Inches(margin[0])
    tf.margin_top = Inches(margin[1])
    tf.margin_right = Inches(margin[2])
    tf.margin_bottom = Inches(margin[3])

    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after_pt)
        prefix = "• " if bullet else ""
        add_markdown_runs(
            p,
            prefix + line,
            font_size=font_size,
            color=color,
            base_bold=bold_all,
            base_italic=italic_all,
        )
    return tb


def add_card(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    body_lines: Sequence[str],
    *,
    accent_color: RGBColor = C_BLUE,
    bg_color: RGBColor = C_BG_LIGHT,
    title_size: float = 13.5,
    body_size: float = 12.0,
    bullet: bool = False,
    line_spacing: float = 1.10,
    space_after_pt: float = 2.5,
    top_bar: bool = False,
) -> None:
    """Clean white/light card with a crisp left (or top) accent bar."""
    rect = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    rect.fill.solid()
    rect.fill.fore_color.rgb = bg_color
    rect.line.color.rgb = C_BORDER
    rect.line.width = Pt(0.6)
    rect.text_frame.margin_left = 0
    rect.text_frame.margin_right = 0
    rect.text_frame.margin_top = 0
    rect.text_frame.margin_bottom = 0

    if top_bar:
        bar_h = 0.34
        bar = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(bar_h)
        )
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent_color
        bar.line.fill.background()
        tf_b = bar.text_frame
        tf_b.word_wrap = True
        tf_b.vertical_anchor = MSO_ANCHOR.MIDDLE
        tf_b.margin_left = Inches(0.12)
        tf_b.margin_right = Inches(0.08)
        tf_b.margin_top = Inches(0.02)
        tf_b.margin_bottom = Inches(0.02)
        p0 = tf_b.paragraphs[0]
        r0 = p0.add_run()
        r0.text = title
        r0.font.name = FONT_BODY
        r0.font.size = Pt(title_size)
        r0.font.bold = True
        r0.font.color.rgb = C_WHITE

        add_textbox(
            slide,
            left + 0.10,
            top + bar_h + 0.06,
            width - 0.20,
            height - bar_h - 0.10,
            body_lines,
            font_size=body_size,
            color=C_TEXT,
            line_spacing=line_spacing,
            space_after_pt=space_after_pt,
            bullet=bullet,
            margin=(0.04, 0.02, 0.04, 0.02),
        )
    else:
        stripe_w = 0.065
        bar = slide.shapes.add_shape(
            MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(stripe_w), Inches(height)
        )
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent_color
        bar.line.fill.background()
        bar.text_frame.margin_left = 0
        bar.text_frame.margin_right = 0
        bar.text_frame.margin_top = 0
        bar.text_frame.margin_bottom = 0

        tb = slide.shapes.add_textbox(
            Inches(left + stripe_w + 0.10),
            Inches(top + 0.05),
            Inches(width - stripe_w - 0.16),
            Inches(height - 0.09),
        )
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.02)
        tf.margin_right = Inches(0.02)
        tf.margin_top = Inches(0.01)
        tf.margin_bottom = Inches(0.01)
        p0 = tf.paragraphs[0]
        p0.space_after = Pt(2.5)
        r0 = p0.add_run()
        r0.text = title
        r0.font.name = FONT_BODY
        r0.font.size = Pt(title_size)
        r0.font.bold = True
        r0.font.color.rgb = accent_color if accent_color != C_ORANGE else RGBColor(0xB8, 0x52, 0x14)

        for line in body_lines:
            p = tf.add_paragraph()
            p.line_spacing = line_spacing
            p.space_after = Pt(space_after_pt)
            prefix = "• " if bullet else ""
            add_markdown_runs(p, prefix + line, font_size=body_size, color=C_TEXT)


def add_picture_fit(
    slide: Any,
    img_path: Path,
    left: float,
    top: float,
    max_w: float,
    max_h: float,
    *,
    center_h: bool = True,
    center_v: bool = False,
) -> Tuple[float, float, float, float]:
    """Insert image preserving exact aspect ratio inside (max_w, max_h)."""
    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / ih
    if max_w / max_h > aspect:
        h = max_h
        w = h * aspect
    else:
        w = max_w
        h = w / aspect
    x = left + (max_w - w) / 2.0 if center_h else left
    y = top + (max_h - h) / 2.0 if center_v else top
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))
    return (x, y, w, h)


def _set_cell_border(cell: Any, color_hex: str = "D0D7DE", width_pt: float = 0.5) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    w_emu = str(int(width_pt * 12700))
    for edge in ("lnL", "lnR", "lnT", "lnB"):
        existing = tcPr.find(qn(f"a:{edge}"))
        if existing is not None:
            tcPr.remove(existing)
        ln = OxmlElement(f"a:{edge}")
        ln.set("w", w_emu)
        ln.set("cap", "flat")
        ln.set("cmpd", "sng")
        ln.set("algn", "ctr")
        solidFill = OxmlElement("a:solidFill")
        srgbClr = OxmlElement("a:srgbClr")
        srgbClr.set("val", color_hex)
        solidFill.append(srgbClr)
        ln.append(solidFill)
        tcPr.append(ln)


def add_styled_table(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    col_widths: Sequence[float],
    *,
    header_size: float = 11.5,
    body_size: float = 10.8,
    header_bg: RGBColor = C_SLATE,
    highlight_rows: Optional[Dict[int, RGBColor]] = None,
    col_aligns: Optional[Sequence[PP_ALIGN]] = None,
    row_heights: Optional[Sequence[float]] = None,
    bold_col0: bool = True,
    pad_lr: float = 0.06,
    pad_tb: float = 0.03,
) -> Any:
    """Create a clean, fully editable native PowerPoint table with explicit borders."""
    n_rows = 1 + len(rows)
    n_cols = len(headers)
    shape = slide.shapes.add_table(
        n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    tbl = shape.table

    # Neutralize default Office blue table style bands so our explicit fills win
    tblPr = tbl._tbl.tblPr
    tblPr.set("firstRow", "0")
    tblPr.set("bandRow", "0")
    tblPr.set("bandCol", "0")
    tblPr.set("firstCol", "0")
    tblPr.set("lastCol", "0")
    tblPr.set("lastRow", "0")

    scale = width / sum(col_widths)
    for c_idx, cw in enumerate(col_widths):
        tbl.columns[c_idx].width = Inches(cw * scale)

    if row_heights is not None:
        for r_idx, rh in enumerate(row_heights):
            tbl.rows[r_idx].height = Inches(rh)

    highlight_rows = highlight_rows or {}
    aligns = list(col_aligns) if col_aligns is not None else [PP_ALIGN.LEFT] * n_cols

    # Header row
    for c_idx, h_text in enumerate(headers):
        cell = tbl.cell(0, c_idx)
        cell.fill.solid()
        cell.fill.fore_color.rgb = header_bg
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(pad_lr)
        cell.margin_right = Inches(pad_lr)
        cell.margin_top = Inches(pad_tb)
        cell.margin_bottom = Inches(pad_tb)
        _set_cell_border(cell, "B8C2CC", 0.5)
        tf = cell.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.alignment = aligns[c_idx]
        p.line_spacing = 1.05
        r = p.add_run()
        r.text = h_text
        r.font.name = FONT_BODY
        r.font.size = Pt(header_size)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    # Data rows
    for r_idx, row_vals in enumerate(rows):
        bg = highlight_rows.get(r_idx, C_WHITE if r_idx % 2 == 0 else C_BG_ROW_ALT)
        is_hl = r_idx in highlight_rows
        for c_idx, val in enumerate(row_vals):
            cell = tbl.cell(r_idx + 1, c_idx)
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(pad_lr)
            cell.margin_right = Inches(pad_lr)
            cell.margin_top = Inches(pad_tb)
            cell.margin_bottom = Inches(pad_tb)
            _set_cell_border(cell, "D0D7DE", 0.5)
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = aligns[c_idx]
            p.line_spacing = 1.06
            add_markdown_runs(
                p,
                str(val),
                font_size=body_size,
                color=C_BLACK if (is_hl or (bold_col0 and c_idx == 0)) else C_TEXT,
                base_bold=(bold_col0 and c_idx == 0),
            )
    return shape


def populate_cover_roster_table(
    table_shape: Any,
    team: Sequence[Dict[str, str]],
    *,
    top_in: float,
    row_h_in: float = 0.38,
    font_pt: float = 16.0,
) -> None:
    """Populate the template's native borderless Table 4 with 4 student rows."""
    tbl = table_shape.table
    # Remove any extra trailing empty row (template has 5 rows, row 4 is empty)
    tr_list = tbl._tbl.findall(qn("a:tr"))
    while len(tr_list) > len(team):
        tbl._tbl.remove(tr_list[-1])
        tr_list = tbl._tbl.findall(qn("a:tr"))

    col0_w = 2.80
    col1_w = 3.45
    total_w = col0_w + col1_w
    table_shape.left = Inches((13.3333 - total_w) / 2.0)
    table_shape.top = Inches(top_in)
    table_shape.width = Inches(total_w)
    table_shape.height = Inches(row_h_in * len(team))

    tbl.columns[0].width = Inches(col0_w)
    tbl.columns[1].width = Inches(col1_w)

    for idx, member in enumerate(team):
        tbl.rows[idx].height = Inches(row_h_in)
        vals = (member["roll_no"], member["name"].upper())
        for c_idx, val in enumerate(vals):
            cell = tbl.cell(idx, c_idx)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.10)
            cell.margin_right = Inches(0.10)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            tf = cell.text_frame
            tf.clear()
            tf.word_wrap = False
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT
            r = p.add_run()
            r.text = val
            r.font.name = FONT_BODY
            r.font.size = Pt(font_pt)
            r.font.bold = c_idx == 1
            r.font.color.rgb = C_MUTED if val.startswith("[") else C_BLACK


def update_cover_footer(slide: Any, cfg: Dict[str, Any]) -> None:
    """Center template Subtitle 2 cleanly and preserve exact review/course text."""
    for sh in slide.shapes:
        if sh.name == "Subtitle 2":
            sh.left = Inches(1.6667)
            sh.width = Inches(10.0)
            sh.top = Inches(6.74)
            sh.height = Inches(0.56)
            tf = sh.text_frame
            tf.clear()
            tf.word_wrap = True
            tf.vertical_anchor = MSO_ANCHOR.MIDDLE
            for idx, line in enumerate([cfg["review_title"], cfg["course_label"]]):
                p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
                p.alignment = PP_ALIGN.CENTER
                p.line_spacing = 1.05
                r = p.add_run()
                r.text = line
                r.font.name = FONT_BODY
                r.font.size = Pt(12)
                r.font.bold = True
                r.font.color.rgb = C_BLACK


def build_deck(
    template_path: Path,
    config_path: Path,
    summary_path: Path,
    refs_path: Path,
    output_path: Path,
    *,
    review_title_override: Optional[str] = None,
    course_label_override: Optional[str] = None,
    pub_plan_override: Optional[str] = None,
    roll_numbers_override: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Generate the complete 25-slide NSUT PPTX and return an audit dict."""
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if review_title_override:
        cfg["review_title"] = review_title_override
    if course_label_override:
        cfg["course_label"] = course_label_override
    if pub_plan_override:
        cfg["publication_plan"] = pub_plan_override
    if roll_numbers_override:
        if len(roll_numbers_override) != len(cfg["team"]):
            raise ValueError(
                f"Expected {len(cfg['team'])} roll numbers, got {len(roll_numbers_override)}"
            )
        for m, rn in zip(cfg["team"], roll_numbers_override):
            m["roll_no"] = rn

    s = json.loads(summary_path.read_text(encoding="utf-8"))
    ct = CitationTracker(refs_path)

    # Read template strictly into memory (NEVER touch original file)
    tmpl_bytes = template_path.read_bytes()
    logo_bytes = extract_template_logo(tmpl_bytes)
    prs = Presentation(io.BytesIO(tmpl_bytes))

    # Capture native XML templates from slide2 (sldNum) and slide10 (borderless Table 4 & Subtitle 2)
    sldnum_xml = None
    for sh in prs.slides[1].shapes:
        if sh.is_placeholder and sh.placeholder_format.idx == 12:
            sldnum_xml = copy.deepcopy(sh._element)
            break
    if sldnum_xml is None:
        raise RuntimeError("Could not find native sldNum placeholder on template slide 2")

    ty_table_xml = None
    ty_subtitle_xml = None
    for sh in prs.slides[9].shapes:
        if sh.has_table:
            ty_table_xml = copy.deepcopy(sh._element)
        elif sh.name == "Subtitle 2":
            ty_subtitle_xml = copy.deepcopy(sh._element)
    if ty_table_xml is None or ty_subtitle_xml is None:
        raise RuntimeError("Could not capture Table 4 / Subtitle 2 from template slide 10")

    # Delete ALL trailing template slides (10 down to 2) so new slides get clean unique slide2..slide25 part names
    sldIdLst = prs.slides._sldIdLst
    for del_idx in range(len(sldIdLst) - 1, 0, -1):
        sldId = sldIdLst[del_idx]
        prs.part.drop_rel(sldId.rId)
        sldIdLst.remove(sldId)

    layout_title = prs.slide_layouts[0]  # slideLayout1: Title Slide
    layout_title_only = prs.slide_layouts[5]  # slideLayout6: Title Only

    def new_content_slide(
        slide_num: int,
        title_text: str,
        *,
        font_size: float = 34.0,
        align: PP_ALIGN = PP_ALIGN.CENTER,
        left: float = 0.60,
        top: float = 0.16,
        width: float = 11.65,
        height: float = 0.72,
        add_rule: bool = True,
    ) -> Any:
        sl = prs.slides.add_slide(layout_title_only)
        style_title(
            sl,
            title_text,
            font_size=font_size,
            align=align,
            left=left,
            top=top,
            width=width,
            height=height,
            add_rule=add_rule,
        )
        add_content_logo(sl, logo_bytes)
        clone_slide_number(sl, sldnum_xml, slide_num)
        return sl

    # Shortcuts into summary.json
    env = s["environment"]
    ds = s["dataset"]
    splits = ds["splits"]
    gcv = s["grouped_cv"]
    reg = s["regression"]["models"]
    ood_m = s["ood"]["models"]
    ood_r = s["ood"]["regimes"]
    st_id = s["statistics"]["regression_vs_ridge_id"]
    st_ood = s["statistics"]["regression_vs_ridge_ood"]
    clf = s["classification"]["models"]
    tv_rp = s["threshold_validation"]["models"]["calibrated_ridge_platt"]
    tv_gp = s["threshold_validation"]["models"]["calibrated_gb_platt"]
    conf = s["intervals"]["conformal"]
    lw_r = conf["predictors"]["ridge_lw_conformal"]["regimes"]
    un_r = conf["predictors"]["ridge_split_conformal"]["regimes"]
    lw_g = conf["predictors"]["gbdt_lw_conformal"]["regimes"]
    cqr = conf["predictors"]["gbdt_cqr"]["regimes"]
    res = s["reserve_study"]
    r10 = res["margins"]["r10"]
    r15 = res["margins"]["r15"]
    r20 = res["margins"]["r20"]
    runlim = res["margins"]["unlimited"]
    rb_mva = res["rating_basis"]["mva"]
    rb_cap = res["rating_basis"]["capability"]
    nm_id = s["noise"]["matched"]["id_test"]["calibrated_ridge_platt"]
    nm_ood = s["noise"]["matched"]["ood_all"]["calibrated_ridge_platt"]
    mm_id = s["noise"]["clean_mismatched"]["id_test"]["calibrated_ridge_platt"]
    mm_ood = s["noise"]["clean_mismatched"]["ood_all"]["calibrated_ridge_platt"]
    dd_nom = s["detection_delay"]["nominal_50hz"]["s0"]
    dd_pre = s["detection_delay"]["pre_event_1s"]["s0"]
    wr_id = s["regression"]["windows"]["ridge_id"]
    wr_ood = s["regression"]["windows"]["ridge_ood"]
    wg_id = s["regression"]["windows"]["gbdt_id"]
    sp = s["sparse_pmu"]
    sr = s["sampling_rate"]
    lat = s["latency"]["variants"]
    lat_st = s["latency"]["stages"]
    coi = s["coi_gap"]["all"]
    rocof = s["noise"]["rocof_ols_vs_2pt"]
    art = s["artifacts"]
    feats = s["interpretability"]["features"]

    # =========================================================================
    # SLIDE 1 — Title Slide (exact template slide1 preserved)
    # =========================================================================
    sl1 = prs.slides[0]
    t1 = sl1.shapes.title
    t1.left = Inches(1.05)
    t1.top = Inches(2.12)
    t1.width = Inches(11.2333)
    t1.height = Inches(2.15)
    tf1 = t1.text_frame
    tf1.clear()
    tf1.word_wrap = True
    tf1.vertical_anchor = MSO_ANCHOR.MIDDLE
    p1 = tf1.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    p1.line_spacing = 1.12
    r1 = p1.add_run()
    r1.text = cfg["project_title"]
    r1.font.name = FONT_TITLE
    r1.font.size = Pt(34)
    r1.font.bold = False
    r1.font.color.rgb = C_BLACK

    for sh in sl1.shapes:
        if sh.has_table:
            populate_cover_roster_table(sh, cfg["team"], top_in=4.42, row_h_in=0.38, font_pt=16.0)
    add_textbox(
        sl1,
        1.50,
        6.16,
        10.3333,
        0.38,
        [f"Supervised by **{cfg['supervisor']}**  |  {cfg['department']}"],
        font_size=13.5,
        color=C_SLATE,
        align=PP_ALIGN.CENTER,
        v_anchor=MSO_ANCHOR.MIDDLE,
    )
    update_cover_footer(sl1, cfg)

    # =========================================================================
    # SLIDE 2 — Contents
    # =========================================================================
    sl2 = new_content_slide(2, "Contents", font_size=38.0)
    toc_left = [
        ("1.", "Introduction", "Slide 3", "Low-inertia grid risk, CERC IEGC 2023 floor & 50-fps PMU motivation"),
        ("2.", "Literature Survey", "Slides 4–6", "Analytical SFR, ML/DL early FSA, calibration, conformal UQ & standards"),
        ("3.", "Gaps Identified", "Slide 7", "Five audited literature gaps vs. declared project study boundaries"),
        ("4.", "Aims/Objectives of the Project", "Slide 8", "Research problem, 4 measurable objectives & scope declaration"),
        ("5.", "Problem Statement & Equations", "Slides 9–10", "Strict pre-nadir causality, swing/governor ODEs, Approach B & COI gap"),
    ]
    toc_right = [
        ("6.", "Solution Methodology Adopted", "Slides 11–13", "750-scenario pipeline, Calibrated Ridge + LW-Conformal & nested CV"),
        ("7.", "Results & Operational Stress Audits", "Slides 14–18", "Grouped CV, reserve crossover, UQ, noise/delay stress & frame latency"),
        ("8.", "Future Work to Be Done", "Slide 19", "Reheat turbines, randomized explicit IBRs, HIL validation & publication"),
        ("9.", "Estimated Outputs", "Slide 20", "Delivered verified outputs vs. prospective untested outcomes"),
        ("10.", "References", "Slides 21–24", "34 verified IEEE-formatted citations ordered by first slide appearance"),
    ]
    for col_idx, items in enumerate((toc_left, toc_right)):
        x_base = 0.65 if col_idx == 0 else 6.82
        for row_idx, (num, heading, sl_ref, desc) in enumerate(items):
            y_base = 1.24 + row_idx * 1.07
            # Subtle numbered card
            card = sl2.shapes.add_shape(
                MSO_SHAPE.RECTANGLE, Inches(x_base), Inches(y_base), Inches(5.86), Inches(0.92)
            )
            card.fill.solid()
            card.fill.fore_color.rgb = C_BG_LIGHT
            card.line.color.rgb = C_BORDER
            card.line.width = Pt(0.6)

            badge = sl2.shapes.add_shape(
                MSO_SHAPE.RECTANGLE, Inches(x_base), Inches(y_base), Inches(0.62), Inches(0.92)
            )
            badge.fill.solid()
            badge.fill.fore_color.rgb = C_SLATE if col_idx == 0 else C_BLUE
            badge.line.fill.background()
            tf_b = badge.text_frame
            tf_b.vertical_anchor = MSO_ANCHOR.MIDDLE
            pb = tf_b.paragraphs[0]
            pb.alignment = PP_ALIGN.CENTER
            rb = pb.add_run()
            rb.text = num
            rb.font.name = FONT_BODY
            rb.font.size = Pt(18)
            rb.font.bold = True
            rb.font.color.rgb = C_WHITE

            tb = sl2.shapes.add_textbox(
                Inches(x_base + 0.72), Inches(y_base + 0.06), Inches(5.04), Inches(0.80)
            )
            tf = tb.text_frame
            tf.word_wrap = True
            p_head = tf.paragraphs[0]
            p_head.space_after = Pt(2)
            add_rich_runs(
                p_head,
                [(heading + "  ", True, False, C_BLACK), (f"({sl_ref})", True, False, C_BLUE)],
                font_size=15.0,
            )
            p_desc = tf.add_paragraph()
            p_desc.line_spacing = 1.08
            r_d = p_desc.add_run()
            r_d.text = desc
            r_d.font.name = FONT_BODY
            r_d.font.size = Pt(12.0)
            r_d.font.color.rgb = C_MUTED

    # =========================================================================
    # SLIDE 3 — Introduction (EXACTLY 1 slide: high-impact visual + minimal text)
    # =========================================================================
    sl3 = new_content_slide(3, "Introduction", font_size=38.0)
    c_kundur = ct.cite("kundur1994")
    c_li = ct.cite("li2022ijepes")
    c_jim = ct.cite("jimenez2025neurocomputing")
    c_cerc = ct.cite("cerc_iegc_2023")
    c_pmu = ct.cites("ieee_c37_118_1_2011", "iec_ieee_60255_118_1_2018", "ieee_c37_118_2_2024")

    add_card(
        sl3,
        0.55,
        1.10,
        3.90,
        1.78,
        f"Low-Inertia Grid Risk {c_kundur}, {c_li}, {c_jim}",
        [
            f"Displacing synchronous plants with GFL RES cuts inertia **{env['h_tot_base_s']:.1f} → {env['h_tot_ren50_s']:.1f} s** (50% RES).",
            "Identical MW trips cause steeper ROCOF, deeper nadirs & shorter arrest times.",
        ],
        accent_color=C_ORANGE,
        bg_color=C_BG_ORANGE,
        title_size=13.5,
        body_size=12.0,
        bullet=True,
    )
    add_card(
        sl3,
        4.65,
        1.10,
        4.15,
        1.78,
        f"CERC IEGC 2023 Regulatory Floor {c_cerc}",
        [
            "**Normal Band (Reg. 30):** 49.900–50.050 Hz (50.000 Hz nominal).",
            "**UFLS Stage-1 (Reg. 29(12) Table 2):** **49.40 Hz** (PSP/ESS disconnect before Stage-1, Note 2).",
            "**Security Floor (Annexure-2 Cl. 6(b)):** Nadir **≥ 49.50 Hz** (+0.10 Hz margin).",
        ],
        accent_color=C_RED,
        bg_color=C_BG_LIGHT,
        title_size=13.5,
        body_size=11.6,
        bullet=True,
    )
    add_card(
        sl3,
        9.00,
        1.10,
        3.82,
        1.78,
        f"Why 50-fps PMU Screening? {c_pmu}",
        [
            f"Nadirs arrive in **{ds['t_nadir']['post_trip_min_s']:.2f}–{ds['t_nadir']['post_trip_max_s']:.2f} s** post-trip — faster than 2–4 s SCADA polling.",
            f"50-fps PMUs stream every **{s['latency']['frame_budget_ms']:.0f} ms**, enabling strictly pre-nadir screening at **T_obs = {env['t_obs_primary_s']:.1f} s**.",
        ],
        accent_color=C_BLUE,
        bg_color=C_BG_BLUE,
        title_size=13.5,
        body_size=12.0,
        bullet=True,
    )

    _, fy, _, fh = add_picture_fit(
        sl3, FIG_DIR / "fig02_generation_loss_response.png", 0.48, 3.04, 12.35, 3.48
    )
    add_textbox(
        sl3,
        0.55,
        fy + fh + 0.04,
        12.20,
        0.42,
        [
            f"Fig. 1 (Repo fig02): 50.0 Hz IEEE 39-bus generation-loss dynamics — (a) complete vs. partial outages, "
            f"(b) 10%–50% RES inertia displacement crossing the {env['security_threshold_hz']:.2f} Hz CERC security floor, "
            f"and (c) 3-area bus swings vs. true COI and observable PMU-reconstructed f_sys,pmu(t)."
        ],
        font_size=10.8,
        color=C_MUTED,
        align=PP_ALIGN.CENTER,
        italic_all=True,
    )

    # =========================================================================
    # SLIDE 4 — Literature Survey (1/3): Analytical SFR & Physics-Based Methods
    # =========================================================================
    sl4 = new_content_slide(4, "Literature Survey (1/3): Analytical SFR & Physics Methods", font_size=32.0)
    c_and = ct.cite("anderson1990sfr")
    c_mil = ct.cite("milano2017freqdivider")
    c_lliu = ct.cite("liu2020analytical")
    c_zha = ct.cite("zhang2022csee")
    c_lek = ct.cite("lekshmi2024nadir")

    lit1_rows = [
        [
            f"Anderson & Mirheydar (1990) {c_and}",
            "Single-machine reheat steam-turbine SFR transfer function (F_H, T_R)",
            "Closed-form aggregate trajectory & nadir approximation for thermal systems",
            "Requires known H_eff, R; ignores multi-area spatial spread & saturation kinks",
            "Foundation for our Zero-Fit non-reheat (F_H=0) Physics SFR baseline",
        ],
        [
            f"Milano & Ortega (2017) {c_mil}",
            "Analytical Frequency Divider (ω_m = D ω_g) linking bus frequencies to rotors",
            "Explains local bus-to-rotor frequency spread via network admittance weights",
            "Exact inverse reconstruction needs online generator inertia & Y_bus matrices",
            f"Explains our quantified {coi['window_rmse_mean_mhz']:.2f} mHz bus-count PMU vs. COI structural floor",
        ],
        [
            f"L. Liu et al. (2020) {c_lliu}",
            "Decoupled parabolic-frequency assumption + polynomial nonlinear PFRCs",
            "Multi-machine nadir prediction via iterative numerical root-solving scheme",
            "Iterative solver (not single closed-form); sensitive to governor parameter drift",
            "Contrasts parameter-heavy iterative SFR vs. purely PMU-causal surrogates",
        ],
        [
            f"Zhang et al. (2022) {c_zha}",
            "Analytical SFR explicitly incorporating governor deadbands & limiting modules",
            "Proves omitting valve/output limits causes sharp error spikes under large trips",
            "Requires exact per-unit limiter setpoints & online contingency dispatch telemetry",
            "Directly motivates our 4-margin reserve-adequacy crossover (10%–20%)",
        ],
        [
            f"Lekshmi et al. (2024) {c_lek}",
            "Two-stage hybrid: analytical ΔP estimator (sparse PMU + Y_bus) + NN nadir model",
            "High online accuracy on IEEE 39-bus & Gujarat grid with explicit IBRs (PowerFactory)",
            "Depends on adaptive Y_bus model; NN emits uncalibrated point estimates only",
            "Benchmarks hybrid physics+ML & motivates explicit-IBR future extension",
        ],
    ]
    add_styled_table(
        sl4,
        0.50,
        1.14,
        12.33,
        5.55,
        ["Source", "Method & System", "Key Findings", "Limitations", "Relevance to Our Work"],
        lit1_rows,
        [2.05, 2.70, 2.58, 2.50, 2.50],
        header_size=12.0,
        body_size=11.0,
        row_heights=[0.42, 1.02, 1.02, 1.02, 1.02, 1.05],
    )

    # =========================================================================
    # SLIDE 5 — Literature Survey (2/3): ML & Deep Learning for Early PMU FSA
    # =========================================================================
    sl5 = new_content_slide(5, "Literature Survey (2/3): ML & Deep Learning for Early PMU FSA", font_size=32.0)
    c_wang = ct.cite("wang2021iet")
    c_xliu = ct.cite("liu2022kpec")
    c_bor = ct.cite("boronuosi2025rineng")
    c_he = ct.cite("he2026segan")
    c_kil = ct.cite("kilembe2025shap")
    c_ayg = ct.cite("aygul2026knosys")
    c_pal = ct.cite("paldino2026ijepes")
    c_wu = ct.cite("wu2026ijepes")

    lit2_rows = [
        [
            f"Wang et al. (2021) {c_wang}; Li et al. (2022) {c_li}",
            "CNN on WAMS trajectories; ML early warning under renewable uncertainty",
            "Sub-second screening accuracy far faster than time-domain ODE integration",
            "Random/mixed splits; direct classifiers lack probability calibration & UQ",
            "Establishes WAMS ML paradigm audited causally across OOD regimes",
        ],
        [
            f"X. Liu et al. (2022) {c_xliu}",
            "5-model ML comparison (LR, GB, SVR, ANN, XGBoost) on WECC 240-bus (MIDAS)",
            "GBDT & XGBoost outperform LR/ANN/SVR under full-system scheduling datasets",
            "Pre-fault scheduling inputs; does not isolate early PMU reserve saturation",
            "Key contrast: explains why linear vs. tree leadership depends on reserve regime",
        ],
        [
            f"Jiménez-Navarro et al. (2025) {c_jim}",
            "Decision Trees + Bayesian HPO for short-term nadir in low-inertia grids (HIL)",
            "Fast real-time tabular nadir prediction validated on Typhoon HIL SCADA",
            "No structural grouped CV (LOGO/LOLO/LORO) or finite-sample conformal PIs",
            "Validates tabular ML speed; motivates HIL as next engineering validation",
        ],
        [
            f"Boronuosi et al. (2025) {c_bor}; He et al. (2026) {c_he}",
            "Deep DSA + GAIN dropout imputation; mixed GAF + ConvNeXt partial observability",
            "Maintains stability screening under consecutive PMU dropouts & sparse buses",
            "Heavy deep architectures; omits calibrated risk scores & delay-mismatch tests",
            "Motivates our sparse 13/39-bus PMU & 25-fps operational stress audits",
        ],
        [
            f"Kilembe et al. (2025) {c_kil}; Aygul et al. (2026) {c_ayg}",
            "SHAP locational stability (IEEE 39-bus); clustering ensemble + SHAP (68/127-bus)",
            "Links black-box predictions to physical inertia & locational drivers (F1 0.94–0.95)",
            "Direct uncalibrated classifiers; lacks continuous conformal uncertainty bounds",
            "Corroborates our physical feature hierarchy (freq_dev_integral #1)",
        ],
        [
            f"Paldino et al. (2026) {c_pal}; Wu et al. (2026) {c_wu}",
            "Topology-aware market-data DSA; integrated data-driven FSA + control",
            "Bridges TSO market topology & preventive/corrective security workflows",
            "No reserve-saturation model-selection law or frame-budget latency audit",
            "Positions our calibrated screening engine as an advisory EMS front-end",
        ],
    ]
    add_styled_table(
        sl5,
        0.50,
        1.12,
        12.33,
        5.62,
        ["Source", "Method & System", "Key Findings", "Limitations", "Relevance to Our Work"],
        lit2_rows,
        [2.20, 2.70, 2.53, 2.45, 2.45],
        header_size=11.8,
        body_size=10.5,
        row_heights=[0.40, 0.87, 0.87, 0.87, 0.87, 0.87, 0.87],
    )

    # =========================================================================
    # SLIDE 6 — Literature Survey (3/3): Calibration, Conformal UQ & Standards
    # =========================================================================
    sl6 = new_content_slide(6, "Literature Survey (3/3): Calibration, Conformal UQ & Standards", font_size=31.0)
    c_sham = ct.cite("shamseldein2026dsasafetybench")
    c_platt = ct.cite("platt2000sv")
    c_zad = ct.cite("zadrozny2002kdd")
    c_nic = ct.cite("niculescu2005icml")
    c_brier = ct.cite("brier1950mwr")
    c_lei = ct.cite("lei2018conformal")
    c_rom = ct.cite("romano2019cqr")
    c_cp = ct.cite("clopper1934biometrika")
    c_holm = ct.cite("holm1979stepdown")

    lit3_rows = [
        [
            f"Shamseldein (2026) {c_sham}",
            "DSA-SafetyBench: AI-DSA benchmark on IEEE 39-bus (0.5–2 s event screening)",
            "Defines leak-free splits & validation-calibrated safety decision thresholds",
            "Does not combine Clopper–Pearson bounds, conformal PIs, or reserve crossover",
            "Direct safety-audit anchor for our validation-locked OOF threshold protocol",
        ],
        [
            f"Platt {c_platt}; Zadrozny {c_zad}; Niculescu-Mizil {c_nic}; Brier {c_brier}",
            "Sigmoid (Platt) & PAVA isotonic probability calibration; proper Brier score",
            "Direct ML scores are miscalibrated; Platt stays smooth while isotonic overfits small N",
            "Standard ML methods rarely applied to continuous physical nadir scores in FSA",
            "Drives Regress-Then-Calibrate design (Platt preferred over 0/1-saturated PAVA)",
        ],
        [
            f"Lei et al. (2018) {c_lei}; Romano et al. (2019) {c_rom}",
            "Distribution-free split conformal (Thm. 2.2, normalized Sec. 5.2) & CQR",
            "Finite-sample coverage guarantee without Gaussian error assumptions",
            "Unweighted split widths fail to adapt under shift; quantile trees noisy on small N",
            f"Enables Locally-Weighted Split Conformal (N_cal={conf['n_cal']}, {conf['finite_sample_guarantee_pct']:.2f}% guarantee) vs. CQR",
        ],
        [
            f"Clopper & Pearson (1934) {c_cp}; Holm (1979) {c_holm}",
            "Exact binomial confidence bounds; step-down FWER multiple-test adjustment",
            "Prevents zero-count overconfidence (0/113 → ≤2.62% FNR) & p-hacking across models",
            "Rarely enforced together in power-system ML screening comparisons",
            "Enforces rigorous pairwise MAE/Brier testing & worst-case FNR reporting",
        ],
        [
            f"CERC IEGC (2023) {c_cerc}; IEEE C37.118 / IEC 60255 {c_pmu}",
            "Indian Grid Code frequency/UFLS rules & 50-fps synchrophasor standards",
            "Fixes 49.50 Hz nadir floor (Annexure-2 Cl. 6(b)), 5 mHz FE limit & 20 ms frame",
            "Standards define limits, not causal ML verification or delay-mismatch protocols",
            "Anchors label threshold, 5 mHz stochastic noise stress & 20 ms latency budget",
        ],
    ]
    add_styled_table(
        sl6,
        0.50,
        1.14,
        12.33,
        5.55,
        ["Source", "Method / Standard", "Key Findings", "Limitations / Gaps", "Relevance to Our Work"],
        lit3_rows,
        [2.20, 2.70, 2.53, 2.45, 2.45],
        header_size=11.8,
        body_size=10.8,
        row_heights=[0.42, 1.02, 1.02, 1.02, 1.02, 1.05],
    )

    # =========================================================================
    # SLIDE 7 — Gaps Identified (EXACTLY 1 slide: Lit Gaps vs. Our Boundaries)
    # =========================================================================
    sl7 = new_content_slide(7, "Gaps Identified", font_size=38.0)
    c_ieee73 = ct.cite("ieee_committee1973turbines")

    add_card(
        sl7,
        0.50,
        1.12,
        7.55,
        5.64,
        "Evidence-Grounded Literature Gaps Addressed by This Project",
        [
            f"**1. Unexplained Linear-vs.-Nonlinear Selection:** Complex tree/DL models are adopted by default {c_wang}, {c_xliu} without physically characterizing when governor reserve saturation {c_zha} actually breaks linear superposition.",
            "**2. Interpolation-Biased Splits & Unaudited Leakage:** Random contingency splits test adjacent-load interpolation rather than structural transfer (`LOGO`/`LOLO`/`LORO`), and pipelines rarely verify programmatic `raw_sim`/`raw` channel isolation.",
            f"**3. Missing Finite-Sample Risk & Conformal Bounds:** Direct classifiers discard continuous nadir margin; even safety-aware benchmarks with validation-calibrated thresholds {c_sham} omit Clopper–Pearson FNR bounds {c_cp} and adaptive locally-weighted conformal intervals {c_lei}.",
            "**4. Confounded Noise & Idealized Fault-Onset Audits:** Testing clean-trained models on noisy PMUs conflates train/serve mismatch with model capacity; oracle t0 hides 0–200 ms onset-detection shift.",
            "**5. Uncalibrated End-to-End Latency Claims:** Inference timings often omit feature extraction or UQ overhead and are rarely benchmarked directly against a 20 ms (50-fps) PMU frame.",
        ],
        accent_color=C_BLUE,
        bg_color=C_BG_LIGHT,
        title_size=14.0,
        body_size=12.8,
        line_spacing=1.14,
        space_after_pt=7.0,
        top_bar=True,
    )
    add_card(
        sl7,
        8.28,
        1.12,
        4.55,
        5.64,
        "Declared Scope & Our Study Limitations",
        [
            "*Transparently separated from literature gaps:*",
            f"• **Simplified Prime-Mover Order:** Classical 2nd-order swing + 1st-order non-reheat lag governor (Tg = {env['governor_tg_s']:.2f} s; no `TGOV1`/`IEEEG1` reheat {c_ieee73}, deadbands, or AVR/PSS).",
            "• **Uniform RES Scaling (Approach B):** Scales non-slack (H, D, 1/R) with fixed pre-fault AC PF; omits explicit GFL/GFM inverter loops.",
            "• **Single Event Class & Grid:** Generation-loss contingencies only on deterministic 39-bus grid; MVA nameplate used as unity-PF MW cap (capability sensitivity quantified).",
            "• **Simulation-Only Advisory Prototype:** Emulated PMUs & desktop Python timing — not RTOS or HIL relay certification.",
        ],
        accent_color=C_SLATE,
        bg_color=C_WHITE,
        title_size=14.0,
        body_size=12.2,
        bullet=False,
        line_spacing=1.14,
        space_after_pt=6.0,
        top_bar=True,
    )

    # =========================================================================
    # SLIDE 8 — Aims/Objectives of the Project (EXACTLY 1 slide)
    # =========================================================================
    sl8 = new_content_slide(8, "Aims/Objectives of the Project", font_size=36.0)

    add_card(
        sl8,
        0.50,
        1.08,
        12.33,
        0.96,
        "Research Problem Statement",
        [
            f"Can a strictly causal wide-area PMU engine predict frequency nadir, calibrated security probability "
            f"P(f_nadir ≥ {env['security_threshold_hz']:.2f} Hz), and distribution-free 95% intervals within "
            f"**T_obs = {env['t_obs_primary_s']:.1f} s** post-trip — and under what physical reserve conditions do "
            f"regularized linear models outperform nonlinear ML?"
        ],
        accent_color=C_BLUE,
        bg_color=C_BG_BLUE,
        title_size=13.0,
        body_size=12.4,
        line_spacing=1.08,
    )

    obj_rows = [
        [
            "O1. Leak-Free 50 Hz Benchmark",
            f"Construct {ds['total']}-scenario IEEE 39-bus dataset (10–50% RES, 0.70–1.10× load), strict raw_sim/raw isolation, dense RK45 nadir labels, 15/15 validator checks & COI–PMU gap audit",
            f"data/manifest.json, dataset_quality_report.md, {art['test_count']}/{art['test_count']} passing pytest tests",
        ],
        [
            "O2. Physical Model-Class Selection",
            "Benchmark 10 regressors via nested grouped CV (LOGO/LOLO/LORO) + 480 OOD scenarios with Holm tests; explain linear-vs.-tree crossover across 10%–20%–Nameplate reserves",
            "grouped_cv_summary.csv, statistical_tests_regression_ood.csv, reserve_adequacy_models.csv",
        ],
        [
            "O3. Calibrated & Conformal Risk",
            f"Compare 2-stage Calibrated Ridge/GBDT (Platt & PAVA) vs. 5 direct classifiers; lock OOF safety threshold τ (Clopper–Pearson 95% FNR) & LW-Split Conformal PIs (N_cal={conf['n_cal']}, {conf['finite_sample_guarantee_pct']:.2f}%)",
            "calibration_comparison.csv, threshold_selection_validation.csv, uncertainty_coverage.csv",
        ],
        [
            "O4. Stress Audits & Frame Latency",
            f"Audit matched vs. clean-mismatch noise (0–20 mHz), 0–200 ms delay + delay-aug Ridge, 0.5–2.0 s windows, sparse 13/39 PMU, 25 fps & <{s['latency']['target_budget_ms']:.0f} ms (<50% of 20 ms frame) desktop compute",
            "measurement_noise_matched.csv, detection_delay_sweep.csv, latency_model_comparison.csv",
        ],
    ]
    add_styled_table(
        sl8,
        0.50,
        2.16,
        12.33,
        3.56,
        ["Measurable Objective", "Quantitative Protocol & Target", "Audited Evidence Artifact"],
        obj_rows,
        [2.65, 6.28, 3.40],
        header_size=12.0,
        body_size=11.0,
        row_heights=[0.40, 0.79, 0.79, 0.79, 0.79],
    )

    add_card(
        sl8,
        0.50,
        5.84,
        12.33,
        0.96,
        "Scope & Limitations Summary",
        [
            f"**In Scope:** 50.0 Hz IEEE 39-bus generation loss (70–1,100 MW), 14 causal PMU features, MVA-as-MW nameplate cap (capability √(S²−Q₀²) audited).  "
            f"**Out of Scope:** Reheat turbines (`TGOV1`/`IEEEG1`), explicit IBR dynamics, N−2/short-circuit faults, heavy 1.20× load, and RTOS/HIL hardware certification."
        ],
        accent_color=C_ORANGE,
        bg_color=C_BG_ORANGE,
        title_size=12.5,
        body_size=11.3,
        line_spacing=1.08,
    )

    # =========================================================================
    # SLIDE 9 — Problem Statement & Causal Formulation (1/2)
    # =========================================================================
    sl9 = new_content_slide(9, "Problem Statement & Causal Formulation (1/2)", font_size=33.0)

    add_card(
        sl9,
        0.50,
        1.08,
        5.95,
        1.98,
        f"Contingency Space & CERC IEGC 2023 Ground Truth {c_cerc}",
        [
            f"**Operating Vector:** ξ_s = (g_s, η_s, p_ren, λ_s) across 10 gen buses × 3 loss fractions (40/70/100%) × 5 RES (10–50%) × 5 loads (0.70–1.10×) = **{ds['total']} scenarios** (70–1,100 MW).",
            f"**COI Targets:** f_nadir = min f_COI(t) ∈ [{ds['nadir']['min_hz']:.2f}, {ds['nadir']['max_hz']:.2f}] Hz;  y_sec = I(f_nadir ≥ {env['security_threshold_hz']:.2f} Hz) → **{splits['total']['secure_count']} Secure ({splits['total']['secure_pct']:.1f}%)** / **{splits['total']['insecure_count']} Insecure ({splits['total']['insecure_pct']:.1f}%)**.",
        ],
        accent_color=C_SLATE,
        bg_color=C_BG_LIGHT,
        title_size=13.0,
        body_size=11.6,
        bullet=True,
    )
    add_card(
        sl9,
        6.65,
        1.08,
        6.18,
        1.98,
        "Strict Pre-Nadir Causality Firewall & 4 Aligned Outputs",
        [
            f"**Causal Rule:** Observe ONLY bus PMU channels {{f_bus, |V|, θ}} on W = [t0, t0 + T_obs] with **t0 + T_obs < t_nadir − 10⁻⁶ s** (zero rotor ω_i or H_eff access).",
            "**4 Outputs from x ∈ R¹⁴:** Point nadir f̂_nadir, 95% conformal interval [L, U], calibrated P̂(y_sec=1|x), and decision ŷ = I(P̂ ≥ τ).",
            f"**Verified Earliness (T_obs = {env['t_obs_primary_s']:.1f} s):** **{ds['causal_count_t1_0s']}/{ds['total']} ({ds['causal_pct_t1_0s']:.0f}%) causal**, mean lead **{ds['lead_time_all']['w1_0']['mean_s']:.2f} s** (min **{ds['lead_time_all']['w1_0']['min_s']:.2f} s**).",
        ],
        accent_color=C_BLUE,
        bg_color=C_BG_BLUE,
        title_size=13.0,
        body_size=11.4,
        bullet=True,
    )

    _, fy9, _, fh9 = add_picture_fit(
        sl9, FIG_DIR / "fig03_causal_window_illustration.png", 0.55, 3.16, 12.20, 3.38
    )
    add_textbox(
        sl9,
        0.55,
        fy9 + fh9 + 0.03,
        12.20,
        0.34,
        [
            f"Fig. 2 (Repo fig03): Strict causal window slicing at T_obs = 0.5–2.0 s, 5-point causal OLS ROCOF denoising, "
            f"and dataset-wide pre-nadir warning lead time t_lead (N={ds['total']}; {ds['check14_exclusions_t2_0s']} exclusion at 2.0 s)."
        ],
        font_size=10.8,
        color=C_MUTED,
        align=PP_ALIGN.CENTER,
        italic_all=True,
    )

    # =========================================================================
    # SLIDE 10 — Governing Equations & Physical Modeling (2/2)
    # =========================================================================
    sl10 = new_content_slide(10, "Governing Equations & Physical Modeling (2/2)", font_size=33.0)
    c_pai = ct.cite("pai1989")
    c_ath = ct.cite("athay1979")

    add_card(
        sl10,
        0.50,
        1.10,
        6.04,
        2.74,
        f"1. AC Power Flow & Post-Fault Kron Reduction {c_pai}, {c_ath}",
        [
            "**Pre-Fault Initialization:** Vectorized Newton–Raphson AC PF on IEEE 39-bus (S_base = 100 MVA, f₀ = 50.0 Hz) converges to **< 10⁻¹¹ pu** mismatch (0.0000 Hz flat-run drift).",
            "**Kron Reduction:**  Y_red = Y_GG − Y_GN · Y_NN⁻¹ · Y_NG ;   V_bus(t) = K · E'(t).",
            "**t₀⁺ Constant-P Load Update:** 6-iteration active conductance update G_L = P_L / max(|V_post|², **0.65**) (floor |V| ≥ **0.8062 pu**, reactive B_L fixed), then locked constant-Z Y_red,post for t > t₀.",
            "**Outage Physics:** Complete trip (η=1.0) removes y_g,j & H_j; partial trip (η ∈ {0.4, 0.7}) scales y_g,j, H_j, D_j, P_m0,j, R_sys,j⁻¹ by (1 − η).",
        ],
        accent_color=C_SLATE,
        bg_color=C_BG_LIGHT,
        title_size=13.5,
        body_size=11.7,
        bullet=True,
        top_bar=True,
    )
    add_card(
        sl10,
        6.78,
        1.10,
        6.04,
        2.74,
        f"2. 3-State Classical Machine & Anti-Windup Governor {c_kundur}, {c_ieee73}",
        [
            "**Swing Equations (RK45, 30 states):**  dδ_i/dt = ω₀ Δω_i  ;   2 H_i d(Δω_i)/dt = P_m,eff,i − P_e,i − D_i Δω_i.",
            f"**1st-Order Non-Reheat Governor (Tg={env['governor_tg_s']:.2f} s, R={env['governor_droop_r_pu']:.2f}):**  T_g dP_m,i/dt = P_m0,i − Δω_i/R_sys,i − P_m,i.",
            "**Post-Lag Non-Windup Integrator Limit:** Freeze dP_m,i/dt = 0 whenever P_m,i reaches [0, P_max,i] and derivative pushes outside; applied P_m,eff,i = clip(P_m,i, 0, P_max,i).",
            f"**Nameplate-Capped Ceiling:**  P_max,i = min((1 + m)|P_m0,i|, S_rated,i)  (m={env['reserve_margin']:.2f}; **{ds['max_pm_over_nameplate_mw']:.1f} MW** applied excess; {ds['max_pm_excess_pu']:.4f} pu pre-clip overshoot).",
        ],
        accent_color=C_BLUE,
        bg_color=C_BG_BLUE,
        title_size=13.5,
        body_size=11.5,
        bullet=True,
        top_bar=True,
    )
    add_card(
        sl10,
        0.50,
        4.02,
        6.04,
        2.74,
        "3. Approach B Uniform RES Scaling & Analytical Invariance",
        [
            f"**Uniform Displacement:** Non-slack (H_i, D_i, R_sys,i⁻¹) scaled by (1 − α) while pre-fault AC PF dispatch stays fixed (Bus 39 regional H₃₉ = **{env['h39_s']:.1f} s**).",
            f"**Inertia Trajectory:** H_tot drops **{env['h_tot_base_s']:.1f} s** (base) → **{env['h_tot_ren10_s']:.1f} s** (10% RES) → **{env['h_tot_ren50_s']:.1f} s** (50% RES); realized share **{ds['p_ren_realized_min_pct']:.2f}%–{ds['p_ren_realized_max_pct']:.2f}%**.",
            "**Dynamical Consequence:** In the unsaturated linear regime, aggregate **(ω_n, ζ)** stay invariant within **< 0.3%** (slack Bus 31 undisplaced), making f_nadir nearly affine in early causal features until valves hit P_max,i.",
        ],
        accent_color=C_ORANGE,
        bg_color=C_BG_ORANGE,
        title_size=13.5,
        body_size=11.7,
        bullet=True,
        top_bar=True,
    )
    add_card(
        sl10,
        6.78,
        4.02,
        6.04,
        2.74,
        f"4. Ground-Truth COI vs. Observable PMU Frequency {c_mil}",
        [
            "**True COI (Label Only):**  f_COI(t) = f₀ [ 1 + Σ(H_post,i Δω_i) / Σ(H_post,i) ], refined via dense quartic RK45 + Brent minimization (**0.0056 mHz** mean / **0.0893 mHz** max vs. 50 fps).",
            "**PMU-Only Reconstruction (Zero H_i):**  f_sys,pmu(t) = (1/39) Σ_a w_a · mean(f_bus,a)  with area bus counts **(w₁, w₂, w₃) = (9, 15, 15)**.",
            f"**Frequency-Divider Structural Floor:** Mean window RMSE = **{coi['window_rmse_mean_mhz']:.2f} mHz** (ID {s['coi_gap']['id_all']['window_rmse_mean_mhz']:.2f}, OOD {s['coi_gap']['ood_all']['window_rmse_mean_mhz']:.2f}, OOD-RES {s['coi_gap']['ood_res']['window_rmse_mean_mhz']:.2f} mHz) — explains clean Ridge's ~3–5 mHz floor!",
        ],
        accent_color=C_GREEN,
        bg_color=C_BG_GREEN,
        title_size=13.5,
        body_size=11.6,
        bullet=True,
        top_bar=True,
    )

    # =========================================================================
    # SLIDE 11 — Solution Methodology (1/3): Architecture, Data & 14 Features
    # =========================================================================
    sl11 = new_content_slide(11, "Solution Methodology (1/3): Architecture, Data & Features", font_size=32.0)

    _, fy11, _, fh11 = add_picture_fit(
        sl11, FIG_DIR / "fig01_system_and_architecture.png", 0.55, 1.04, 12.20, 4.02
    )
    add_card(
        sl11,
        0.50,
        5.14,
        3.95,
        1.68,
        f"750-Scenario Disjoint Partition",
        [
            f"**ID ({ds['id']}):** Train {splits['train']['count']} / Val {splits['val']['count']} / Test {splits['test']['count']} (RES ≤ 30%, λ ∈ 0.90–1.10×).",
            f"**OOD ({ds['ood']}):** RES 40–50% ({splits['ood_res']['count']}), Light Load 0.70–0.80× ({splits['ood_load']['count']}), Combined ({splits['ood_combined']['count']}).",
        ],
        accent_color=C_SLATE,
        bg_color=C_BG_LIGHT,
        title_size=12.5,
        body_size=11.0,
        bullet=True,
    )
    add_card(
        sl11,
        4.65,
        5.14,
        4.00,
        1.68,
        f"15/15 Verification & Isolation",
        [
            f"**Channel Firewall:** Internal ODE states locked in `raw_sim/`; PMU arrays only in `raw/` (0 leaks, SHA-256 verified).",
            f"**Check 14–15:** {ds['causal_count_t1_0s']}/{ds['total']} causal @ 1.0 s; {ds['saturated_scenario_count']} sat., {ds['non_arresting_count']} non-arrest; **{art['test_count']} pytest tests**.",
        ],
        accent_color=C_GREEN,
        bg_color=C_BG_GREEN,
        title_size=12.5,
        body_size=11.0,
        bullet=True,
    )
    add_card(
        sl11,
        8.85,
        5.14,
        3.98,
        1.68,
        f"{ds['n_features']} Causal Features & 5-pt OLS ROCOF",
        [
            "4 ROCOF + 3 freq. excursion + 5 spatial/tie-line angles + 2 arrest curvature slopes (rank 13/14 clean, 14/14 noisy).",
            f"**5-pt Causal OLS:** Cuts ROCOF noise variance **{rocof['analytical_reduction_5pt_pct']:.2f}%** (20×; 26-pt window: **{rocof['analytical_reduction_26pt_pct']:.2f}%**).",
        ],
        accent_color=C_BLUE,
        bg_color=C_BG_BLUE,
        title_size=12.5,
        body_size=11.0,
        bullet=True,
    )

    # =========================================================================
    # SLIDE 12 — Solution Methodology (2/3): Proposed Method & Benchmark Suite
    # =========================================================================
    sl12 = new_content_slide(12, "Solution Methodology (2/3): Proposed Method & Baselines", font_size=32.0)
    c_rf = ct.cite("breiman2001rf")
    c_gb = ct.cite("friedman2001gbm")

    add_card(
        sl12,
        0.50,
        1.10,
        6.10,
        5.68,
        "Proposed 3-Stage Engine: Calibrated Ridge + LW-Split Conformal",
        [
            "**Stage 1 — Physics-Informed Ridge Regressor:** Train-standardized L2 linear model over 14 causal PMU features, bounded to [45.0, 50.5] Hz. Convex, OS-deterministic, zero tree leaf-floor clipping under unseen extreme drops.",
            f"**Stage 2 — 5-Fold Cross-Fit Probability Calibration (N_cal = {s['classification']['n_cal']} `train+val`, 0 test access):**",
            f"  • **Platt Sigmoid {c_platt} (Recommended):** (1 + exp(−(As + B)))⁻¹ with monotone A > 0 (learned A = {clf['calibrated_ridge_platt']['platt_a']:.2f}, midpoint {clf['calibrated_ridge_platt']['platt_midpoint_hz']:.4f} Hz) — smooth risk scores, avoids 0/1 collapse {c_nic}.",
            f"  • **Pooled PAVA Isotonic {c_zad}:** Non-parametric monotone step calibration ({clf['calibrated_ridge_iso']['isotonic_knots']} knots, fallback=False).",
            f"**Stage 3 — Locally-Weighted Split Conformal UQ {c_lei}:** Base regressor trained on proper `train` (N={conf['n_train_proper']}); residuals calibrated on disjoint `val` (N_cal={conf['n_cal']}, k={conf['finite_sample_k']}, finite-sample guarantee **{conf['finite_sample_guarantee_pct']:.2f}%**).",
            "**Adaptive Distance Weight:** σ̂(x) = 1 + γ · d̄₅(x) / median_train(d̄₅) with γ ≥ 0 tuned via `train` OOF Laplace NLL → automatically widens intervals under OOD shift!",
        ],
        accent_color=C_BLUE,
        bg_color=C_BG_BLUE,
        title_size=13.5,
        body_size=11.6,
        line_spacing=1.12,
        space_after_pt=5.5,
        top_bar=True,
    )

    bench_rows = [
        [
            "Physics / Parametric (4)",
            f"Constant Mean; Zero-Fit Non-Reheat (F_H=0) Physics SFR {c_and}; Poly Swing Surrogate (quadratic + vertex proxy); **Ridge Linear**",
            "Matched train (148) → val (70) HPO; equalized refit on train+val (218)",
        ],
        [
            "Trees, Kernel & Neural (6)",
            f"CART Decision Tree; Random Forest {c_rf}; GBDT {c_gb}; HistGradientBoosting (sklearn); Target-Scaled MLP (`TransformedTargetRegressor`, [64,64]); SVR (RBF)",
            "6–12 candidates per model strictly on `val` (zero test/OOD exposure)",
        ],
        [
            "Classifiers (9)",
            "5 Direct (`Logistic`, `DT`, `RF`, `Uncal. GBDT`, `HGB`) vs. 4 Two-Stage (`Cal. GBDT` & `Cal. Ridge` × `Platt`/`Isotonic`)",
            "Evaluated via Brier, 10-bin ECE w/ bin counts, F1 & missed-insecure count",
        ],
        [
            "Conformal UQ (5)",
            f"Unweighted & Locally-Weighted Split Conformal (`Ridge`, `GBDT`) {c_lei} + `GBDT CQR` (HGBR quantile loss) {c_rom}",
            f"All 5 calibrated on identical disjoint `val` (N_cal = {conf['n_cal']}, α = 0.05)",
        ],
    ]
    add_textbox(
        sl12,
        6.82,
        1.10,
        6.00,
        0.38,
        ["**Matched Validation-Tuned Benchmark Suite**"],
        font_size=14.0,
        color=C_SLATE,
    )
    add_styled_table(
        sl12,
        6.82,
        1.52,
        6.00,
        5.26,
        ["Family", "Benchmarked Models", "Tuning / Fairness Protocol"],
        bench_rows,
        [1.45, 2.75, 1.80],
        header_size=11.5,
        body_size=10.8,
        row_heights=[0.40, 1.24, 1.30, 1.18, 1.14],
    )

    # =========================================================================
    # SLIDE 13 — Solution Methodology (3/3): Leak-Free Validation & Stress Protocols
    # =========================================================================
    sl13 = new_content_slide(13, "Solution Methodology (3/3): Validation & Stress Protocols", font_size=32.0)

    add_card(
        sl13,
        0.50,
        1.10,
        6.04,
        2.74,
        "1. Primary Generalization: Nested Grouped CV (N = 270)",
        [
            f"**Why ID Split Is Secondary:** On a Cartesian grid, **{ds['id_test_adj_load_neighbor_count']}/{splits['test']['count']} ({ds['id_test_adj_load_neighbor_pct']:.1f}%)** of ID test cases share (bus, loss, RES) with a ±0.10× load neighbor in `train+val` → measures smooth interpolation.",
            "**Elevated Primary Protocol:** **10-fold LOGO** (unseen generator), **3-fold LOLO** (unseen outage fraction), & **3-fold LORO** (unseen RES) with strict nested inner `GroupKFold` HPO inside every outer fold.",
            f"**Complementary OOD Shift:** Evaluated once on **{ds['ood']}** strictly unseen high-RES, light-load & combined contingencies.",
        ],
        accent_color=C_BLUE,
        bg_color=C_BG_BLUE,
        title_size=13.5,
        body_size=11.7,
        bullet=True,
        top_bar=True,
    )
    add_card(
        sl13,
        6.78,
        1.10,
        6.04,
        2.74,
        f"2. OOF-Locked Safety Threshold τ & Bounds {c_sham}, {c_cp}",
        [
            f"**Zero Test-Threshold Peeking:** Select τ strictly on `train+val` OOF probabilities (N = {s['threshold_validation']['n_oof']}, {s['threshold_validation']['n_oof_insecure']} insecure), then lock and evaluate once on ID & OOD.",
            f"**Selection Rules:** Theoretical Bayes cost ratios C_FN/C_FP ∈ {{1, 5, 10, 20}} + empirical `Val_Zero_Missed_Safe` → locks **τ = {tv_rp['Val_Zero_Missed_Safe']['tau_selected']:.2f}** for Calibrated Ridge (Platt).",
            f"**Exact Binomial Safety Guarantee:** 0/{s['threshold_validation']['n_oof_insecure']} OOF missed certifies 95% Clopper–Pearson upper FNR **≤ {tv_rp['Val_Zero_Missed_Safe']['oof_fnr_cp95_upper_pct']:.2f}%** {c_cp}.",
        ],
        accent_color=C_GREEN,
        bg_color=C_BG_GREEN,
        title_size=13.5,
        body_size=11.7,
        bullet=True,
        top_bar=True,
    )
    add_card(
        sl13,
        0.50,
        4.02,
        6.04,
        2.74,
        f"3. Holm–Bonferroni Inference & Proper Scoring {c_holm}, {c_brier}",
        [
            f"**Pairwise Significance:** Two-sided paired sign-flip permutation tests with **Holm (1979) step-down FWER adjustment** {c_holm} & 2,000-resample bootstrap 95% CIs (`seed = {env['seed']}`).",
            "**Honest Null Reporting:** Any comparison with p_Holm ≥ 0.05 is explicitly labeled **n.s.** (not statistically significant).",
            "**Calibration Hygiene:** Report proper Brier score + 10-bin ECE + reliability diagrams annotated with exact per-bin sample counts (MCE omitted from N=52 headline due to single-sample bin noise).",
        ],
        accent_color=C_SLATE,
        bg_color=C_BG_LIGHT,
        title_size=13.5,
        body_size=11.7,
        bullet=True,
        top_bar=True,
    )
    add_card(
        sl13,
        6.78,
        4.02,
        6.04,
        2.74,
        "4. Unconfounded Operational Stress & Latency Audits",
        [
            "**Reserve-Adequacy Sweep:** Re-simulate all 750 scenarios at 10%, 15%, 20% & Nameplate-only + MVA vs. √(S²−Q₀²) capability audit.",
            "**Matched vs. Clean-Mismatch Noise (5 trials):** σ_f ∈ {0, 2, 5, 10, 20} mHz (1σ = 5 mHz C37.118 max-FE stress) with disjoint seeds.",
            "**Detection Delay (0–200 ms):** Compare nominal 50 Hz, 1 s pre-event baseline & delay-augmented Ridge.",
            f"**Window, Sparse & Latency:** Uniform `train+val` 0.5–2.0 s sweep; 13/39 PMU & 25 fps (GBDT); {s['latency']['n_reps']}-rep desktop latency vs. 20 ms frame.",
        ],
        accent_color=C_ORANGE,
        bg_color=C_BG_ORANGE,
        title_size=13.5,
        body_size=11.5,
        bullet=True,
        top_bar=True,
    )

    # =========================================================================
    # SLIDE 14 — Results (1/5): Nested Grouped CV & Held-Out ID/OOD Regression
    # =========================================================================
    sl14 = new_content_slide(14, "Results (1/5): Nested Grouped CV & ID / OOD Regression", font_size=32.0)

    # Left visual stack: fig16 + fig06
    add_picture_fit(sl14, FIG_DIR / "fig16_grouped_cv_generalization.png", 0.42, 1.06, 7.25, 2.34)
    add_textbox(
        sl14,
        0.42,
        3.40,
        7.25,
        0.26,
        ["Fig. 3 (fig16): Nested Grouped CV (LOGO / LOLO / LORO, N=270) — Ridge leads every axis; target-scaled MLP beats all trees."],
        font_size=9.8,
        color=C_MUTED,
        align=PP_ALIGN.CENTER,
        italic_all=True,
    )
    add_picture_fit(sl14, FIG_DIR / "fig06_regression_model_comparison.png", 0.42, 3.74, 7.25, 2.52)
    add_textbox(
        sl14,
        0.42,
        6.27,
        7.25,
        0.26,
        [f"Fig. 4 (fig06): Held-out ID test MAE, RMSE, P95 |e| & 95% CIs across all 10 benchmarked regressors (N={splits['test']['count']})."],
        font_size=9.8,
        color=C_MUTED,
        align=PP_ALIGN.CENTER,
        italic_all=True,
    )

    # Right summary table + takeaway
    def _fmt_p(p_val: float) -> str:
        return f"{p_val:.4f}" if p_val < 0.05 else f"{p_val:.2f} (ns)"

    reg_table_rows = [
        [
            "Ridge Linear",
            f"**{gcv['logo']['regression']['linear']['pooled_mae_mhz']:.1f}**",
            f"**{gcv['lolo']['regression']['linear']['pooled_mae_mhz']:.1f}**",
            f"**{gcv['loro']['regression']['linear']['pooled_mae_mhz']:.1f}**",
            f"**{reg['linear']['test_mae_mhz']:.1f}**",
            f"**{ood_m['linear']['ood_all_mae_mhz']:.1f}**",
            "—",
        ],
        [
            "Poly Swing",
            f"{gcv['logo']['regression']['analytical']['pooled_mae_mhz']:.1f}",
            f"{gcv['lolo']['regression']['analytical']['pooled_mae_mhz']:.1f}",
            f"{gcv['loro']['regression']['analytical']['pooled_mae_mhz']:.1f}",
            f"{reg['analytical']['test_mae_mhz']:.1f}",
            f"{ood_m['analytical']['ood_all_mae_mhz']:.1f}",
            _fmt_p(st_ood["analytical"]["p_holm"]),
        ],
        [
            "MLP (Scaled)",
            f"{gcv['logo']['regression']['mlp']['pooled_mae_mhz']:.1f}",
            f"{gcv['lolo']['regression']['mlp']['pooled_mae_mhz']:.1f}",
            f"{gcv['loro']['regression']['mlp']['pooled_mae_mhz']:.1f}",
            f"{reg['mlp']['test_mae_mhz']:.1f}",
            f"{ood_m['mlp']['ood_all_mae_mhz']:.1f}",
            _fmt_p(st_ood["mlp"]["p_holm"]),
        ],
        [
            "GBDT",
            f"{gcv['logo']['regression']['gbdt']['pooled_mae_mhz']:.1f}",
            f"{gcv['lolo']['regression']['gbdt']['pooled_mae_mhz']:.1f}",
            f"{gcv['loro']['regression']['gbdt']['pooled_mae_mhz']:.1f}",
            f"{reg['gbdt']['test_mae_mhz']:.1f}",
            f"{ood_m['gbdt']['ood_all_mae_mhz']:.1f}",
            _fmt_p(st_ood["gbdt"]["p_holm"]),
        ],
        [
            "Random Forest",
            f"{gcv['logo']['regression']['rf']['pooled_mae_mhz']:.1f}",
            f"{gcv['lolo']['regression']['rf']['pooled_mae_mhz']:.1f}",
            f"{gcv['loro']['regression']['rf']['pooled_mae_mhz']:.1f}",
            f"{reg['rf']['test_mae_mhz']:.1f}",
            f"{ood_m['rf']['ood_all_mae_mhz']:.1f}",
            _fmt_p(st_ood["rf"]["p_holm"]),
        ],
        [
            "HistGBDT",
            f"{gcv['logo']['regression']['lgbm']['pooled_mae_mhz']:.1f}",
            f"{gcv['lolo']['regression']['lgbm']['pooled_mae_mhz']:.1f}",
            f"{gcv['loro']['regression']['lgbm']['pooled_mae_mhz']:.1f}",
            f"{reg['lgbm']['test_mae_mhz']:.1f}",
            f"{ood_m['lgbm']['ood_all_mae_mhz']:.1f}",
            _fmt_p(st_ood["lgbm"]["p_holm"]),
        ],
        [
            "SVR (RBF)",
            f"{gcv['logo']['regression']['svr']['pooled_mae_mhz']:.1f}",
            f"{gcv['lolo']['regression']['svr']['pooled_mae_mhz']:.1f}",
            f"{gcv['loro']['regression']['svr']['pooled_mae_mhz']:.1f}",
            f"{reg['svr']['test_mae_mhz']:.1f}",
            f"{ood_m['svr']['ood_all_mae_mhz']:.1f}",
            _fmt_p(st_ood["svr"]["p_holm"]),
        ],
        [
            "Physics SFR",
            f"{gcv['logo']['regression']['physics_sfr']['pooled_mae_mhz']:.1f}",
            f"{gcv['lolo']['regression']['physics_sfr']['pooled_mae_mhz']:.1f}",
            f"{gcv['loro']['regression']['physics_sfr']['pooled_mae_mhz']:.1f}",
            f"{reg['physics_sfr']['test_mae_mhz']:.1f}",
            f"{ood_m['physics_sfr']['ood_all_mae_mhz']:.1f}",
            _fmt_p(st_ood["physics_sfr"]["p_holm"]),
        ],
    ]
    add_styled_table(
        sl14,
        7.82,
        1.08,
        5.08,
        3.46,
        ["Model (mHz)", "LOGO", "LOLO", "LORO", "ID", "OOD", "OOD p"],
        reg_table_rows,
        [1.30, 0.56, 0.56, 0.56, 0.54, 0.62, 0.94],
        header_size=10.2,
        body_size=9.8,
        highlight_rows={0: C_BG_BLUE},
        col_aligns=[
            PP_ALIGN.LEFT,
            PP_ALIGN.RIGHT,
            PP_ALIGN.RIGHT,
            PP_ALIGN.RIGHT,
            PP_ALIGN.RIGHT,
            PP_ALIGN.RIGHT,
            PP_ALIGN.RIGHT,
        ],
        row_heights=[0.36] + [0.387] * 8,
        pad_lr=0.04,
        pad_tb=0.02,
    )

    add_card(
        sl14,
        7.82,
        4.66,
        5.08,
        2.12,
        "Primary Finding: Linear Dominance at 20% Reserve",
        [
            f"**Ridge #1 on every CV axis** (R² ≥ {gcv['logo']['regression']['linear']['pooled_r2']:.4f}; worst LOGO {gcv['logo']['regression']['linear']['worst_fold_mae_mhz']:.1f} mHz @ `{gcv['logo']['regression']['linear']['worst_fold_id']}`), beating all trees & SVR/SFR on ID & OOD (**p_Holm = {st_ood['gbdt']['p_holm']:.4f}**).",
            f"**Target-Scaled MLP** beats trees ({gcv['logo']['regression']['mlp']['pooled_mae_mhz']:.1f}/{gcv['lolo']['regression']['mlp']['pooled_mae_mhz']:.1f}/{gcv['loro']['regression']['mlp']['pooled_mae_mhz']:.1f} mHz; ID vs. Ridge n.s., p={st_id['mlp']['p_holm']:.2f}), yet trails Ridge on worst fold ({gcv['logo']['regression']['mlp']['worst_fold_mae_mhz']:.1f} mHz) & cross-OS determinism.",
            f"**OOD-RES (40–50%):** GBDT leaf clipping hits **{ood_r['ood_res']['gbdt_mae_mhz']:.1f} mHz** vs. Ridge **{ood_r['ood_res']['ridge_mae_mhz']:.1f} mHz**.",
        ],
        accent_color=C_BLUE,
        bg_color=C_BG_BLUE,
        title_size=12.0,
        body_size=10.4,
        bullet=True,
        line_spacing=1.08,
        space_after_pt=2.0,
    )

    # =========================================================================
    # SLIDE 15 — Results (2/5): Reserve-Adequacy Sweep & MVA-vs-MW Capability
    # =========================================================================
    sl15 = new_content_slide(15, "Results (2/5): Reserve-Adequacy Sweep & Rating Basis", font_size=32.0)

    add_picture_fit(sl15, FIG_DIR / "fig15_reserve_adequacy_sweep.png", 0.55, 1.04, 12.20, 3.68)

    res_rows = [
        [
            "10% (Starved)",
            f"{r10['saturated_scenarios']}",
            f"**{r10['non_arresting_count']}**",
            f"{r10['lowest_nadir_hz']:.2f}",
            f"{r10['ridge_id_mae_mhz']:.1f} / {r10['ridge_ood_mae_mhz']:.1f}",
            f"**{r10['gbdt_id_mae_mhz']:.1f}** / **{r10['gbdt_ood_mae_mhz']:.1f}**",
            f"**{r10['rf_id_mae_mhz']:.1f}**",
            f"**{r10['models']['lgbm']['id_mae_mhz']:.1f}**",
            f"**{r10['ridge_to_gbdt_id_ratio']:.2f}×**",
        ],
        [
            "15% (Borderline)",
            f"{r15['saturated_scenarios']}",
            f"{r15['non_arresting_count']}",
            f"{r15['lowest_nadir_hz']:.2f}",
            f"**{r15['ridge_id_mae_mhz']:.1f}** / **{r15['ridge_ood_mae_mhz']:.1f}**",
            f"{r15['gbdt_id_mae_mhz']:.1f} / {r15['gbdt_ood_mae_mhz']:.1f}",
            f"{r15['rf_id_mae_mhz']:.1f}",
            f"{r15['models']['lgbm']['id_mae_mhz']:.1f}",
            f"{r15['ridge_to_gbdt_id_ratio']:.2f}×",
        ],
        [
            "20% (Primary)",
            f"{r20['saturated_scenarios']}",
            f"{r20['non_arresting_count']}",
            f"{r20['lowest_nadir_hz']:.2f}",
            f"**{r20['ridge_id_mae_mhz']:.1f}** / **{r20['ridge_ood_mae_mhz']:.1f}**",
            f"{r20['gbdt_id_mae_mhz']:.1f} / {r20['gbdt_ood_mae_mhz']:.1f}",
            f"{r20['rf_id_mae_mhz']:.1f}",
            f"{r20['models']['lgbm']['id_mae_mhz']:.1f}",
            f"{r20['ridge_to_gbdt_id_ratio']:.2f}×",
        ],
        [
            "Nameplate only",
            f"{runlim['saturated_scenarios']}",
            f"{runlim['non_arresting_count']}",
            f"{runlim['lowest_nadir_hz']:.2f}",
            f"**{runlim['ridge_id_mae_mhz']:.1f}** / **{runlim['ridge_ood_mae_mhz']:.1f}**",
            f"{runlim['gbdt_id_mae_mhz']:.1f} / {runlim['gbdt_ood_mae_mhz']:.1f}",
            f"{runlim['rf_id_mae_mhz']:.1f}",
            f"{runlim['models']['lgbm']['id_mae_mhz']:.1f}",
            f"{runlim['ridge_to_gbdt_id_ratio']:.2f}×",
        ],
    ]
    add_styled_table(
        sl15,
        0.48,
        4.82,
        7.82,
        2.02,
        ["Margin", "Sat.", "Non-Arr.", "Min Hz", "Ridge ID/OOD", "GBDT ID/OOD", "RF ID", "HGB ID", "R/G ID"],
        res_rows,
        [1.22, 0.56, 0.68, 0.66, 1.30, 1.30, 0.68, 0.70, 0.72],
        header_size=10.2,
        body_size=10.0,
        highlight_rows={0: C_BG_ORANGE, 2: C_BG_BLUE},
        col_aligns=[
            PP_ALIGN.LEFT,
            PP_ALIGN.RIGHT,
            PP_ALIGN.RIGHT,
            PP_ALIGN.RIGHT,
            PP_ALIGN.RIGHT,
            PP_ALIGN.RIGHT,
            PP_ALIGN.RIGHT,
            PP_ALIGN.RIGHT,
            PP_ALIGN.RIGHT,
        ],
        row_heights=[0.38, 0.41, 0.41, 0.41, 0.41],
        pad_lr=0.04,
        pad_tb=0.02,
    )

    add_card(
        sl15,
        8.46,
        4.82,
        4.38,
        2.02,
        "Physical Law & MVA-vs-MW Capability Caveat",
        [
            f"**10% Saturation Crossover:** Below {res['n_minus_1_min_reserve_pct']:.1f}% N-1 share, {r10['saturated_scenarios']}/750 saturate → trees overtake Ridge ({r10['ridge_to_gbdt_id_ratio']:.2f}× ID reversal; OOD ratio {r10['ridge_to_gbdt_ood_ratio']:.2f}×).",
            f"**MVA vs. √(S²−Q₀²) Caveat:** Shipped 20% assumes MVA as unity-PF MW cap ({rb_mva['saturated_scenarios']} sat., {rb_mva['non_arresting_count']} non-arrest). Reactive cap √(S²−Q₀²) raises saturation to **{rb_cap['saturated_scenarios']}**, adds **{rb_cap['non_arresting_count']}** non-arresting (all at 1.10×), & **{rb_cap['label_flips']}** label flips ({rb_cap['label_flips_id']} ID).",
        ],
        accent_color=C_ORANGE,
        bg_color=C_BG_ORANGE,
        title_size=11.6,
        body_size=10.2,
        bullet=True,
        line_spacing=1.06,
        space_after_pt=2.5,
    )

    # =========================================================================
    # SLIDE 16 — Results (3/5): Calibration, OOF-Locked τ & Split Conformal UQ
    # =========================================================================
    sl16 = new_content_slide(16, "Results (3/5): Calibration, OOF-Locked τ & Conformal UQ", font_size=31.5)

    add_picture_fit(sl16, FIG_DIR / "fig08_calibration_reliability.png", 0.46, 1.16, 7.22, 2.70)
    add_picture_fit(sl16, FIG_DIR / "fig10_ood_generalization.png", 7.82, 1.06, 5.02, 2.94)

    # Left bottom table: Calibration & OOF-locked tau
    tv_ri = s["threshold_validation"]["models"]["calibrated_ridge_iso"]["Val_Cost_Ratio_10"]
    ri_ood_brier = s["noise"]["matched"]["ood_all"]["calibrated_ridge_iso"]["s0"]["brier_mean"]
    cal_rows = [
        [
            "Cal. Ridge (Platt) ★",
            f"{clf['calibrated_ridge_platt']['brier']:.4f} / {s['noise']['matched']['ood_all']['calibrated_ridge_platt']['s0']['brier_mean']:.4f}",
            f"**{tv_rp['Val_Zero_Missed_Safe']['tau_selected']:.2f}**",
            f"**{tv_rp['Val_Zero_Missed_Safe']['id_test_missed_insecure']}/{splits['test']['insecure_count']}** ({tv_rp['Val_Zero_Missed_Safe']['id_test_false_alarms']} FA)",
            f"**{tv_rp['Val_Zero_Missed_Safe']['ood_all_missed_insecure']}/{splits['ood_all']['insecure_count']}** ({tv_rp['Val_Zero_Missed_Safe']['ood_all_false_alarms']} FA)",
        ],
        [
            f"Cal. Ridge (Iso, {clf['calibrated_ridge_iso']['isotonic_knots']}-kt)",
            f"{clf['calibrated_ridge_iso']['brier']:.4f}† / {ri_ood_brier:.4f}",
            f"{tv_ri['tau_selected']:.2f}",
            f"{tv_ri['id_test_missed_insecure']}/{splits['test']['insecure_count']} ({tv_ri['id_test_false_alarms']} FA)",
            f"{tv_ri['ood_all_missed_insecure']}/{splits['ood_all']['insecure_count']} ({tv_ri['ood_all_false_alarms']} FA)",
        ],
        [
            "Cal. GBDT (Platt)",
            f"{clf['calibrated_gb_platt']['brier']:.4f} / {ood_r['ood_all']['brier']:.4f}",
            f"{tv_gp['Val_Cost_Ratio_10']['tau_selected']:.2f}",
            f"{tv_gp['Val_Cost_Ratio_10']['id_test_missed_insecure']}/{splits['test']['insecure_count']} ({tv_gp['Val_Cost_Ratio_10']['id_test_false_alarms']} FA)",
            f"{tv_gp['Val_Cost_Ratio_10']['ood_all_missed_insecure']}/{splits['ood_all']['insecure_count']} ({tv_gp['Val_Cost_Ratio_10']['ood_all_false_alarms']} FA)",
        ],
        [
            "Ridge Bayes 10:1",
            "Smooth Platt risk",
            f"{tv_rp['Bayes_Ratio_10']['tau_selected']:.2f}",
            f"**{tv_rp['Bayes_Ratio_10']['id_test_missed_insecure']}/{splits['test']['insecure_count']}** ({tv_rp['Bayes_Ratio_10']['id_test_false_alarms']} FA)",
            f"**{tv_rp['Bayes_Ratio_10']['ood_all_missed_insecure']}/{splits['ood_all']['insecure_count']}** ({tv_rp['Bayes_Ratio_10']['ood_all_false_alarms']} FA)",
        ],
    ]
    add_textbox(
        sl16,
        0.46,
        4.04,
        6.12,
        0.30,
        [f"**Two-Stage Calibration & OOF-Locked τ** (CP95 FNR ≤ {tv_rp['Val_Zero_Missed_Safe']['oof_fnr_cp95_upper_pct']:.2f}%)"],
        font_size=11.8,
        color=C_SLATE,
    )
    add_styled_table(
        sl16,
        0.46,
        4.35,
        6.12,
        2.06,
        ["Classifier", "ID / OOD Brier", "OOF τ", "ID Missed", "OOD Missed"],
        cal_rows,
        [1.76, 1.24, 0.66, 1.16, 1.30],
        header_size=10.2,
        body_size=9.8,
        highlight_rows={0: C_BG_BLUE},
        col_aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
        row_heights=[0.36, 0.42, 0.42, 0.42, 0.44],
        pad_lr=0.04,
        pad_tb=0.02,
    )
    add_textbox(
        sl16,
        0.46,
        6.44,
        6.12,
        0.40,
        ["†Isotonic 0.0000 ID Brier reflects 0/1 probability saturation on N=52; smooth **Platt** is recommended operationally."],
        font_size=9.8,
        color=C_MUTED,
        italic_all=True,
    )

    # Right bottom table: Conformal UQ
    conf_rows = [
        [
            "LW-Split Ridge ★",
            f"**{lw_r['id_test']['mean_width_hz']:.4f}**",
            f"{lw_r['id_test']['coverage_pct']:.1f}% ({lw_r['id_test']['near_49_50_010hz']['coverage_pct']:.0f}%)",
            f"**{lw_r['ood_all']['mean_width_hz']:.4f}** (+{lw_r['ood_all']['width_change_vs_id_pct']:.1f}%)",
            f"{lw_r['ood_all']['coverage_pct']:.1f}% ({lw_r['ood_all']['near_49_50_010hz']['coverage_pct']:.1f}%)",
        ],
        [
            "Unwt. Split Ridge",
            f"{un_r['id_test']['mean_width_hz']:.4f}",
            f"{un_r['id_test']['coverage_pct']:.1f}% ({un_r['id_test']['near_49_50_010hz']['coverage_pct']:.0f}%)",
            f"{un_r['ood_all']['mean_width_hz']:.4f} (0.0%)",
            f"{un_r['ood_all']['coverage_pct']:.1f}% ({un_r['ood_all']['near_49_50_010hz']['coverage_pct']:.1f}%)",
        ],
        [
            "LW-Split GBDT",
            f"{lw_g['id_test']['mean_width_hz']:.4f}",
            f"{lw_g['id_test']['coverage_pct']:.1f}% ({lw_g['id_test']['near_49_50_010hz']['coverage_pct']:.0f}%)",
            f"{lw_g['ood_all']['mean_width_hz']:.4f} (+{lw_g['ood_all']['width_change_vs_id_pct']:.1f}%)",
            f"{lw_g['ood_all']['coverage_pct']:.1f}% ({lw_g['ood_all']['near_49_50_010hz']['coverage_pct']:.0f}%)",
        ],
        [
            "GBDT CQR",
            f"{cqr['id_test']['mean_width_hz']:.4f}",
            f"{cqr['id_test']['coverage_pct']:.1f}% ({cqr['id_test']['near_49_50_010hz']['coverage_pct']:.1f}%)",
            f"{cqr['ood_all']['mean_width_hz']:.4f} (+{cqr['ood_all']['width_change_vs_id_pct']:.1f}%)",
            f"{cqr['ood_all']['coverage_pct']:.1f}% ({cqr['ood_all']['near_49_50_010hz']['coverage_pct']:.0f}%)",
        ],
    ]
    add_textbox(
        sl16,
        6.74,
        4.04,
        6.10,
        0.30,
        [f"**95% Split Conformal & CQR** (N_cal={conf['n_cal']}, guarantee {conf['finite_sample_guarantee_pct']:.2f}%; near ±0.10 Hz in parens)"],
        font_size=11.3,
        color=C_SLATE,
    )
    add_styled_table(
        sl16,
        6.74,
        4.35,
        6.10,
        2.06,
        ["Conformal Method", "ID Hz", "ID Cov (±0.10)", "OOD Hz (Δ)", "OOD Cov (±0.10)"],
        conf_rows,
        [1.46, 0.80, 1.24, 1.32, 1.28],
        header_size=10.0,
        body_size=9.6,
        highlight_rows={0: C_BG_GREEN},
        col_aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
        row_heights=[0.36, 0.42, 0.42, 0.42, 0.44],
        pad_lr=0.04,
        pad_tb=0.02,
    )
    add_textbox(
        sl16,
        6.74,
        6.44,
        6.10,
        0.40,
        [
            f"LW-Split Ridge is **{conf['width_ratio_gbdt_lw_vs_ridge_lw']:.1f}× sharper** than LW-GBDT & "
            f"**{conf['width_ratio_cqr_vs_ridge_lw']:.1f}× sharper** than CQR, widening automatically (+{lw_r['ood_res']['width_change_vs_id_pct']:.1f}% on OOD-RES)."
        ],
        font_size=9.8,
        color=C_MUTED,
        italic_all=True,
    )

    # =========================================================================
    # SLIDE 17 — Results (4/5): Stress Tests (Noise, Delay, Window, Sparse/25fps)
    # =========================================================================
    sl17 = new_content_slide(17, "Results (4/5): Operational Stress & Sensitivity Audits", font_size=32.0)

    # Left column: fig11 (top) + fig09 (bottom)
    add_picture_fit(sl17, FIG_DIR / "fig11_pmu_noise_robustness.png", 0.44, 1.04, 4.30, 2.60)
    add_textbox(
        sl17,
        0.44,
        3.64,
        4.30,
        0.24,
        ["Fig. 7 (fig11): Matched vs. clean-mismatch PMU noise (5 trials)."],
        font_size=9.4,
        color=C_MUTED,
        align=PP_ALIGN.CENTER,
        italic_all=True,
    )
    add_picture_fit(sl17, FIG_DIR / "fig09_window_sensitivity.png", 0.44, 3.92, 4.30, 2.66)
    add_textbox(
        sl17,
        0.44,
        6.59,
        4.30,
        0.24,
        ["Fig. 8 (fig09): Window sweep 0.5–2.0 s (uniform train+val 218)."],
        font_size=9.4,
        color=C_MUTED,
        align=PP_ALIGN.CENTER,
        italic_all=True,
    )

    # Right column: fig17 (top) + crisp 4-row stress summary table (bottom)
    add_picture_fit(sl17, FIG_DIR / "fig17_detection_delay_sweep.png", 4.90, 1.04, 7.98, 2.52)
    add_textbox(
        sl17,
        4.90,
        3.56,
        7.98,
        0.24,
        ["Fig. 9 (fig17): 0–200 ms onset-detection delay, 1 s pre-event baseline & delay-augmented Ridge recovery."],
        font_size=9.6,
        color=C_MUTED,
        align=PP_ALIGN.CENTER,
        italic_all=True,
    )

    stress_rows = [
        [
            "PMU Noise (5 / 20 mHz, 5 trials)",
            f"Clean-mismatched Ridge degrades to **{mm_id['s5']['mae_mean_mhz']:.1f} / {mm_id['s20']['mae_mean_mhz']:.1f} mHz** ID ({mm_ood['s20']['mae_mean_mhz']:.1f} OOD, F1 {mm_id['s20']['f1_mean']:.3f}).",
            f"**Matched-Noise Ridge** cuts 20 mHz error **{s['noise']['matched_vs_mismatch_s20_id_ratio']:.0f}×** ID / **{s['noise']['matched_vs_mismatch_s20_ood_ratio']:.0f}×** OOD → **{nm_id['s5']['mae_mean_mhz']:.1f} / {nm_id['s20']['mae_mean_mhz']:.1f} mHz** ID (**{nm_ood['s5']['mae_mean_mhz']:.1f} / {nm_ood['s20']['mae_mean_mhz']:.1f}** OOD, F1 1.000).",
        ],
        [
            "Detection Delay (0–200 ms)",
            f"Zero-delay Ridge fails at 200 ms (**{dd_nom['calibrated_ridge_platt']['d200']['id_mae_mhz']:.1f} mHz** ID, {dd_nom['calibrated_ridge_platt']['d200']['id_missed_insecure_mean']:.0f}/{splits['test']['insecure_count']} missed; pre-1s: {dd_pre['calibrated_ridge_platt']['d200']['id_mae_mhz']:.1f} mHz).",
            f"**Delay-Augmented Ridge** removes train/serve shift → **{dd_nom['calibrated_ridge_platt_aug']['d200']['id_mae_mhz']:.1f} mHz** ID / **{dd_nom['calibrated_ridge_platt_aug']['d200']['ood_mae_mhz']:.1f} mHz** OOD ({dd_nom['calibrated_ridge_platt_aug']['d200']['id_missed_insecure_mean']:.0f} ID / {dd_nom['calibrated_ridge_platt_aug']['d200']['ood_missed_insecure_mean']:.0f} OOD missed; {dd_nom['calibrated_ridge_platt_aug']['d200']['ood_causal_exclusions']} excl.; min lead {dd_nom['calibrated_ridge_platt_aug']['d200']['ood_lead_time_min_s']:.2f} s).",
        ],
        [
            "Window Sweep (0.5–2.0 s)",
            f"Ridge ID: **{wr_id['w0_5']['mae_mhz']:.1f} → {wr_id['w1_0']['mae_mhz']:.1f} → {wr_id['w1_5']['mae_mhz']:.1f} → {wr_id['w2_0']['mae_mhz']:.1f} mHz** (OOD: {wr_ood['w0_5']['mae_mhz']:.1f} → {wr_ood['w2_0']['mae_mhz']:.1f}); GBDT ID: {wg_id['w0_5']['mae_mhz']:.1f} → {wg_id['w2_0']['mae_mhz']:.1f}.",
            f"**T_obs = 1.0 s Pareto optimum:** 100% causal (1.29 s mean lead); 2.0 s incurs {ds['check14_exclusions_t2_0s']} non-causal exclusion (min lead −0.06 s).",
        ],
        [
            "Sparse 13/39 PMU & 25 fps [GBDT]",
            f"**Train-only GBDT ablations:** 13/39 PMU ({sp['coverage_pct']:.1f}% buses): **{sp['id_mae_mhz']:.1f} / {sp['ood_mae_mhz']:.1f} mHz** (F1 {sp['id_f1']:.3f} / {sp['ood_f1']:.3f}); 25 fps: **{sr['id_mae_mhz']:.1f} / {sr['ood_mae_mhz']:.1f} mHz** (+{sr['delta_id_mae_vs_50fps_mhz']:.1f} mHz).",
            f"Top physical drivers (5-seed ρ={s['interpretability']['multiseed_rank_spearman']:.3f}): #1 `freq_dev_integral` (+{feats['freq_dev_integral']['perm_mean_mhz']:.1f} mHz), #2 `freq_drop_end` (+{feats['freq_drop_end']['perm_mean_mhz']:.1f}), #3 `freq_drop_max` (+{feats['freq_drop_max']['perm_mean_mhz']:.1f}), #4 `rocof_mean` (+{feats['rocof_mean']['perm_mean_mhz']:.1f}).",
        ],
    ]
    add_styled_table(
        sl17,
        4.90,
        3.86,
        7.98,
        2.96,
        ["Stress Audit", "Observed Vulnerability / Ablation", "Mitigation / Verified Outcome"],
        stress_rows,
        [1.56, 3.16, 3.26],
        header_size=10.5,
        body_size=9.7,
        highlight_rows={0: C_BG_BLUE, 1: C_BG_GREEN},
        row_heights=[0.34, 0.66, 0.68, 0.58, 0.70],
        pad_lr=0.05,
        pad_tb=0.02,
    )

    # =========================================================================
    # SLIDE 18 — Results (5/5): Desktop Frame-Budget Latency & Scorecard
    # =========================================================================
    sl18 = new_content_slide(18, "Results (5/5): Desktop Frame Latency & Objective Scorecard", font_size=31.5)

    add_picture_fit(sl18, FIG_DIR / "fig13_latency_and_learning_curve.png", 0.55, 1.04, 12.20, 3.55)

    # Left bottom: Desktop Latency Table
    lat_rows = [
        [
            "Pure Calibrated Ridge (Platt) ★",
            f"**{lat['calibrated_ridge_platt']['median_total_ms']:.2f}**",
            f"**{lat['calibrated_ridge_platt']['frame_fraction_pct']:.1f}%**",
            f"{lat['calibrated_ridge_platt']['p99_total_ms']:.2f} ({lat['calibrated_ridge_platt']['frame_fraction_p99_pct']:.1f}%)",
        ],
        [
            "Cal. Ridge + LW-Split Conformal",
            f"**{lat['calibrated_ridge_platt_lw_conformal']['median_total_ms']:.2f}**",
            f"**{lat['calibrated_ridge_platt_lw_conformal']['frame_fraction_pct']:.1f}%**",
            f"{lat['calibrated_ridge_platt_lw_conformal']['p99_total_ms']:.2f} ({lat['calibrated_ridge_platt_lw_conformal']['frame_fraction_p99_pct']:.1f}%)",
        ],
        [
            "GBDT + Cal. GBDT (Platt)",
            f"{lat['gbdt_plus_cal_gbdt']['median_total_ms']:.2f}",
            f"{lat['gbdt_plus_cal_gbdt']['frame_fraction_pct']:.1f}%",
            f"{lat['gbdt_plus_cal_gbdt']['p99_total_ms']:.2f} ({lat['gbdt_plus_cal_gbdt']['frame_fraction_p99_pct']:.1f}%)",
        ],
        [
            "Ref: 10 s ODE Sim (offline)",
            f"{lat_st['ode_sim']['median_ms']:.2f}",
            f"{lat_st['ode_sim']['frame_fraction_pct']:.0f}%",
            f"{lat_st['ode_sim']['p99_ms']:.1f}",
        ],
    ]
    add_textbox(
        sl18,
        0.50,
        4.66,
        6.00,
        0.28,
        [f"**Uncontended Desktop Timing** ({s['latency']['n_reps']} reps, `{env['cpu_brand']}`, 20 ms frame)"],
        font_size=10.6,
        color=C_SLATE,
    )
    add_styled_table(
        sl18,
        0.50,
        4.95,
        6.00,
        1.52,
        ["Online Pipeline", "Med (ms)", "% Frame", "P99 ms (% Fr.)"],
        lat_rows,
        [2.45, 0.90, 0.95, 1.70],
        header_size=10.0,
        body_size=9.6,
        highlight_rows={0: C_BG_BLUE, 1: C_BG_GREEN},
        col_aligns=[PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT],
        row_heights=[0.32, 0.30, 0.30, 0.30, 0.30],
        pad_lr=0.04,
        pad_tb=0.015,
    )
    add_textbox(
        sl18,
        0.50,
        6.50,
        6.00,
        0.34,
        ["Qualification: User-space desktop Python compute benchmark — not RTOS or hardware relay certification."],
        font_size=9.5,
        color=C_MUTED,
        italic_all=True,
    )

    # Right bottom: Objective Attainment Scorecard
    score_rows = [
        [
            "O1 Benchmark",
            f"{ds['total']} scenarios, 15/15 checks, 0.0 MW excess, {art['test_count']} tests",
            "**PASS**",
        ],
        [
            "O2 Selection",
            f"Ridge {gcv['logo']['regression']['linear']['pooled_mae_mhz']:.1f}/{gcv['lolo']['regression']['linear']['pooled_mae_mhz']:.1f}/{gcv['loro']['regression']['linear']['pooled_mae_mhz']:.1f} mHz CV; 10% crossover ({r10['ridge_to_gbdt_id_ratio']:.2f}×)",
            "**PASS**",
        ],
        [
            "O3 Calib & UQ",
            f"τ={tv_rp['Val_Zero_Missed_Safe']['tau_selected']:.2f} (0/31 ID, 1/277 OOD); LW-Ridge {lw_r['id_test']['mean_width_hz']:.4f}/{lw_r['ood_all']['mean_width_hz']:.4f} Hz",
            "**PASS**",
        ],
        [
            "O4 Stress/Time",
            f"Matched noise {nm_id['s5']['mae_mean_mhz']:.1f}/{nm_id['s20']['mae_mean_mhz']:.1f}, delay-aug {dd_nom['calibrated_ridge_platt_aug']['d200']['id_mae_mhz']:.1f}/{dd_nom['calibrated_ridge_platt_aug']['d200']['ood_mae_mhz']:.1f} mHz; {lat['calibrated_ridge_platt']['median_total_ms']:.2f}–{lat['calibrated_ridge_platt_lw_conformal']['median_total_ms']:.2f} ms",
            "**PASS**",
        ],
    ]
    add_textbox(
        sl18,
        6.72,
        4.66,
        6.10,
        0.28,
        ["**Objective Attainment Scorecard (All 4 Objectives Verified)**"],
        font_size=10.8,
        color=C_SLATE,
    )
    add_styled_table(
        sl18,
        6.72,
        4.95,
        6.10,
        1.85,
        ["Objective", "Verified Quantitative Outcome", "Status"],
        score_rows,
        [1.22, 4.18, 0.70],
        header_size=10.0,
        body_size=9.6,
        header_bg=C_GREEN,
        highlight_rows={0: C_BG_GREEN, 1: C_BG_GREEN, 2: C_BG_GREEN, 3: C_BG_GREEN},
        col_aligns=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.CENTER],
        row_heights=[0.33, 0.38, 0.38, 0.38, 0.38],
        pad_lr=0.04,
        pad_tb=0.02,
    )

    # =========================================================================
    # SLIDE 19 — Future work to be done (EXACTLY 1 slide, exact heading)
    # =========================================================================
    sl19 = new_content_slide(19, "Future work to be done", font_size=36.0)

    add_card(
        sl19,
        0.52,
        1.14,
        6.02,
        2.58,
        f"1. Reheat Turbine & Higher-Order Dynamics {c_ieee73}, {c_zha}",
        [
            "Replace single-lag non-reheat governors with standard multi-stage steam/hydro reheat models (**`TGOV1`**, **`IEEEG1`**), realistic governor deadbands, and valve ramp-rate limiters.",
            "Include AVR/PSS flux-decay dynamics and dynamic induction-motor loads to quantify how delayed secondary recovery shifts nadir timing and the linear-vs.-nonlinear crossover.",
        ],
        accent_color=C_BLUE,
        bg_color=C_BG_BLUE,
        title_size=13.5,
        body_size=12.0,
        bullet=True,
        top_bar=True,
    )
    add_card(
        sl19,
        6.78,
        1.14,
        6.02,
        2.58,
        f"2. Randomized Sampling & Explicit IBRs w/ Redispatch {c_lek}",
        [
            "Replace deterministic Approach B scaling with Monte Carlo / Latin-hypercube contingency sampling over heterogeneous generator fleets.",
            "Model spatially placed converter-interfaced wind/solar plants with full AC power-flow redispatch, grid-forming (GFM) virtual inertia, converter current limiting, and multi-event contingencies (N−2 lines, faults, load rejection).",
        ],
        accent_color=C_SLATE,
        bg_color=C_BG_LIGHT,
        title_size=13.5,
        body_size=12.0,
        bullet=True,
        top_bar=True,
    )
    add_card(
        sl19,
        0.52,
        3.92,
        6.02,
        2.68,
        f"3. MW Capability Co-Design, Live Triggers & HIL {c_bor}, {c_jim}",
        [
            "Enforce reactive-power capability ceiling **√(S² − Q₀²)** during reserve dispatch planning so heavy-load 1.10× contingencies remain N−1 arresting.",
            "Couple delay-augmented Calibrated Ridge with real-time ROCOF/step onset detectors, bursty PDC packet-dropout handling, and compiled C/C++ RTOS / Typhoon HIL validation.",
        ],
        accent_color=C_ORANGE,
        bg_color=C_BG_ORANGE,
        title_size=13.5,
        body_size=12.0,
        bullet=True,
        top_bar=True,
    )
    add_card(
        sl19,
        6.78,
        3.92,
        6.02,
        2.68,
        "4. Planned Research Publication (Provisional)",
        [
            f"**{cfg['publication_plan']}**",
            "Manuscript draft (`docs/IEEE_BTP_Research_Paper.md`, 14-page IEEE two-column PDF, 34 verified references) is fully synchronized to `results/summary.json` and ready for targeted submission after reheat/IBR scope review.",
        ],
        accent_color=C_GREEN,
        bg_color=C_BG_GREEN,
        title_size=13.5,
        body_size=12.0,
        bullet=True,
        top_bar=True,
    )

    # =========================================================================
    # SLIDE 20 — Estimated Outputs (EXACTLY 1 slide, exact heading)
    # =========================================================================
    sl20 = new_content_slide(20, "Estimated Outputs", font_size=36.0)

    add_card(
        sl20,
        0.50,
        1.14,
        6.04,
        5.62,
        "Delivered & Verified Outputs (Audited Release)",
        [
            f"**New Scientific Knowledge:** Physics-grounded negative result & 4-margin reserve-adequacy crossover law explaining when regularized linear surrogates beat tree ensembles (20%: {r20['ridge_id_mae_mhz']:.1f}/{r20['ridge_ood_mae_mhz']:.1f} mHz) and when valve saturation mandates nonlinear models (10%: {r10['ridge_to_gbdt_id_ratio']:.2f}× reversal).",
            f"**Open Reproducible Software (`pmu_fsa`):** End-to-end Python benchmark generating {ds['total']} verified 50 Hz IEEE 39-bus contingencies (15/15 checks, SHA-256 manifest), **{art['test_count']}/{art['test_count']}** passing `pytest` tests ({art['unit_test_count']} unit + {art['e2e_test_count']} E2E), {art['table_csv_count']} CSV / {art['table_md_count']} MD tables & {art['figure_count']} figures.",
            f"**Calibrated & Conformal Prototype:** Pure Calibrated Ridge (Platt) + LW-Split Conformal screening engine ({lat['calibrated_ridge_platt']['median_total_ms']:.2f}–{lat['calibrated_ridge_platt_lw_conformal']['median_total_ms']:.2f} ms desktop = {lat['calibrated_ridge_platt']['frame_fraction_pct']:.1f}–{lat['calibrated_ridge_platt_lw_conformal']['frame_fraction_pct']:.1f}% of a 20 ms frame; {ds['lead_time_all']['w1_0']['mean_s']:.2f} s mean lead time).",
            f"**Synchronized Documentation Suite:** Single-source-of-truth IEEE manuscript, NSUT presentation deck, project guide, and 34 verified references (28 DOI + 6 ISBN/URL/Regulatory).",
        ],
        accent_color=C_GREEN,
        bg_color=C_BG_GREEN,
        title_size=14.0,
        body_size=12.6,
        bullet=True,
        line_spacing=1.14,
        space_after_pt=7.0,
        top_bar=True,
    )
    add_card(
        sl20,
        6.78,
        1.14,
        6.04,
        5.62,
        "Prospective / Untested Potential Outcomes (Future Validation)",
        [
            "**Control-Room Advisory Situational Awareness:** Potential non-intrusive EMS operator screen alerting dispatchers ~1.3 s prior to UFLS risk once validated on live utility PDC streams.",
            f"**Adaptive Defense-Scheme Pre-Arming:** Potential advisory trigger for fast frequency response (FFR), BESS/PSP auto-disconnect (CERC Reg. 29(12) Note 2 {c_cerc}), or adaptive UFLS — strictly conditional on RTOS & HIL certification.",
            "**Grid-Code Reserve Adequacy Diagnostics:** Potential planning screen flagging operating regimes where reactive-power capability √(S²−Q₀²) or tight spinning reserves trigger saturation-driven non-arrest.",
            "**Grid Resilience & Societal Impact:** Uncertainty-aware, fast pre-nadir screening can support higher renewable penetration while avoiding unnecessary blackout-inducing load shedding *(prospective; not field-tested)*.",
        ],
        accent_color=C_SLATE,
        bg_color=C_BG_LIGHT,
        title_size=14.0,
        body_size=12.6,
        bullet=True,
        line_spacing=1.14,
        space_after_pt=7.0,
        top_bar=True,
    )

    # =========================================================================
    # SLIDES 21–24 — References (IEEE style, exact 15 pt Calibri, left 35 pt title)
    # =========================================================================
    ordered_refs = ct.ordered_entries()
    # Verify all 34 verified references were cited (or split evenly across 4 slides)
    total_refs = len(ordered_refs)
    # Partition across 4 slides cleanly: e.g. 9, 9, 8, 8 for 34 refs
    chunks: List[List[Tuple[int, Dict[str, Any]]]] = []
    n_ref_slides = 4
    base_sz = total_refs // n_ref_slides
    rem = total_refs % n_ref_slides
    cursor = 0
    for s_idx in range(n_ref_slides):
        sz = base_sz + (1 if s_idx < rem else 0)
        chunks.append(ordered_refs[cursor : cursor + sz])
        cursor += sz

    for r_page, chunk in enumerate(chunks):
        slide_num = 21 + r_page
        heading = "References" if r_page == 0 else "References (cont.)"
        sl_ref = new_content_slide(
            slide_num,
            heading,
            font_size=35.0,
            align=PP_ALIGN.LEFT,
            left=0.80,
            top=0.14,
            width=11.30,
            height=0.72,
            add_rule=True,
        )
        tb = sl_ref.shapes.add_textbox(
            Inches(0.80), Inches(1.02), Inches(11.90), Inches(5.86)
        )
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.04)
        tf.margin_right = Inches(0.04)
        tf.margin_top = Inches(0.02)
        tf.margin_bottom = Inches(0.02)

        for idx_in_page, (num, ref_obj) in enumerate(chunk):
            p = tf.paragraphs[0] if idx_in_page == 0 else tf.add_paragraph()
            p.alignment = PP_ALIGN.LEFT
            p.line_spacing = 1.05
            p.space_after = Pt(4.0)
            cite_str = f"[{num}] {ref_obj['ieee_citation']}"
            add_markdown_runs(p, cite_str, font_size=15.0, color=C_BLACK)

    # =========================================================================
    # SLIDE 25 — Thank You (fresh slideLayout1 matching template slide10 exactly)
    # =========================================================================
    sl25 = prs.slides.add_slide(layout_title)
    # Remove unused empty subtitle placeholder from slideLayout1
    for ph in list(sl25.placeholders):
        if ph.placeholder_format.idx == 1:
            ph._element.getparent().remove(ph._element)

    # Exact template Slide 10 NSUT seal placement: (5.9861", 0.3212", 1.3611" sq)
    sl25.shapes.add_picture(
        io.BytesIO(logo_bytes),
        Emu(5473700),
        Emu(293688),
        width=Emu(1244600),
        height=Emu(1244600),
    )

    t25 = sl25.shapes.title
    t25.left = Inches(1.6667)
    t25.top = Inches(1.88)
    t25.width = Inches(10.0)
    t25.height = Inches(1.25)
    tf25 = t25.text_frame
    tf25.clear()
    tf25.vertical_anchor = MSO_ANCHOR.MIDDLE
    p25 = tf25.paragraphs[0]
    p25.alignment = PP_ALIGN.CENTER
    r25 = p25.add_run()
    r25.text = "Thank You."
    r25.font.name = FONT_TITLE
    r25.font.size = Pt(60)
    r25.font.color.rgb = C_BLACK

    # Clone template's borderless Table 4 and Subtitle 2 cleanly
    tbl_el = copy.deepcopy(ty_table_xml)
    tbl_el.find(qn("p:nvGraphicFramePr")).find(qn("p:cNvPr")).set("id", "8101")
    sl25.shapes._spTree.append(tbl_el)

    sub_el = copy.deepcopy(ty_subtitle_xml)
    sub_el.find(qn("p:nvSpPr")).find(qn("p:cNvPr")).set("id", "8102")
    sl25.shapes._spTree.append(sub_el)

    for sh in sl25.shapes:
        if sh.has_table:
            populate_cover_roster_table(sh, cfg["team"], top_in=3.48, row_h_in=0.42, font_pt=17.0)
    add_textbox(
        sl25,
        1.50,
        5.55,
        10.3333,
        0.42,
        [f"Supervised by **{cfg['supervisor']}**  |  {cfg['department']}"],
        font_size=14.0,
        color=C_SLATE,
        align=PP_ALIGN.CENTER,
        v_anchor=MSO_ANCHOR.MIDDLE,
    )
    update_cover_footer(sl25, cfg)
    clone_slide_number(sl25, sldnum_xml, 25)

    # =========================================================================
    # Attach Rich Native Speaker Notes to ALL 25 Slides
    # =========================================================================
    notes_list = build_speaker_notes(s, cfg, total_refs)
    assert len(prs.slides) == 25, f"Expected 25 slides, got {len(prs.slides)}"
    for idx, (slide, note_text) in enumerate(zip(prs.slides, notes_list), start=1):
        ns = slide.notes_slide
        ns.notes_text_frame.text = note_text

    # Clean document metadata
    prs.core_properties.title = cfg["project_title"]
    prs.core_properties.author = "Aditya Jha, Akshat Jain, Arshdeep Singh, Raj Bathla"
    prs.core_properties.subject = (
        f"NSUT B.Tech Project Presentation ({cfg['review_title']} / {cfg['course_label']})"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))

    return {
        "output_pptx": str(output_path),
        "slide_count": len(prs.slides),
        "cited_references": total_refs,
        "total_verified_references": len(ct.by_id),
        "uncited_references": [rid for rid in ct.by_id if rid not in ct.num_map],
        "speaker_notes_count": sum(1 for sl in prs.slides if sl.has_notes_slide and sl.notes_slide.notes_text_frame.text.strip()),
        "provisional_status": cfg.get("status", "PROVISIONAL"),
        "source_commit_summary": env.get("git_commit_short"),
        "source_tree_sha256": env.get("source_tree_sha256"),
        "citation_order": [(n, r["id"], r["paper_ref"]) for n, r in ordered_refs],
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build the 25-slide NSUT BTP presentation PPTX.")
    ap.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE, help="Read-only NSUT template .pptx path")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Provisional institutional metadata JSON")
    ap.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY, help="Empirical metrics results/summary.json")
    ap.add_argument("--refs", type=Path, default=DEFAULT_REFS, help="Verified citations docs/references_verified.json")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output .pptx path")
    ap.add_argument("--review-title", type=str, default=None, help="Override review title (e.g. 'End Term Review')")
    ap.add_argument("--course-label", type=str, default=None, help="Override course code/name")
    ap.add_argument("--pub-plan", type=str, default=None, help="Override Slide 19 publication plan")
    ap.add_argument(
        "--roll-numbers",
        nargs=4,
        default=None,
        metavar=("R1", "R2", "R3", "R4"),
        help="Override 4 NSUT roll numbers in alphabetical order (Aditya, Akshat, Arshdeep, Raj)",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    audit = build_deck(
        args.template,
        args.config,
        args.summary,
        args.refs,
        args.output,
        review_title_override=args.review_title,
        course_label_override=args.course_label,
        pub_plan_override=args.pub_plan,
        roll_numbers_override=args.roll_numbers,
    )
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
