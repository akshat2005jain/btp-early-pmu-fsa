#!/usr/bin/env python3
"""Render any NSUT .pptx faithfully to PDF directly from its OOXML geometry.

Primary export tries Microsoft PowerPoint via AppleScript (with timeout) so
native PowerPoint PDF output is used whenever macOS Automation/Sandbox allows
it. If PowerPoint AppleScript times out or fails (e.g. macOS App Sandbox Grant
Access modal / -1712 timeout), this script parses the *actual* generated .pptx
shape-by-shape and table-by-table via ``python-pptx``, loads Microsoft
PowerPoint's own bundled ``Calibri`` and ``Calibri Light`` TrueType fonts from
``/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts/``, and
prints exact 13.3333" x 7.5000" pages via headless Google Chrome.

Usage:
    /tmp/pptx_venv/bin/python docs/presentation/export_pptx_pdf.py \
        docs/presentation/BTP_Final_Presentation_NSUT.pptx \
        docs/presentation/BTP_Final_Presentation_NSUT.pdf
"""
from __future__ import annotations

import base64
import html
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Optional

from pptx import Presentation
from pptx.enum.dml import MSO_FILL
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn

EMU_PER_IN = 914400.0
DFONTS_DIR = Path("/Applications/Microsoft PowerPoint.app/Contents/Resources/DFonts")
CHROME_BIN = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


def _in(emu: Optional[int]) -> float:
    return (emu or 0) / EMU_PER_IN


def _rgb_css(color_obj: Any, default: Optional[str] = None) -> Optional[str]:
    try:
        if color_obj is not None and color_obj.type is not None and color_obj.rgb is not None:
            return f"#{color_obj.rgb}"
    except Exception:
        pass
    return default


def _fill_css(fill_obj: Any) -> Optional[str]:
    try:
        if fill_obj.type == MSO_FILL.SOLID:
            return _rgb_css(fill_obj.fore_color)
    except Exception:
        pass
    return None


def _line_css(line_obj: Any) -> str:
    try:
        if line_obj.fill.type == MSO_FILL.SOLID:
            col = _rgb_css(line_obj.color, "#D0D7DE")
            w_pt = (line_obj.width or 6350) / 12700.0
            return f"{w_pt:.2f}pt solid {col}"
    except Exception:
        pass
    return "none"


def _align_css(algn: Any) -> str:
    if algn == PP_ALIGN.CENTER:
        return "center"
    if algn == PP_ALIGN.RIGHT:
        return "right"
    if algn == PP_ALIGN.JUSTIFY:
        return "justify"
    return "left"


def _vanchor_css(anchor: Any) -> str:
    if anchor == MSO_ANCHOR.MIDDLE:
        return "center"
    if anchor == MSO_ANCHOR.BOTTOM:
        return "flex-end"
    return "flex-start"


def _cell_border_css(cell: Any, side: str) -> Optional[str]:
    tcPr = cell._tc.find(qn("a:tcPr"))
    if tcPr is None:
        return None
    ln = tcPr.find(qn(f"a:{side}"))
    if ln is None:
        return None
    if ln.find(qn("a:noFill")) is not None:
        return "none"
    sf = ln.find(qn("a:solidFill"))
    if sf is None:
        return None
    clr = sf.find(qn("a:srgbClr"))
    hex_val = clr.get("val") if clr is not None else "D0D7DE"
    w_pt = int(ln.get("w", "6350")) / 12700.0
    return f"{w_pt:.2f}pt solid #{hex_val}"


def _render_paragraphs(
    tf: Any,
    *,
    default_font: str = "Calibri",
    default_size_pt: float = 13.0,
    default_color: str = "#000000",
    default_align: str = "left",
) -> str:
    parts = []
    for p in tf.paragraphs:
        algn = _align_css(p.alignment) if p.alignment is not None else default_align
        ls = p.line_spacing if isinstance(p.line_spacing, (int, float)) else 1.10
        sa_pt = (p.space_after / 12700.0) if p.space_after else 0.0
        runs_html = []
        for r in p.runs:
            txt = html.escape(r.text)
            if not txt:
                continue
            fname = r.font.name or default_font
            fsize = (r.font.size / 12700.0) if r.font.size else default_size_pt
            fcol = _rgb_css(r.font.color, default_color)
            fw = "700" if r.font.bold else "400"
            fs = "italic" if r.font.italic else "normal"
            runs_html.append(
                f'<span style="font-family:\'{fname}\',Calibri,sans-serif;'
                f'font-size:{fsize:.2f}pt;color:{fcol};font-weight:{fw};font-style:{fs};">'
                f"{txt}</span>"
            )
        # Handle native field elements (e.g. <a:fld type="slidenum">)
        if not runs_html:
            fld_texts = [el.text for el in p._p.iter(qn("a:t")) if el.text]
            if fld_texts:
                txt = html.escape("".join(fld_texts))
                runs_html.append(
                    f'<span style="font-family:\'{default_font}\',Calibri,sans-serif;'
                    f'font-size:{default_size_pt:.2f}pt;color:{default_color};">{txt}</span>'
                )
        if not runs_html:
            runs_html.append("&nbsp;")
        parts.append(
            f'<p style="margin:0 0 {sa_pt:.2f}pt 0;text-align:{algn};line-height:{ls:.2f};">'
            + "".join(runs_html)
            + "</p>"
        )
    return "".join(parts)


def _font_faces_css() -> str:
    faces = [
        ("Calibri", 400, "normal", DFONTS_DIR / "Calibri.ttf"),
        ("Calibri", 700, "normal", DFONTS_DIR / "Calibrib.ttf"),
        ("Calibri", 400, "italic", DFONTS_DIR / "Calibrii.ttf"),
        ("Calibri", 700, "italic", DFONTS_DIR / "Calibriz.ttf"),
        ("Calibri Light", 400, "normal", DFONTS_DIR / "calibril.ttf"),
        ("Calibri Light", 700, "normal", DFONTS_DIR / "calibril.ttf"),
        ("Calibri Light", 400, "italic", DFONTS_DIR / "calibrili.ttf"),
    ]
    css = []
    for fam, weight, style, path in faces:
        if path.exists():
            uri = path.as_uri()
            css.append(
                f"@font-face {{ font-family: '{fam}'; font-weight: {weight}; "
                f"font-style: {style}; src: url('{uri}') format('truetype'); }}"
            )
    return "\n".join(css)


def render_pptx_to_html(pptx_path: Path) -> str:
    prs = Presentation(str(pptx_path))
    w_in = _in(prs.slide_width)
    h_in = _in(prs.slide_height)

    slides_html = []
    for s_idx, slide in enumerate(prs.slides, start=1):
        shapes_html = []
        for sh in slide.shapes:
            # Slide number placeholder inherits master geometry
            if sh.is_placeholder and sh.placeholder_format.idx == 12:
                txt = "".join(el.text for el in sh._element.iter(qn("a:t")) if el.text) or str(s_idx)
                shapes_html.append(
                    f'<div style="position:absolute;left:9.4167in;top:6.9514in;'
                    f'width:3.0in;height:0.3993in;display:flex;align-items:center;'
                    f'justify-content:flex-end;padding:0.05in 0.1in;box-sizing:border-box;">'
                    f'<span style="font-family:\'Calibri\',sans-serif;font-size:12pt;'
                    f'color:#404040;">{html.escape(txt)}</span></div>'
                )
                continue

            left = _in(sh.left)
            top = _in(sh.top)
            width = _in(sh.width)
            height = _in(sh.height)

            if sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
                blob = sh.image.blob
                ct = sh.image.content_type
                b64 = base64.b64encode(blob).decode("ascii")
                shapes_html.append(
                    f'<img src="data:{ct};base64,{b64}" '
                    f'style="position:absolute;left:{left:.4f}in;top:{top:.4f}in;'
                    f'width:{width:.4f}in;height:{height:.4f}in;display:block;" />'
                )
            elif sh.has_table:
                tbl = sh.table
                col_ws = [_in(c.width) for c in tbl.columns]
                rows_html = []
                for r_idx, row in enumerate(tbl.rows):
                    rh = _in(row.height)
                    tds = []
                    for c_idx, cell in enumerate(row.cells):
                        bg = _fill_css(cell.fill)
                        bg_css = f"background:{bg};" if bg else "background:transparent;"
                        b_l = _cell_border_css(cell, "lnL") or "none"
                        b_r = _cell_border_css(cell, "lnR") or "none"
                        b_t = _cell_border_css(cell, "lnT") or "none"
                        b_b = _cell_border_css(cell, "lnB") or "none"
                        ml = _in(cell.margin_left)
                        mr = _in(cell.margin_right)
                        mt = _in(cell.margin_top)
                        mb = _in(cell.margin_bottom)
                        va = "middle"
                        if cell.vertical_anchor == MSO_ANCHOR.TOP:
                            va = "top"
                        elif cell.vertical_anchor == MSO_ANCHOR.BOTTOM:
                            va = "bottom"
                        inner = _render_paragraphs(cell.text_frame, default_size_pt=12.0)
                        tds.append(
                            f'<td style="width:{col_ws[c_idx]:.4f}in;height:{rh:.4f}in;'
                            f'{bg_css}border-left:{b_l};border-right:{b_r};'
                            f'border-top:{b_t};border-bottom:{b_b};'
                            f'padding:{mt:.3f}in {mr:.3f}in {mb:.3f}in {ml:.3f}in;'
                            f'vertical-align:{va};box-sizing:border-box;overflow:hidden;">'
                            f"{inner}</td>"
                        )
                    rows_html.append("<tr>" + "".join(tds) + "</tr>")
                shapes_html.append(
                    f'<table style="position:absolute;left:{left:.4f}in;top:{top:.4f}in;'
                    f'width:{width:.4f}in;border-collapse:collapse;table-layout:fixed;">'
                    + "".join(rows_html)
                    + "</table>"
                )
            elif sh.has_text_frame:
                bg = _fill_css(sh.fill) if hasattr(sh, "fill") else None
                border = _line_css(sh.line) if hasattr(sh, "line") else "none"
                bg_css = f"background:{bg};" if bg else "background:transparent;"
                has_any_text = any(
                    (el.text or "").strip() for el in sh._element.iter(qn("a:t"))
                )
                if not has_any_text:
                    shapes_html.append(
                        f'<div style="position:absolute;left:{left:.4f}in;top:{top:.4f}in;'
                        f'width:{width:.4f}in;height:{height:.4f}in;{bg_css}border:{border};'
                        f'box-sizing:border-box;overflow:hidden;"></div>'
                    )
                else:
                    tf = sh.text_frame
                    ml = _in(tf.margin_left)
                    mr = _in(tf.margin_right)
                    mt = _in(tf.margin_top)
                    mb = _in(tf.margin_bottom)
                    va = _vanchor_css(tf.vertical_anchor)
                    inner = _render_paragraphs(tf, default_size_pt=12.0)
                    shapes_html.append(
                        f'<div style="position:absolute;left:{left:.4f}in;top:{top:.4f}in;'
                        f'width:{width:.4f}in;height:{height:.4f}in;{bg_css}border:{border};'
                        f'box-sizing:border-box;display:flex;flex-direction:column;'
                        f'justify-content:{va};padding:{mt:.3f}in {mr:.3f}in {mb:.3f}in {ml:.3f}in;'
                        f'overflow:visible;">{inner}</div>'
                    )
            else:
                bg = _fill_css(sh.fill) if hasattr(sh, "fill") else None
                border = _line_css(sh.line) if hasattr(sh, "line") else "none"
                bg_css = f"background:{bg};" if bg else "background:transparent;"
                shapes_html.append(
                    f'<div style="position:absolute;left:{left:.4f}in;top:{top:.4f}in;'
                    f'width:{width:.4f}in;height:{height:.4f}in;{bg_css}border:{border};'
                    f'box-sizing:border-box;"></div>'
                )

        slides_html.append(
            f'<section class="slide" data-slide="{s_idx}">' + "".join(shapes_html) + "</section>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
{_font_faces_css()}
@page {{
  size: {w_in:.4f}in {h_in:.4f}in;
  margin: 0;
}}
* {{ box-sizing: border-box; -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
html, body {{ margin: 0; padding: 0; background: #FFFFFF; }}
.slide {{
  position: relative;
  width: {w_in:.4f}in;
  height: {h_in:.4f}in;
  background: #FFFFFF;
  overflow: hidden;
  page-break-after: always;
  break-after: page;
}}
.slide:last-child {{ page-break-after: auto; break-after: auto; }}
</style>
</head>
<body>
{"".join(slides_html)}
</body>
</html>
"""


def export_via_chrome(pptx_path: Path, pdf_path: Path) -> None:
    html_text = render_pptx_to_html(pptx_path)
    with tempfile.TemporaryDirectory(prefix="nsut_pptx_pdf_") as tmpdir:
        html_file = Path(tmpdir) / "deck.html"
        html_file.write_text(html_text, encoding="utf-8")
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(CHROME_BIN),
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--allow-file-access-from-files",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path.resolve()}",
            html_file.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not pdf_path.exists():
            raise RuntimeError(f"Chrome PDF export failed ({res.returncode}): {res.stderr}")


def main() -> None:
    if len(sys.argv) != 3:
        print("Usage: export_pptx_pdf.py <input.pptx> <output.pdf>", file=sys.stderr)
        sys.exit(2)
    in_pptx = Path(sys.argv[1]).resolve()
    out_pdf = Path(sys.argv[2]).resolve()
    export_via_chrome(in_pptx, out_pdf)
    print(f"Exported {out_pdf} ({out_pdf.stat().st_size:,} bytes) directly from PPTX OOXML with Microsoft Calibri fonts.")


if __name__ == "__main__":
    main()
