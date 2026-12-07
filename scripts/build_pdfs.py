"""Build the three committed PDFs from their rendered sources with headless Chrome/Chromium.

    PYTHONPATH=src python scripts/build_pdfs.py            # all three
    PYTHONPATH=src python scripts/build_pdfs.py --only paper

Sources (all rendered from docs/templates + results/summary.json by scripts/render_docs.py):
  docs/IEEE_BTP_Research_Paper.md   -> docs/IEEE_BTP_Research_Paper.pdf
  docs/BTP_Final_Presentation.html  -> docs/BTP_Final_Presentation.pdf
  scripts/generate_project_guide.py -> BTP_Complete_Project_Guide.pdf

The paper is converted in the browser with marked.js and MathJax, vendored in docs/vendor/ (see
docs/vendor/README.md), so no network access is needed. Set CHROME_BIN to choose a browser; otherwise common install locations and the Playwright
browser cache are searched.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def find_chrome() -> str:
    env = os.environ.get("CHROME_BIN")
    if env and Path(env).exists():
        return env
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome", "msedge"):
        found = shutil.which(name)
        if found:
            candidates.append(found)
    pw_roots = [
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "ms-playwright"),
        os.path.expanduser("~/.cache/ms-playwright"),
        os.path.expanduser("~/Library/Caches/ms-playwright"),
    ]
    for root in pw_roots:
        for pat in ("chromium-*/chrome-win*/chrome.exe", "chromium-*/chrome-linux*/chrome",
                    "chromium-*/chrome-mac*/Chromium.app/Contents/MacOS/Chromium"):
            candidates.extend(sorted(glob.glob(os.path.join(root, pat)), reverse=True))
    for c in candidates:
        if c and Path(c).exists():
            return c
    raise SystemExit("No Chrome/Chromium found. Set CHROME_BIN to a Chromium-based browser executable.")


def print_to_pdf(chrome: str, html_path: Path, pdf_path: Path, budget_ms: int = 30000) -> None:
    with tempfile.TemporaryDirectory() as profile:
        cmd = [
            chrome, "--headless", "--disable-gpu", "--no-sandbox",
            f"--user-data-dir={profile}", "--no-pdf-header-footer",
            "--proxy-server=http://127.0.0.1:9",  # no network: every resource must be local
            "--run-all-compositor-stages-before-draw", f"--virtual-time-budget={budget_ms}",
            f"--print-to-pdf={pdf_path}", html_path.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 or not pdf_path.exists():
        sys.stderr.write(res.stderr + "\n")
        raise SystemExit(f"PDF export failed for {html_path}")
    print(f"Exported {pdf_path.relative_to(PROJECT_ROOT)} ({pdf_path.stat().st_size:,} bytes)")


PAPER_HTML = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>IEEE BTP Research Paper</title>
<style>
@page { size: A4; margin: 15mm 13mm 15mm 13mm; }
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; width: 100%; overflow-x: hidden; }
body { font-family: "Times New Roman", Times, serif; font-size: 9.4pt; line-height: 1.30; color: #000; }
#doc { column-count: 2; column-gap: 6.5mm; text-align: justify; hyphens: auto; overflow-wrap: break-word; }
#doc > h1:first-child { column-span: all; text-align: center; font-size: 18pt; line-height: 1.18; margin: 0 0 2.5mm; }
#doc > p:nth-of-type(1) { column-span: all; text-align: center; margin: 0 0 2.5mm; }
#doc > hr:first-of-type { column-span: all; border: 0; border-top: 0.6pt solid #444; margin: 1.5mm 0 3mm; }
h1 { font-size: 12.5pt; }
h2 { font-size: 10.2pt; text-transform: uppercase; text-align: center; margin: 3.5mm 0 1.8mm; break-after: avoid; }
h3 { font-size: 9.6pt; font-style: italic; margin: 2.5mm 0 1mm; break-after: avoid; }
p { margin: 0 0 1.5mm; overflow-wrap: break-word; }
ul, ol { margin: 0 0 1.5mm; padding-left: 4.5mm; }
li { margin-bottom: 0.8mm; overflow-wrap: break-word; }
img { max-width: 100%; height: auto; display: block; margin: 1.8mm auto; break-inside: avoid; }
p.table-caption { column-span: all; text-align: center; margin: 2.8mm 0 1mm; font-size: 8.4pt; break-after: avoid; }
table { column-span: all; width: 100%; max-width: 100%; table-layout: fixed; border-collapse: collapse; font-size: 7.0pt; line-height: 1.2; margin: 0 0 2.8mm; break-inside: avoid; }
table.wide-table { font-size: 6.2pt; }
th, td { border-top: 0.4pt solid #000; border-bottom: 0.4pt solid #000; padding: 0.55mm 0.55mm; text-align: center; overflow-wrap: anywhere; word-break: break-word; }
th:first-child, td:first-child { text-align: left; }
code { font-family: Consolas, "Courier New", monospace; font-size: 7.8pt; overflow-wrap: anywhere; word-break: break-word; }
pre { white-space: pre-wrap; font-size: 7.4pt; overflow-wrap: anywhere; }
mjx-container { max-width: 100%; }
mjx-container[display="true"] { display: block; max-width: 100%; overflow: hidden; text-align: center; margin: 1.5mm 0; }
mjx-container svg { max-width: 100%; height: auto; }
</style>
<script>window.MathJax = { tex: { inlineMath: [["$", "$"]], displayMath: [["$$", "$$"]] },
  svg: { fontCache: "global" }, startup: { typeset: false } };</script>
<script src="vendor/marked.min.js"></script>
<script src="vendor/tex-svg.js"></script>
</head><body><div id="doc"></div>
<script>
const SRC = __SRC__;
// Protect TeX from the markdown parser, render markdown, then restore TeX for MathJax.
const math = [];
let txt = SRC.replace(/\$\$[\s\S]+?\$\$|\$[^\$\n]+?\$/g, m => { math.push(m); return "@@MATH" + (math.length - 1) + "@@"; });
let html = marked.parse(txt);
html = html.replace(/@@MATH(\d+)@@/g, (_, i) => math[+i].replace(/&/g, "&amp;").replace(/</g, "&lt;"));
const doc = document.getElementById("doc");
doc.innerHTML = html;
// Span table captions with their full-width tables and compact tables with >= 9 columns.
for (const tbl of doc.querySelectorAll("table")) {
  const ncols = tbl.querySelectorAll("thead th").length;
  if (ncols >= 9) tbl.classList.add("wide-table");
  const prev = tbl.previousElementSibling;
  if (prev && prev.tagName === "P" && /^\s*Table\s+[IVX0-9]+/i.test(prev.textContent || "")) {
    prev.classList.add("table-caption");
  }
}
MathJax.startup.promise.then(() => MathJax.typesetPromise());
</script></body></html>
"""


def build_paper(chrome: str) -> None:
    src = (PROJECT_ROOT / "docs" / "IEEE_BTP_Research_Paper.md").read_text(encoding="utf-8")
    html = PAPER_HTML.replace("__SRC__", json.dumps(src))
    # Written next to the markdown so relative figure paths (../results/figures/...) resolve.
    tmp_html = PROJECT_ROOT / "docs" / "_paper_print.html"
    tmp_html.write_text(html, encoding="utf-8")
    try:
        print_to_pdf(chrome, tmp_html, PROJECT_ROOT / "docs" / "IEEE_BTP_Research_Paper.pdf", budget_ms=60000)
    finally:
        tmp_html.unlink(missing_ok=True)


def build_presentation(chrome: str) -> None:
    print_to_pdf(chrome, PROJECT_ROOT / "docs" / "BTP_Final_Presentation.html",
                 PROJECT_ROOT / "docs" / "BTP_Final_Presentation.pdf")


def build_guide(chrome: str) -> None:
    env = dict(os.environ, CHROME_BIN=chrome)
    res = subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "generate_project_guide.py")], env=env)
    if res.returncode != 0:
        raise SystemExit("generate_project_guide.py failed")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["paper", "presentation", "guide"], default=None)
    args = ap.parse_args(argv)
    chrome = find_chrome()
    print(f"Using browser: {chrome}")
    steps = {"paper": build_paper, "presentation": build_presentation, "guide": build_guide}
    for name, fn in steps.items():
        if args.only in (None, name):
            fn(chrome)
    return 0


if __name__ == "__main__":
    sys.exit(main())
