"""Build the BTP Complete Learning Guide (editable Markdown + offline Chrome PDF).

Usage:
    PYTHONPATH=src .venv/bin/python3 docs/learning_guide/build_learning_guide.py            # full build (SVGs + MD + PDF)
    PYTHONPATH=src .venv/bin/python3 docs/learning_guide/build_learning_guide.py --md-only  # SVGs + Markdown only
    PYTHONPATH=src .venv/bin/python3 docs/learning_guide/build_learning_guide.py --pdf-only # PDF directly from existing MD

Architecture:
- Pulls 100% of empirical metrics, scenario trace, tracked files, AST API catalog,
  and verified bibliography live from the repository (zero hand-typed results).
- Renders PDF strictly offline via headless Chrome/Chromium using vendored
  `docs/vendor/marked.min.js` and `docs/vendor/tex-svg.js` (MathJax SVG).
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

GUIDE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = GUIDE_DIR.parents[1]
MD_PATH = GUIDE_DIR / "BTP_Complete_Learning_Guide.md"
PDF_PATH = GUIDE_DIR / "BTP_Complete_Learning_Guide.pdf"
CSS_PATH = GUIDE_DIR / "textbook.css"

if str(GUIDE_DIR) not in sys.path:
    sys.path.insert(0, str(GUIDE_DIR))
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from chapters.appendices import render_all_appendices
from chapters.ch01_story import render_ch01
from chapters.ch02_foundations import render_ch02
from chapters.ch03_methodology import render_ch03
from chapters.ch04_code_walkthrough import render_ch04
from chapters.ch05_operations import render_ch05
from chapters.ch06_results import render_ch06
from chapters.ch07_literature import render_ch07
from chapters.ch08_applications import render_ch08
from chapters.ch09_roadmap_exercises import render_ch09
from chapters.front_matter import render_front_matter
from data_loader import load_all_context
from generate_diagrams import generate_all_diagrams


def find_chrome() -> str:
    env = os.environ.get("CHROME_BIN")
    if env and Path(env).exists():
        return env
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ]
    for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "chrome", "msedge"):
        found = shutil.which(name)
        if found:
            candidates.append(found)
    for root in (
        os.path.expanduser("~/.cache/ms-playwright"),
        os.path.expanduser("~/Library/Caches/ms-playwright"),
    ):
        for pat in (
            "chromium-*/chrome-linux*/chrome",
            "chromium-*/chrome-mac*/Chromium.app/Contents/MacOS/Chromium",
        ):
            candidates.extend(sorted(glob.glob(os.path.join(root, pat)), reverse=True))
    for c in candidates:
        if c and Path(c).exists():
            return c
    raise SystemExit("No Chrome/Chromium found. Set CHROME_BIN to a Chromium executable.")


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>BTP Complete Learning Guide — Early PMU Frequency-Security Assessment</title>
<link rel="stylesheet" href="textbook.css">
<script>
window.MathJax = {
  tex: {
    inlineMath: [["$", "$"]],
    displayMath: [["$$", "$$"]],
    processEscapes: true,
    packages: { "[-]": ["autoload"] },
    macros: { boldsymbol: ["\\mathbf{#1}", 1] }
  },
  svg: { fontCache: "none" },
  startup: { typeset: false }
};
</script>
<script src="../vendor/marked.min.js"></script>
<script src="../vendor/tex-svg.js"></script>
</head>
<body>
<div id="doc"></div>
<script>
const SRC = __SRC__;

// 1. Protect fenced code blocks and inline code spans BEFORE extracting TeX math,
//    so bash/Python `$` tokens never accidentally trigger MathJax!
const codeTokens = [];
let txt = SRC.replace(/```[\s\S]*?```|`[^`\n]+`/g, m => {
  codeTokens.push(m);
  return "@@CODE" + (codeTokens.length - 1) + "@@";
});

// 2. Protect display ($$...$$) and inline ($...$) TeX from marked.js
const mathTokens = [];
txt = txt.replace(/\$\$[\s\S]+?\$\$|\$(?!\s)([^\$\n]+?)(?<!\s)\$/g, m => {
  mathTokens.push(m);
  return "@@MATH" + (mathTokens.length - 1) + "@@";
});

// 3. Restore code tokens so marked renders syntax blocks cleanly
txt = txt.replace(/@@CODE(\d+)@@/g, (_, i) => codeTokens[+i]);

// 4. Parse Markdown to HTML
let html = marked.parse(txt);

// 5. Restore TeX math tokens cleanly (escaping < and & for HTML parser)
html = html.replace(/@@MATH(\d+)@@/g, (_, i) =>
  mathTokens[+i].replace(/&/g, "&amp;").replace(/</g, "&lt;")
);

const doc = document.getElementById("doc");
doc.innerHTML = html;

// 6. Upgrade semantic blockquotes into color-coded textbook callouts
for (const bq of doc.querySelectorAll("blockquote")) {
  const firstText = (bq.textContent || "").trim();
  if (firstText.startsWith("[Illustrative Worked Example]")) bq.classList.add("box-example");
  else if (firstText.startsWith("[Verified Project Result]")) bq.classList.add("box-verified");
  else if (firstText.startsWith("[Assumptions & Where the Analogy Stops]")) bq.classList.add("box-limits");
  else if (firstText.startsWith("[Code Anchor]")) bq.classList.add("box-code");
  else if (firstText.startsWith("[Quick Self-Check]")) bq.classList.add("box-check");
  if (firstText.length < 750) bq.classList.add("box-short");
}

// 7. Wrap standalone images + captions into clean <figure> blocks without ever losing caption text
const imgs = Array.from(doc.querySelectorAll("p > img"));
for (const img of imgs) {
  const p = img.parentElement;
  if (!p || p.tagName !== "P") continue;
  const fig = document.createElement("figure");
  fig.className = "guide-fig";
  p.parentNode.insertBefore(fig, p);
  fig.appendChild(img);
  // Preserve ALL remaining content inside `p` (whether wrapped in <em> or mixed inline HTML)
  let remHtml = p.innerHTML.replace(/^(\s|<br\s*\/?>)+/i, "").trim();
  if (remHtml.startsWith("<em>") && remHtml.endsWith("</em>")) {
    remHtml = remHtml.slice(4, -5).trim();
  }
  if (remHtml.startsWith("*") && remHtml.endsWith("*")) {
    remHtml = remHtml.slice(1, -1).trim();
  }
  if (remHtml) {
    const cap = document.createElement("figcaption");
    cap.innerHTML = remHtml;
    fig.appendChild(cap);
    p.remove();
  } else {
    const next = p.nextElementSibling;
    p.remove();
    if (next && next.tagName === "P" && next.children.length === 1 && next.firstElementChild.tagName === "EM") {
      const cap = document.createElement("figcaption");
      cap.innerHTML = next.firstElementChild.innerHTML;
      fig.appendChild(cap);
      next.remove();
    }
  }
}

// 8. Style wide and API tables cleanly to prevent overflow or Chrome shrink-to-fit
for (const tbl of doc.querySelectorAll("table")) {
  const ths = Array.from(tbl.querySelectorAll("thead th"));
  const hdr = ths.map(t => (t.textContent || "").trim()).join("|");
  if (hdr.includes("Symbol & Line")) {
    tbl.classList.add("api-table");
    const widths = ["24%", "28%", "34%", "14%"];
    ths.forEach((th, idx) => { if (widths[idx]) th.style.width = widths[idx]; });
  } else if (hdr.includes("Complete IEEE Citation")) {
    tbl.classList.add("api-table");
    tbl.classList.add("bib-table");
    const widths = ["5%", "55%", "21%", "19%"];
    ths.forEach((th, idx) => { if (widths[idx]) th.style.width = widths[idx]; });
  } else if (hdr.includes("Tracked File Path")) {
    tbl.classList.add("api-table");
    const widths = ["44%", "14%", "42%"];
    ths.forEach((th, idx) => { if (widths[idx]) th.style.width = widths[idx]; });
  } else if (ths.length >= 8) {
    tbl.classList.add("compact-table");
  }
}

// 9. Typeset all MathJax SVGs cleanly before Chrome prints PDF
MathJax.startup.promise.then(() => MathJax.typesetPromise()).then(() => {
  document.documentElement.setAttribute("data-mathjax-done", "true");
});
</script>
</body>
</html>
"""


def build_markdown() -> str:
    ctx = load_all_context()
    generate_all_diagrams(ctx)
    parts = [
        render_front_matter(ctx),
        render_ch01(ctx),
        render_ch02(ctx),
        render_ch03(ctx),
        render_ch04(ctx),
        render_ch05(ctx),
        render_ch06(ctx),
        render_ch07(ctx),
        render_ch08(ctx),
        render_ch09(ctx),
        render_all_appendices(ctx),
    ]
    md = "\n\n".join(p.strip() for p in parts) + "\n"
    MD_PATH.write_text(md, encoding="utf-8")
    print(f"Wrote {MD_PATH.relative_to(PROJECT_ROOT)} ({len(md):,} chars, {len(md.splitlines()):,} lines)")
    return md


def build_pdf(md_text: str, budget_ms: int = 120000) -> None:
    chrome = find_chrome()
    print(f"Using headless browser: {chrome}")
    html = HTML_TEMPLATE.replace("__SRC__", json.dumps(md_text).replace("</", "<\\/"))
    tmp_html = GUIDE_DIR / "_learning_guide_print.html"
    tmp_html.write_text(html, encoding="utf-8")
    try:
        with tempfile.TemporaryDirectory() as profile:
            cmd = [
                chrome,
                "--headless",
                "--disable-gpu",
                "--no-sandbox",
                f"--user-data-dir={profile}",
                "--no-pdf-header-footer",
                "--proxy-server=http://127.0.0.1:9",
                "--run-all-compositor-stages-before-draw",
                f"--virtual-time-budget={budget_ms}",
                f"--print-to-pdf={PDF_PATH}",
                tmp_html.resolve().as_uri(),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not PDF_PATH.exists():
            sys.stderr.write(res.stderr + "\n")
            raise SystemExit("Headless Chrome PDF export failed.")
        print(f"Exported {PDF_PATH.relative_to(PROJECT_ROOT)} ({PDF_PATH.stat().st_size:,} bytes)")
    finally:
        tmp_html.unlink(missing_ok=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--md-only", action="store_true", help="Generate SVGs and Markdown only.")
    mode.add_argument("--pdf-only", action="store_true", help="Build PDF directly from existing Markdown.")
    ap.add_argument("--budget-ms", type=int, default=120000, help="Chrome virtual time budget in ms.")
    args = ap.parse_args(argv)

    if args.pdf_only:
        if not MD_PATH.exists():
            raise SystemExit(f"Missing {MD_PATH}; run without --pdf-only first.")
        md_text = MD_PATH.read_text(encoding="utf-8")
        build_pdf(md_text, budget_ms=args.budget_ms)
    elif args.md_only:
        build_markdown()
    else:
        md_text = build_markdown()
        build_pdf(md_text, budget_ms=args.budget_ms)
    return 0


if __name__ == "__main__":
    sys.exit(main())
