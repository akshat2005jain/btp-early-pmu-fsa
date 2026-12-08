"""Build the committed project guide PDF from its rendered source with headless Chrome/Chromium.

    PYTHONPATH=src python scripts/build_pdfs.py
    PYTHONPATH=src python scripts/build_pdfs.py --only guide

Source (rendered from docs/templates + results/summary.json by scripts/render_docs.py):
  scripts/generate_project_guide.py -> BTP_Complete_Project_Guide.pdf

Set CHROME_BIN to choose a browser; otherwise common install locations and the Playwright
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


def build_guide(chrome: str) -> None:
    env = dict(os.environ, CHROME_BIN=chrome)
    res = subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts" / "generate_project_guide.py")], env=env)
    if res.returncode != 0:
        raise SystemExit("generate_project_guide.py failed")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=["guide"], default=None)
    args = ap.parse_args(argv)
    chrome = find_chrome()
    print(f"Using browser: {chrome}")
    steps = {"guide": build_guide}
    for name, fn in steps.items():
        if args.only in (None, name):
            fn(chrome)
    return 0


if __name__ == "__main__":
    sys.exit(main())
