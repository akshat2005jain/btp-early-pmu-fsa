# Building & Editing the BTP Complete Learning Guide

This directory contains the self-contained, zero-prerequisites **Beginner-to-Advanced Project Learning Guide** for the `pmu_fsa` benchmark (`docs/learning_guide/`). It lives intentionally outside `src/pmu_fsa/provenance.py:RESULT_SOURCE_GLOBS`, so editing or rebuilding this textbook never alters `source_tree_sha256` or invalidates any of the 314 automated tests.

---

## Directory Contents

| File / Folder | Purpose |
|---|---|
| `BTP_Complete_Learning_Guide.md` | **Canonical editable Markdown source** (Front Matter + 9 Chapters + 4 Appendices) |
| `BTP_Complete_Learning_Guide.pdf` | **Compiled A4 print textbook PDF** rendered strictly offline via headless Chrome + vendored MathJax SVG |
| `build_learning_guide.py` | Master build script supporting full live rebuild (`default`), `--md-only`, and `--pdf-only` |
| `data_loader.py` | Live repository data extractor (`summary.json`, `manifest.json`, `results/tables/*.csv`, `references_verified.json`, live scenario trace from `features.csv` + `models/*.joblib`, `git ls-files`, and live Python `ast` API catalog) |
| `generate_diagrams.py` & `diagrams/*.svg` | Five custom vector SVG teaching diagrams populated live with verified repo metrics |
| `chapters/*.py` | Modular chapter builders (`front_matter.py`, `ch01_story.py`–`ch09_roadmap_exercises.py`, `appendices.py`) |
| `textbook.css` | Publication-grade A4 print CSS (`@page` running headers/footers, `@bottom-center` page numbers, callout cards, clean table pagination, MathJax SVG sizing) |
| `coverage_checklist.md` | Verification & pedagogical coverage checklist anchored to commit `91f097c` |
| `README_BUILD.md` | This build & maintenance guide |

---

## Rebuilding the Learning Guide (100% Offline)

All commands assume you are at the repository root with `.venv` active (or invoked explicitly via `.venv/bin/python3`). No internet access is required: `build_learning_guide.py` enforces `--proxy-server=http://127.0.0.1:9` and loads `../vendor/marked.min.js` and `../vendor/tex-svg.js` locally.

### 1. Full Rebuild From Live Repository State (SVGs + Markdown + PDF)

Pulls every metric, traced scenario calculation, tracked file, AST API entry, and bibliography item live from the repository, overwrites `BTP_Complete_Learning_Guide.md`, and exports `BTP_Complete_Learning_Guide.pdf`:

```bash
PYTHONPATH=src .venv/bin/python3 docs/learning_guide/build_learning_guide.py
```

### 2. Regenerate Diagrams & Editable Markdown Only

```bash
PYTHONPATH=src .venv/bin/python3 docs/learning_guide/build_learning_guide.py --md-only
```

### 3. Edit Markdown Manually & Re-Export PDF Without Overwriting Prose

If you edit `docs/learning_guide/BTP_Complete_Learning_Guide.md` directly and want to rebuild the PDF from your edited Markdown:

```bash
PYTHONPATH=src .venv/bin/python3 docs/learning_guide/build_learning_guide.py --pdf-only
```

If Chrome/Chromium is installed in a non-standard location, pass `CHROME_BIN=/path/to/chrome`:

```bash
CHROME_BIN="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
  PYTHONPATH=src .venv/bin/python3 docs/learning_guide/build_learning_guide.py --pdf-only
```

---

## Verification After Rebuilding

Confirm repository provenance and SSOT invariants remain 100% green:

```bash
PYTHONPATH=src .venv/bin/python3 scripts/render_docs.py --check
PYTHONPATH=src .venv/bin/python3 -m pytest tests/test_provenance.py tests/test_doc_consistency.py -q
```
