"""Chapter 5 — Practical Operation, Testing, Debugging & Making Your First Contribution."""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Dict, List


def render_ch05(ctx: Dict[str, Any]) -> str:
    env = ctx["summary"]["environment"]
    art = ctx["summary"]["artifacts"]
    root = ctx["project_root"]

    # Dynamically inventory all test files live from tests/
    unit_rows: List[str] = []
    e2e_rows: List[str] = []
    for fp in sorted((root / "tests").rglob("test_*.py")):
        rel = fp.relative_to(root).as_posix()
        tree = ast.parse(fp.read_text(encoding="utf-8"))
        doc = (ast.get_docstring(tree) or "").splitlines()[0] if ast.get_docstring(tree) else "Test module"
        if len(doc) > 95:
            doc = doc[:92].rstrip(" ,;:") + "..."
        n_def = sum(1 for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name.startswith("test_"))
        line = f"| `{rel}` | {n_def} | {doc} |"
        if "/e2e/" in rel:
            e2e_rows.append(line)
        else:
            unit_rows.append(line)

    unit_table = "\n".join(unit_rows)
    e2e_table = "\n".join(e2e_rows)

    return f"""# Chapter 5 — Practical Operation, Testing, Debugging & Making Your First Contribution

Reading theory is only half the journey; true engineering mastery happens when you run the code yourself, inspect live binary artifacts, interpret test failures, and make clean modifications without breaking scientific reproducibility.

---

## 5.1 Exact Environment Setup & Reproduction Commands

### Clean Virtual Environment Setup (`requirements.lock`)

The verified benchmark was produced on **Python `{env["python_version"]}`**, **NumPy `{env["numpy_version"]}`**, **SciPy `{env["scipy_version"]}`**, **scikit-learn `{env["sklearn_version"]}`**, **pandas `{env["pandas_version"]}`**, **Matplotlib `{env["matplotlib_version"]}`**, and **joblib `{env["joblib_version"]}`**. Always install from the pinned `requirements.lock` file inside an isolated virtual environment:

```bash
# 1. Clone and enter the repository
git clone https://github.com/btp-early-pmu-fsa/btp-early-pmu-fsa.git
cd btp-early-pmu-fsa

# 2. Create and activate an isolated virtual environment (macOS / Linux)
python3 -m venv .venv
source .venv/bin/activate
# (On Windows PowerShell use: .venv\\Scripts\\Activate.ps1)

# 3. Install exact locked dependency versions and editable package metadata
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.lock
python3 -m pip install -e . --no-deps
```

### One-Command Full Pipeline Reproduction

```bash
# Regenerates all 750 ODE simulations, 15 validation checks, 4 feature windows,
# 23 trained models, 4-margin reserve study, 55 CSV tables, 17 PNG/PDF figures,
# results/summary.json, and all 4 synchronized documents (~25-30 min on 6-core CPU)
PYTHONPATH=src .venv/bin/python3 scripts/run_all.py --config configs/default_50hz.yaml --with-figures
```

### Fast Per-Stage Reproduction Commands (When Iterating on One Subsystem)

You do *not* need to re-simulate all 750 contingencies every time you inspect or modify downstream ML, evaluation, figures, or documentation:

```bash
# Stage 1 only: Regenerate 750 raw/raw_sim waveforms + run all 15 validation checks
PYTHONPATH=src .venv/bin/python3 scripts/run_simulations.py --config configs/default_50hz.yaml --validate

# Stage 2 only: Re-extract strictly causal 14-feature tables across 0.5/1.0/1.5/2.0 s windows
PYTHONPATH=src .venv/bin/python3 scripts/extract_features.py --config configs/default_50hz.yaml

# Stage 3 only: Retrain all 10 regressors, 9 classifiers, Platt/PAVA calibrators & conformal models
PYTHONPATH=src .venv/bin/python3 scripts/train_models.py --config configs/default_50hz.yaml

# Stage 4 only: Re-run the 4-margin reserve-adequacy sweep (10%, 15%, 20%, Nameplate) + MVA vs capability
PYTHONPATH=src .venv/bin/python3 scripts/run_reserve_study.py --config configs/default_50hz.yaml

# Stage 5 only: Re-run all 12 evaluation benchmarks (Grouped CV, OOD, Noise, Delay, Latency, Stats...)
PYTHONPATH=src .venv/bin/python3 scripts/evaluate_all.py --config configs/default_50hz.yaml

# Stage 6 & 7: Rebuild summary.json, figures, synchronized docs, and offline PDFs
PYTHONPATH=src .venv/bin/python3 scripts/build_summary.py
PYTHONPATH=src .venv/bin/python3 scripts/generate_figures.py
PYTHONPATH=src .venv/bin/python3 scripts/render_docs.py
PYTHONPATH=src .venv/bin/python3 scripts/build_pdfs.py

# Fast skip-simulation pipeline refresh (reuses existing data/raw* and reserve study)
PYTHONPATH=src .venv/bin/python3 scripts/run_all.py --skip-simulation --skip-reserve-study --with-figures

# Makefile shortcuts
make summary      # build_summary.py
make docs         # build_summary.py + render_docs.py
make check-docs   # verify byte-for-byte SSOT sync across all 4 rendered docs
make test         # run all {art["test_count"]} pytest tests
make pdfs         # rebuild Paper, Presentation & Project Guide PDFs offline
```

---

## 5.2 Hands-On Recipes: Inspecting `.npz`, `.csv`, `.json`, and `.joblib` Files

Never treat repository data or saved models as black boxes! Run these short, read-only inspection recipes directly from your terminal:

### Recipe 1 — Inspecting Raw PMU vs. Internal Simulator `.npz` Waveforms

```python
import numpy as np

pmu = np.load("data/raw/scen_gen35_loss650_ren20_ld100_000.npz", allow_pickle=True)
sim = np.load("data/raw_sim/scen_gen35_loss650_ren20_ld100_000.npz", allow_pickle=True)

print("PMU-only keys:", list(pmu.keys()))     # Notice: ZERO generator rotor states!
print("Sim-truth keys:", list(sim.keys()))    # Contains generator_deltas, coi_frequency...
meta = pmu["metadata"].item()
print("True nadir (Hz):", meta["ground_truth_nadir"], "@ t =", meta["ground_truth_t_nadir"])
print("PMU freq shape:", pmu["bus_frequencies"].shape)  # (501 timestamps, 39 buses)
```

### Recipe 2 — Inspecting `data/processed/features.csv` and `results/summary.json`

```python
import json, pandas as pd

df = pd.read_csv("data/processed/features.csv")
print(df["partition"].value_counts())         # ood_test: 480, train: 148, val: 70, test: 52
print(df.loc[df["scenario_id"] == "scen_gen35_loss650_ren20_ld100_000"].T)

with open("results/summary.json") as f:
    summary = json.load(f)
print("Provenance SHA-256:", summary["environment"]["source_tree_sha256"])
print("Ridge LOGO MAE (mHz):", summary["grouped_cv"]["logo"]["regression"]["linear"]["pooled_mae_mhz"])
```

### Recipe 3 — Loading a Saved `.joblib` Model & Running a Live Prediction

```python
import joblib, pandas as pd
from pmu_fsa.features.extractor import CANONICAL_FEATURE_NAMES

df = pd.read_csv("data/processed/features.csv")
row = df[df["scenario_id"] == "scen_gen35_loss650_ren20_ld100_000"]
X = row[CANONICAL_FEATURE_NAMES]

cal_ridge = joblib.load("models/calibrated_ridge_platt.joblib")
nadir_hat = float(cal_ridge.predict_nadir(X)[0])
p_secure = float(cal_ridge.predict_proba(X)[0, 1])
_, lo, hi = cal_ridge.lw_conformal_.predict_interval(X)

print(f"Predicted nadir = {{nadir_hat:.4f}} Hz | 95% LW-PI = [{{lo[0]:.4f}}, {{hi[0]:.4f}}] Hz")
print(f"P(Secure) = {{p_secure:.3e}} | Decision (tau=0.66): {{'SECURE' if p_secure >= 0.66 else 'INSECURE ALARM'}}")
```

---

## 5.3 Running & Understanding All {art["test_count"]} Automated Tests

The test suite comprises **`{art["test_count"]}` `pytest` cases** (**`{art["unit_test_count"]}` unit/integration** across 12 files + **`{art["e2e_test_count"]}` five-tier E2E** across 9 files; some functions use `@pytest.mark.parametrize` to expand into multiple test cases):

```bash
# Run the complete verification suite (run solo/uncontended for crisp latency assertions)
PYTHONPATH=src .venv/bin/python3 -m pytest tests/ -q

# Fast targeted checks (< 5 seconds) after editing docs, configs, or provenance
PYTHONPATH=src .venv/bin/python3 -m pytest tests/test_provenance.py tests/test_doc_consistency.py tests/test_objective1_fixes.py -q
```

### Unit & Integration Test Files (`tests/test_*.py` — `{art["unit_test_count"]}` Collected Cases)

| Test File | `def test_*` | What It Guarantees |
|---|---:|---|
{unit_table}

### Five-Tier End-to-End Test Suite (`tests/e2e/` — `{art["e2e_test_count"]}` Collected Cases)

| E2E Test File | `def test_*` | Tier Scope & Coverage |
|---|---:|---|
{e2e_table}

---

## 5.4 Debugging 7 Common Pitfalls & Safely Modifying Code

Here are the 7 most common pitfalls beginners (and even experienced engineers!) encounter in this codebase—along with the exact root cause and fix:

| # | Symptom / Failure | Root Cause | Clean Fix |
|---:|---|---|---|
| **1** | `ModuleNotFoundError: No module named 'pmu_fsa'` | Running `python scripts/...` without `PYTHONPATH=src` or without editable install | Prefix commands with `PYTHONPATH=src` or run `pip install -e . --no-deps` |
| **2** | `test_provenance.py` fails after editing `src/` | `source_tree_sha256` changed because a result-source file was modified without refreshing `manifest.json` and `summary.json` | Re-run affected pipeline stages + `scripts/build_summary.py` (or `run_all.py`) |
| **3** | `make check-docs` fails with diff in `README.md` or Paper | Someone hand-edited a rendered document instead of its template in `docs/templates/*.tmpl` | Always edit `docs/templates/*.tmpl`, then run `scripts/render_docs.py`! |
| **4** | `MLPRegressor` blows up (`> 50 mHz` MAE) in a custom experiment | Fitting raw `MLPRegressor` directly on unscaled $y \\approx 49.5\\text{{ Hz}}$ instead of canonical `MLPNadirRegressor` (`TransformedTargetRegressor`) | Always instantiate via `get_nadir_regressor("mlp")` or wrap in `TransformedTargetRegressor(StandardScaler())` |
| **5** | Stale local `data/raw/` files poison re-runs after switching branches | `data/raw/` and `data/raw_sim/` are gitignored, so old `.npz` files persist across `git checkout` | Delete `data/raw data/raw_sim` before regenerating when switching simulation configs |
| **6** | Inflated latency numbers (`> 10 ms`) when running `evaluate_all.py` | Background CPU contention (e.g. parallel pytest or video encoding) stalled Python's user-space benchmark loop | Run latency profiling and `evaluate_all.py` on an **uncontended** machine |
| **7** | CSV SHA-256 mismatch between Windows and macOS/Linux | Calling `df.to_csv(path)` without `lineterminator="\\n"` writes CRLF on Windows | Always pass `lineterminator="\\n"` on every CSV export (matching `.gitattributes`) |

---

## 5.5 Step-by-Step Guide: Making Your First Meaningful Contribution

Suppose you want to add a **15th experimental feature** or a **new operational stress sweep** (say, testing $10\\%$ random PMU packet loss) cleanly like a senior contributor:

1. **Create a clean feature branch** so `master-audit` / `main` stays untouched:
   `git checkout -b feat/pmu-packet-dropout-study`
2. **Respect strict causality & channel isolation:** Read *only* from `data/raw/*.npz` (never `data/raw_sim/` or `metadata` truth keys!) and slice strictly on `[t0, t0 + T_obs]`. Use `quantize_feature()` on any newly computed feature.
3. **Add a clean module & unit test FIRST:** For example, add `src/pmu_fsa/evaluation/packet_dropout.py` and write `tests/test_packet_dropout.py` asserting (a) deterministic seeded dropout masks, (b) graceful handling without NaN crashes, and (c) zero test-set leakage.
4. **Wire into `scripts/evaluate_all.py` and `scripts/build_summary.py`** using `lineterminator="\\n"` on CSV exports, then add placeholders to `docs/templates/*.tmpl` if reporting new numbers in the rendered docs.
5. **Run the complete verification checklist before committing:**
   ```bash
   PYTHONPATH=src .venv/bin/python3 scripts/build_summary.py
   PYTHONPATH=src .venv/bin/python3 scripts/render_docs.py --check
   PYTHONPATH=src .venv/bin/python3 -m pytest tests/ -q
   ```
   When all tests pass and `render_docs.py --check` exits `0`, your contribution is scientifically verified, reproducible, and ready for review!

> **[Quick Self-Check]** Why must you NEVER edit `README.md` or `docs/IEEE_BTP_Research_Paper.md` directly to fix a typo in an empirical metric? *(Answer: Both are auto-rendered from `docs/templates/*.tmpl` + `results/summary.json`; direct edits fail `make check-docs` and `tests/test_doc_consistency.py`, and will be overwritten on the next `render_docs.py` run!)*
"""
