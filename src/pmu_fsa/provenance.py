"""Content-based provenance for generated artifacts.

A git commit hash cannot name a commit that does not exist yet, so artifacts generated from an
uncommitted tree could only ever record the parent commit. ``source_tree_sha256`` fingerprints the
exact files that determine every shipped number (simulation, features, models, evaluation,
summary aggregation, configuration and pinned dependencies). It is recorded in
``data/manifest.json`` and ``results/summary.json``; ``tests/test_provenance.py`` recomputes it
from the checked-out tree, so anyone can confirm the artifacts were produced by exactly this code,
whatever commit it ends up in.

Line endings are normalised to LF so the fingerprint is identical on Windows, Linux and macOS.
"""
from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Dict, List, Union

# Files whose content determines the shipped results. Documentation templates, the PDF builder
# and tests are excluded: they cannot change a number (docs are guarded by render_docs --check).
RESULT_SOURCE_GLOBS = (
    "src/pmu_fsa/**/*.py",
    "configs/*.yaml",
    "configs/*.yml",
    "configs/*.json",
    "requirements.lock",
    "scripts/run_all.py",
    "scripts/run_simulations.py",
    "scripts/extract_features.py",
    "scripts/train_models.py",
    "scripts/evaluate_all.py",
    "scripts/run_reserve_study.py",
    "scripts/build_summary.py",
    "scripts/generate_figures.py",
)


def result_source_files(root: Union[str, Path]) -> List[Path]:
    root = Path(root)
    files = set()
    for pattern in RESULT_SOURCE_GLOBS:
        for fp in root.glob(pattern):
            if fp.is_file() and "__pycache__" not in fp.parts:
                files.add(fp)
    return sorted(files, key=lambda p: p.relative_to(root).as_posix())


def source_tree_sha256(root: Union[str, Path]) -> str:
    """SHA-256 over (relative POSIX path, LF-normalised content) of every result-source file."""
    root = Path(root)
    h = hashlib.sha256()
    for fp in result_source_files(root):
        rel = fp.relative_to(root).as_posix()
        data = fp.read_bytes().replace(b"\r\n", b"\n")
        h.update(rel.encode("utf-8") + b"\0")
        h.update(hashlib.sha256(data).hexdigest().encode("ascii") + b"\n")
    return h.hexdigest()


def git_state(root: Union[str, Path]) -> Dict[str, object]:
    """HEAD commit and whether result-source files differ from it.

    Both values are the string ``"unknown"`` outside a git checkout (e.g. a source archive), so
    the summary never holds a null; ``source_tree_sha256`` still identifies the code exactly.
    """
    root = Path(root)

    def _git(args: List[str]) -> str:
        try:
            out = subprocess.check_output(["git", *args], cwd=str(root), stderr=subprocess.DEVNULL, timeout=5)
            return out.decode("utf-8").strip()
        except Exception:
            return "unknown"

    commit = _git(["rev-parse", "HEAD"])
    if commit == "unknown":
        return {"git_commit": "unknown", "git_source_dirty": "unknown"}
    rels = [fp.relative_to(root).as_posix() for fp in result_source_files(root)]
    status = _git(["status", "--porcelain", "--", *rels]) if rels else ""
    return {"git_commit": commit, "git_source_dirty": bool(status and status != "unknown")}
