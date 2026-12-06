"""The shipped artifacts must have been produced by exactly the result-source files in this tree."""
from __future__ import annotations

import json
from pathlib import Path

from pmu_fsa.provenance import result_source_files, source_tree_sha256

ROOT = Path(__file__).resolve().parents[1]


def test_source_fingerprint_matches_manifest_and_summary():
    current = source_tree_sha256(ROOT)
    manifest = json.loads((ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((ROOT / "results" / "summary.json").read_text(encoding="utf-8"))
    assert manifest["source_tree_sha256"] == current, (
        "data/manifest.json was generated from different source code: re-run scripts/run_all.py"
    )
    assert summary["environment"]["source_tree_sha256"] == current, (
        "results/summary.json was generated from different source code: re-run scripts/run_all.py"
    )


def test_source_fingerprint_is_line_ending_independent(tmp_path: Path):
    for rel in ("src/pmu_fsa/a.py", "configs/c.yaml", "requirements.lock"):
        (tmp_path / "lf" / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "crlf" / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "lf" / rel).write_bytes(b"x = 1\ny = 2\n")
        (tmp_path / "crlf" / rel).write_bytes(b"x = 1\r\ny = 2\r\n")
    assert source_tree_sha256(tmp_path / "lf") == source_tree_sha256(tmp_path / "crlf")
    (tmp_path / "lf" / "configs" / "c.yaml").write_bytes(b"x = 9\n")
    assert source_tree_sha256(tmp_path / "lf") != source_tree_sha256(tmp_path / "crlf")


def test_source_fingerprint_covers_the_pipeline():
    rels = {p.relative_to(ROOT).as_posix() for p in result_source_files(ROOT)}
    for required in (
        "src/pmu_fsa/simulation/dynamic_engine.py",
        "src/pmu_fsa/features/extractor.py",
        "configs/default_50hz.yaml",
        "requirements.lock",
        "scripts/build_summary.py",
    ):
        assert required in rels
    assert not any(r.startswith("tests/") or r.startswith("docs/") for r in rels)


def test_git_state_outside_a_checkout_has_no_nulls(tmp_path: Path):
    from pmu_fsa.provenance import git_state

    state = git_state(tmp_path)
    assert state == {"git_commit": "unknown", "git_source_dirty": "unknown"}
