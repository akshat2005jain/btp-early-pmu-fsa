#!/usr/bin/env python3
"""Render project documentation from docs/templates/*.tmpl and results/summary.json."""

from __future__ import annotations

import argparse
import difflib
import json
import math
import py_compile
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Canonical (template_relative_path, output_relative_path) pairs
DOC_TARGETS: Tuple[Tuple[str, str], ...] = (
    ("docs/templates/README.md.tmpl", "README.md"),
    ("docs/templates/IEEE_BTP_Research_Paper.md.tmpl", "docs/IEEE_BTP_Research_Paper.md"),
    ("docs/templates/BTP_Final_Presentation.html.tmpl", "docs/BTP_Final_Presentation.html"),
    ("docs/templates/generate_project_guide.py.tmpl", "scripts/generate_project_guide.py"),
)

_PLACEHOLDER_RE = re.compile(r"\{\{([^{}]+)\}\}")
_EXPR_RE = re.compile(
    r"^\s*([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)(?::([^{}\s]+))?\s*$"
)


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is forbidden in summary.json")


def load_summary(summary_path: Path) -> Dict[str, Any]:
    path = Path(summary_path)
    if not path.exists():
        raise FileNotFoundError(f"Summary JSON not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def resolve_key(summary: Dict[str, Any], key_path: str) -> Any:
    """Resolve a dot-separated key path inside summary, failing loudly on missing/invalid values."""
    cur: Any = summary
    parts = key_path.split(".")
    for idx, part in enumerate(parts):
        if not isinstance(cur, dict) or part not in cur:
            prefix = ".".join(parts[: idx + 1])
            raise KeyError(f"Missing summary key '{key_path}' (failed at '{prefix}')")
        cur = cur[part]

    if cur is None:
        raise ValueError(f"Summary key '{key_path}' resolved to None")
    if isinstance(cur, (dict, list)):
        raise ValueError(
            f"Summary key '{key_path}' resolved to container type {type(cur).__name__}; expected scalar"
        )
    if isinstance(cur, float) and not math.isfinite(cur):
        raise ValueError(f"Summary key '{key_path}' resolved to non-finite float ({cur!r})")
    return cur


# Word forms for boolean flags, so prose follows a computed flag instead of asserting an outcome.
# Use e.g. {{statistics.regression_vs_ridge_ood.mlp.significant_holm_005:sig}}.
BOOL_WORD_SPECS = {
    "sig": ("statistically significant", "not statistically significant"),
}


def _format_value(val: Any, fmt_spec: Optional[str], key_path: str) -> str:
    if fmt_spec is None:
        return str(val)
    if fmt_spec in BOOL_WORD_SPECS:
        if not isinstance(val, bool):
            raise ValueError(f"Spec ':{fmt_spec}' needs a boolean, but '{key_path}' is {val!r}")
        yes, no = BOOL_WORD_SPECS[fmt_spec]
        return yes if val else no
    try:
        return format(val, fmt_spec)
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"Failed to format key '{key_path}' (value={val!r}) with spec ':{fmt_spec}': {exc}"
        ) from exc


def render_template_text(
    template_text: str,
    summary: Dict[str, Any],
    source_name: str = "<template>",
) -> Tuple[str, int]:
    """Render template_text against summary, returning (rendered_text, placeholder_count)."""
    count = 0

    def _replace(match: re.Match) -> str:
        nonlocal count
        raw_expr = match.group(1)
        expr_match = _EXPR_RE.match(raw_expr)
        if not expr_match:
            raise ValueError(
                f"Malformed placeholder '{{{{{raw_expr}}}}}' in {source_name}"
            )
        key_path, fmt_spec = expr_match.group(1), expr_match.group(2)
        val = resolve_key(summary, key_path)
        count += 1
        return _format_value(val, fmt_spec, key_path)

    rendered = _PLACEHOLDER_RE.sub(_replace, template_text)

    if "{{" in rendered:
        idx = rendered.index("{{")
        snippet = rendered[max(0, idx - 30) : idx + 60].replace("\n", "\\n")
        raise ValueError(
            f"Unresolved or unclosed '{{{{' placeholder remaining in {source_name} near: {snippet!r}"
        )

    return rendered, count


def _validate_rendered_target(target_rel: str, rendered_text: str, target_path: Optional[Path] = None) -> None:
    if target_rel.endswith(".py"):
        compile(rendered_text, str(target_path or target_rel), "exec")


def render_all_docs(
    project_root: Path = PROJECT_ROOT,
    summary_path: Optional[Path] = None,
    templates_root: Optional[Path] = None,
    output_root: Optional[Path] = None,
    targets: Tuple[Tuple[str, str], ...] = DOC_TARGETS,
) -> Dict[str, Dict[str, Any]]:
    """Render all configured templates to disk and validate Python outputs via py_compile."""
    project_root = Path(project_root).resolve()
    sum_path = Path(summary_path) if summary_path is not None else (project_root / "results" / "summary.json")
    tmpl_base = Path(templates_root).resolve() if templates_root is not None else project_root
    out_base = Path(output_root).resolve() if output_root is not None else project_root

    summary = load_summary(sum_path)
    report: Dict[str, Dict[str, Any]] = {}

    for tmpl_rel, out_rel in targets:
        tmpl_path = tmpl_base / tmpl_rel
        out_path = out_base / out_rel
        if not tmpl_path.exists():
            raise FileNotFoundError(f"Template file missing: {tmpl_path}")
        tmpl_text = tmpl_path.read_text(encoding="utf-8")
        rendered, n_placeholders = render_template_text(tmpl_text, summary, source_name=str(tmpl_path))
        _validate_rendered_target(out_rel, rendered, target_path=out_path)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")

        if out_rel.endswith(".py"):
            py_compile.compile(str(out_path), doraise=True)

        report[out_rel] = {
            "template": str(tmpl_rel),
            "output": str(out_path),
            "placeholders_rendered": n_placeholders,
            "bytes": len(rendered.encode("utf-8")),
        }

    return report


def check_all_docs(
    project_root: Path = PROJECT_ROOT,
    summary_path: Optional[Path] = None,
    templates_root: Optional[Path] = None,
    output_root: Optional[Path] = None,
    targets: Tuple[Tuple[str, str], ...] = DOC_TARGETS,
) -> Tuple[bool, List[str], Dict[str, int]]:
    """Verify all rendered targets on disk match templates + summary.json byte-for-byte."""
    project_root = Path(project_root).resolve()
    sum_path = Path(summary_path) if summary_path is not None else (project_root / "results" / "summary.json")
    tmpl_base = Path(templates_root).resolve() if templates_root is not None else project_root
    out_base = Path(output_root).resolve() if output_root is not None else project_root

    summary = load_summary(sum_path)
    diffs: List[str] = []
    counts: Dict[str, int] = {}

    for tmpl_rel, out_rel in targets:
        tmpl_path = tmpl_base / tmpl_rel
        out_path = out_base / out_rel
        if not tmpl_path.exists():
            raise FileNotFoundError(f"Template file missing: {tmpl_path}")
        tmpl_text = tmpl_path.read_text(encoding="utf-8")
        expected, n_placeholders = render_template_text(tmpl_text, summary, source_name=str(tmpl_path))
        _validate_rendered_target(out_rel, expected, target_path=out_path)
        counts[out_rel] = n_placeholders

        if not out_path.exists():
            diffs.append(f"MISSING rendered target: {out_path}")
            continue

        actual = out_path.read_text(encoding="utf-8")
        if actual != expected:
            udiff = list(
                difflib.unified_diff(
                    actual.splitlines(keepends=True),
                    expected.splitlines(keepends=True),
                    fromfile=f"{out_rel} (on disk)",
                    tofile=f"{out_rel} (expected from summary.json)",
                    n=2,
                )
            )
            preview = "".join(udiff[:40])
            diffs.append(f"DRIFT detected in {out_rel}:\n{preview}")

        if out_rel.endswith(".py"):
            py_compile.compile(str(out_path), doraise=True)

    return len(diffs) == 0, diffs, counts


def parse_args(args: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render or verify docs from docs/templates/*.tmpl and results/summary.json.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--project-root", type=str, default=str(PROJECT_ROOT), help="Repository root directory")
    parser.add_argument("--summary", type=str, default=None, help="Path to summary.json")
    parser.add_argument("--templates-root", type=str, default=None, help="Override base directory for templates")
    parser.add_argument("--output-root", type=str, default=None, help="Override base directory for rendered outputs")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify all rendered documents on disk match templates + summary.json byte-for-byte",
    )
    return parser.parse_args(args)


def main(args: Optional[List[str]] = None) -> int:
    parsed = parse_args(args)
    root = Path(parsed.project_root).resolve()
    sum_path = Path(parsed.summary) if parsed.summary else None
    tmpl_root = Path(parsed.templates_root) if parsed.templates_root else None
    out_root = Path(parsed.output_root) if parsed.output_root else None

    if parsed.check:
        ok, diffs, counts = check_all_docs(
            project_root=root,
            summary_path=sum_path,
            templates_root=tmpl_root,
            output_root=out_root,
        )
        if not ok:
            for d in diffs:
                sys.stderr.write(d + "\n")
            sys.stderr.write(
                f"FAIL: {len(diffs)} document(s) out of sync with summary.json. "
                "Run 'PYTHONPATH=src .venv/bin/python3 scripts/render_docs.py' to update.\n"
            )
            return 1
        summary_str = ", ".join(f"{k} ({v})" for k, v in counts.items())
        print(f"PASS: all {len(counts)} rendered docs match summary.json byte-for-byte [{summary_str}]")
        return 0

    report = render_all_docs(
        project_root=root,
        summary_path=sum_path,
        templates_root=tmpl_root,
        output_root=out_root,
    )
    for out_rel, info in report.items():
        print(f"Rendered {out_rel} ({info['placeholders_rendered']} placeholders, {info['bytes']} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
