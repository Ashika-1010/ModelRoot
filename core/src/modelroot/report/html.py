"""Offline-safe autoescaped HTML report renderer (M26)."""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from modelroot.report._common import build_report_context, fmt4, fmt_signed
from modelroot.schemas.result import AnalysisResult

_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


def _make_html_env() -> Environment:
    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATES_DIR)),
        autoescape=select_autoescape(enabled_extensions=("html", "html.j2", "j2", "xml")),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["fmt4"] = fmt4
    env.filters["fmt_signed"] = fmt_signed
    return env


def render_html_report(result: AnalysisResult) -> str:
    """Render an :class:`AnalysisResult` as a self-contained HTML5 report.

    All dynamic strings (column names, filenames, warnings, caveats, explanations)
    are HTML-escaped via Jinja2 autoescaping, and no external URLs are emitted.

    Args:
        result: Completed or partial analysis artifact.

    Returns:
        Rendered HTML string.
    """
    env = _make_html_env()
    template = env.get_template("report.html.j2")
    ctx = build_report_context(result)
    return template.render(**ctx)
