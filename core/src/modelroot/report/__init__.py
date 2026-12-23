"""Report generation interface supporting HTML, Markdown, and JSON (M26)."""

from __future__ import annotations

from modelroot.report.html import render_html_report
from modelroot.report.json import render_json_report
from modelroot.report.md import render_markdown_report
from modelroot.schemas.result import AnalysisResult


def render_report(result: AnalysisResult, fmt: str = "html") -> str:
    """Render an :class:`AnalysisResult` in the requested output format.

    Args:
        result: Analysis output artifact.
        fmt: Output format: ``"html"``, ``"md"``, or ``"json"``.

    Returns:
        Rendered report content as string.

    Raises:
        ValueError: If *fmt* is not one of ``"html"``, ``"md"``, or ``"json"``.
    """
    key = fmt.strip().lower()
    if key == "html":
        return render_html_report(result)
    if key == "md":
        return render_markdown_report(result)
    if key == "json":
        return render_json_report(result)
    raise ValueError(f"Unsupported report format {fmt!r}; expected 'html', 'md', or 'json'.")


__all__ = [
    "render_html_report",
    "render_json_report",
    "render_markdown_report",
    "render_report",
]
