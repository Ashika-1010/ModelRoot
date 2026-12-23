"""Canonical JSON report renderer (M26)."""

from __future__ import annotations

from modelroot.schemas.result import AnalysisResult


def render_json_report(result: AnalysisResult) -> str:
    """Render an :class:`AnalysisResult` as formatted canonical JSON.

    Args:
        result: Completed or partial analysis artifact.

    Returns:
        Pretty-printed UTF-8 JSON string matching ``AnalysisResult`` schema.
    """
    return result.model_dump_json(indent=2) + "\n"
