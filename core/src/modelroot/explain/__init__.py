"""Explanation templates, knowledge cards, and numeric-faithfulness helpers (M26)."""

from __future__ import annotations

from modelroot.explain.template_explainer import (
    TemplateExplainer,
    check_numeric_faithfulness,
    collect_allowed_numbers,
    load_all_knowledge_cards,
    load_knowledge_card,
)

__all__ = [
    "TemplateExplainer",
    "check_numeric_faithfulness",
    "collect_allowed_numbers",
    "load_all_knowledge_cards",
    "load_knowledge_card",
]
