"""Deterministic template explainer, knowledge cards, and numeric-faithfulness check (M26)."""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader

from modelroot.evidence.rules import check_wording
from modelroot.schemas.common import HypothesisType
from modelroot.schemas.evidence import Evidence
from modelroot.schemas.hypothesis import ExplanationOutput, HypothesisResult

logger = logging.getLogger(__name__)

_EXPLAIN_DIR = Path(__file__).resolve().parent
_TEMPLATES_DIR = _EXPLAIN_DIR / "templates"
_KNOWLEDGE_DIR = _EXPLAIN_DIR / "knowledge"

_NUMBER_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_.])([+-]?\d+(?:\.\d+)?)(%?)(?![A-Za-z0-9_])")

_TEMPLATE_MAP: dict[tuple[HypothesisType, str | None], str] = {
    (HypothesisType.overfitting, None): "overfitting.j2",
    (HypothesisType.imbalance, "distortion"): "imbalance.j2",
    (HypothesisType.imbalance, "harm"): "imbalance.j2",
    (HypothesisType.imbalance, None): "imbalance.j2",
    (HypothesisType.leakage, "duplicate"): "leakage_duplicate.j2",
    (HypothesisType.leakage, "identifier"): "leakage_identifier.j2",
    (HypothesisType.leakage, "target_proxy"): "leakage_target_proxy.j2",
    (HypothesisType.subgroup, "representation_related"): "subgroup.j2",
    (HypothesisType.subgroup, "intrinsic_or_unresolved"): "subgroup.j2",
    (HypothesisType.subgroup, None): "subgroup.j2",
    (HypothesisType.shift, None): "shift.j2",
}

_CARD_NAMES: tuple[str, ...] = (
    "overfitting",
    "imbalance",
    "leakage",
    "subgroup",
    "shift",
    "stats_notes",
)


def _fmt4(value: Any) -> str:
    """Format finite float to 4 decimal places without negative zero."""
    num = float(value)
    if abs(num) < 5e-5:
        num = 0.0
    return f"{num:.4f}"


def _fmt_signed(value: Any) -> str:
    """Format finite float with explicit sign to 4 decimal places."""
    num = float(value)
    if abs(num) < 5e-5:
        num = 0.0
    return f"{num:+.4f}"


def _fmt_int(value: Any) -> str:
    """Format integer count."""
    return str(int(value))


def _make_jinja_env() -> Environment:
    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATES_DIR)),
        autoescape=False,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    env.filters["fmt4"] = _fmt4
    env.filters["fmt_signed"] = _fmt_signed
    env.filters["fmt_int"] = _fmt_int
    return env


def _normalize_evidence_map(
    evidence: Sequence[Evidence] | Mapping[str, Evidence] | None,
) -> dict[str, Evidence]:
    if evidence is None:
        return {}
    if isinstance(evidence, Mapping):
        return {str(k): v for k, v in evidence.items()}
    return {ev.id: ev for ev in evidence}


def collect_allowed_numbers(
    hypothesis_result: HypothesisResult,
    evidence: Sequence[Evidence] | Mapping[str, Evidence] | None = None,
    *,
    extra_numbers: Sequence[float | int] | None = None,
) -> tuple[list[float], list[int]]:
    """Collect numeric values and integer sample counts present in evidence/trigger/effect.

    Args:
        hypothesis_result: Target hypothesis verdict.
        evidence: Optional sequence or ID mapping of :class:`Evidence` items.
        extra_numbers: Optional caller-supplied numeric values (e.g. experiment counts).

    Returns:
        Tuple of ``(numeric_values, integer_counts)`` available for grounding checks.
    """
    floats: list[float] = []
    ints: list[int] = []

    def _add_val(raw: Any) -> None:
        if isinstance(raw, bool) or raw is None:
            return
        if isinstance(raw, int):
            ints.append(raw)
            floats.append(float(raw))
        elif isinstance(raw, float) and math.isfinite(raw):
            floats.append(raw)
            if raw.is_integer():
                ints.append(int(raw))

    if hypothesis_result.effect is not None:
        eff = hypothesis_result.effect
        for attr in ("baseline", "intervention", "delta", "ci_low", "ci_high", "n"):
            _add_val(getattr(eff, attr))

    for val in hypothesis_result.trigger.values.values():
        _add_val(val)

    ev_map = _normalize_evidence_map(evidence)
    cited_ids = set(hypothesis_result.diagnostic_evidence_ids)
    exp_ids = set(hypothesis_result.experiment_ids)
    for ev_id, ev in ev_map.items():
        if ev_id in cited_ids or (ev.experiment_id is not None and ev.experiment_id in exp_ids):
            _add_val(ev.value)
            _add_val(ev.ci_low)
            _add_val(ev.ci_high)
            _add_val(ev.n)

    if extra_numbers is not None:
        for num in extra_numbers:
            _add_val(num)

    return floats, ints


def check_numeric_faithfulness(
    text: str,
    hypothesis_result: HypothesisResult,
    evidence: Sequence[Evidence] | Mapping[str, Evidence] | None = None,
    *,
    extra_numbers: Sequence[float | int] | None = None,
) -> list[str]:
    """Verify every numeric token in rendered explanation text traces to evidence.

    Checks §8.1 faithfulness rules:
    - Every decimal or percentage token must match an allowed evidence/trigger/effect value
      within half-ULP of displayed decimal precision (``%`` tokens allow ``value * 100``).
    - Every standalone integer token with ``abs(val) >= 11`` must match a grounded integer
      quantity (such as ``effect.n`` or an evidence ``n`` / integer trigger count).

    Args:
        text: Rendered explanation text to check.
        hypothesis_result: Hypothesis verdict being explained.
        evidence: Optional evidence records associated with the analysis.
        extra_numbers: Optional extra grounded numbers.

    Returns:
        List of violation messages (empty if all numbers trace to evidence).
    """
    allowed_floats, allowed_ints = collect_allowed_numbers(
        hypothesis_result,
        evidence,
        extra_numbers=extra_numbers,
    )
    violations: list[str] = []

    for match in _NUMBER_TOKEN_RE.finditer(text):
        num_str, pct_sign = match.group(1), match.group(2)
        is_decimal = "." in num_str
        if is_decimal:
            decimals = len(num_str.split(".", 1)[1])
            tol = 0.5 * (10.0 ** (-decimals)) + 1e-9
            displayed = float(num_str)
            if pct_sign:
                ok = any(
                    abs(displayed - src) <= tol or abs(displayed - (src * 100.0)) <= tol
                    for src in allowed_floats
                )
            else:
                ok = any(abs(displayed - src) <= tol for src in allowed_floats)
            if not ok:
                violations.append(
                    f"Ungrounded decimal token {match.group(0)!r} not found in evidence."
                )
        else:
            int_val = int(num_str)
            if pct_sign:
                tol = 0.5 + 1e-9
                displayed = float(int_val)
                ok = any(
                    abs(displayed - src) <= tol or abs(displayed - (src * 100.0)) <= tol
                    for src in allowed_floats
                )
                if not ok:
                    violations.append(
                        f"Ungrounded percentage token {match.group(0)!r} not found in evidence."
                    )
            elif abs(int_val) >= 11 and int_val not in allowed_ints:
                violations.append(
                    f"Ungrounded integer token {match.group(0)!r} (>= 11) not found in evidence."
                )

    return violations


def load_knowledge_card(name: HypothesisType | str) -> str:
    """Load one static cited Markdown knowledge card from ``explain/knowledge/``.

    Args:
        name: Hypothesis type or card stem (e.g. ``'overfitting'`` or ``'stats_notes'``).

    Returns:
        UTF-8 Markdown contents of the requested knowledge card.

    Raises:
        ValueError: If no knowledge card exists for *name*.
    """
    key = name.value if isinstance(name, HypothesisType) else str(name).strip().lower()
    if key not in _CARD_NAMES:
        raise ValueError(
            f"Unknown knowledge card {name!r}; expected one of {', '.join(_CARD_NAMES)}."
        )
    card_path = _KNOWLEDGE_DIR / f"{key}.md"
    if not card_path.is_file():
        raise FileNotFoundError(f"Knowledge card file missing: {card_path}")
    return card_path.read_text(encoding="utf-8")


def load_all_knowledge_cards() -> dict[str, str]:
    """Return a deterministic mapping of card name to Markdown contents."""
    return {name: load_knowledge_card(name) for name in _CARD_NAMES}


class TemplateExplainer:
    """Deterministic Jinja2-backed template explainer for HypothesisResult objects."""

    def __init__(self) -> None:
        self._env = _make_jinja_env()

    def _select_template_name(self, hypothesis_result: HypothesisResult) -> str:
        key = (hypothesis_result.type, hypothesis_result.subtype)
        if key in _TEMPLATE_MAP:
            return _TEMPLATE_MAP[key]
        if hypothesis_result.type == HypothesisType.leakage:
            if "identifier" in hypothesis_result.id:
                return "leakage_identifier.j2"
            if "proxy" in hypothesis_result.id:
                return "leakage_target_proxy.j2"
            return "leakage_duplicate.j2"
        return _TEMPLATE_MAP[(hypothesis_result.type, None)]

    def explain(
        self,
        hypothesis_result: HypothesisResult,
        evidence: Sequence[Evidence] | Mapping[str, Evidence] | None = None,
    ) -> ExplanationOutput:
        """Render a deterministic, wording-validated template explanation.

        Args:
            hypothesis_result: Hypothesis verdict to explain.
            evidence: Optional evidence items or ID map from the analysis result.

        Returns:
            :class:`ExplanationOutput` with ``source="template"``.

        Raises:
            ValueError: If rendered explanation fails wording or numeric-faithfulness validation.
        """
        template_name = self._select_template_name(hypothesis_result)
        template = self._env.get_template(template_name)

        ev_map = _normalize_evidence_map(evidence)
        matched_evidence = [
            ev_map[eid] for eid in hypothesis_result.diagnostic_evidence_ids if eid in ev_map
        ]
        tv = dict(hypothesis_result.trigger.values)
        for ev in matched_evidence:
            tv.setdefault(ev.name, ev.value)

        rendered = template.render(
            result=hypothesis_result,
            hypothesis_type=hypothesis_result.type.value,
            subtype=hypothesis_result.subtype,
            status=hypothesis_result.status.value,
            severity=hypothesis_result.severity.value if hypothesis_result.severity else None,
            trigger=hypothesis_result.trigger,
            tv=tv,
            effect=hypothesis_result.effect,
            decision=hypothesis_result.decision,
            caveats=hypothesis_result.caveats,
            recommended_actions=hypothesis_result.recommended_actions,
            evidence=matched_evidence,
        )
        text = " ".join(rendered.split())

        violations = check_wording(text, hypothesis_result.status)
        if violations:
            raise ValueError(
                f"Template explanation for {hypothesis_result.id!r} violated wording policy: "
                + "; ".join(violations)
            )

        num_violations = check_numeric_faithfulness(text, hypothesis_result, evidence)
        if num_violations:
            raise ValueError(
                f"Template explanation for {hypothesis_result.id!r} failed numeric faithfulness: "
                + "; ".join(num_violations)
            )

        return ExplanationOutput(
            source="template",
            text=text,
            provenance=f"template:{template_name}",
        )

    def explain_all(
        self,
        hypotheses: Sequence[HypothesisResult],
        evidence: Sequence[Evidence] | Mapping[str, Evidence] | None = None,
        *,
        warnings: list[str] | None = None,
    ) -> list[HypothesisResult]:
        """Attach template explanations per hypothesis, containing failures with warnings."""
        updated: list[HypothesisResult] = []
        for h in hypotheses:
            if h.explanation is not None:
                updated.append(h)
                continue
            try:
                expl = self.explain(h, evidence=evidence)
            except Exception as exc:
                msg = f"Template explanation failed for {h.id!r}: {type(exc).__name__}: {exc}"
                logger.warning(msg)
                if warnings is not None:
                    warnings.append(msg)
                updated.append(h.model_copy(update={"explanation": None}))
            else:
                updated.append(h.model_copy(update={"explanation": expl}))
        return updated
