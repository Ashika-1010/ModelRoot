"""Shared report view-model helpers and formatting utilities (M26)."""

from __future__ import annotations

from typing import Any

from modelroot.schemas.common import HypothesisType, Status
from modelroot.schemas.result import AnalysisResult

H3C_LIMITATION_CAVEAT: str = (
    "ModelRoot cannot distinguish proxy leakage from a legitimately strong feature "
    "without knowing whether the feature is available at prediction time; "
    "this finding requires domain review."
)

_ACTIVE_STATUSES: frozenset[Status] = frozenset(
    {Status.supported, Status.weakly_supported, Status.inconclusive}
)


def fmt4(value: Any) -> str:
    """Format a float to 4 decimal places without negative zero."""
    num = float(value)
    if abs(num) < 5e-5:
        num = 0.0
    return f"{num:.4f}"


def fmt_signed(value: Any) -> str:
    """Format a signed float to 4 decimal places without negative zero."""
    num = float(value)
    if abs(num) < 5e-5:
        num = 0.0
    return f"{num:+.4f}"


def _format_scalar(val: Any) -> str:
    if isinstance(val, bool) or val is None:
        return str(val)
    if isinstance(val, float):
        return fmt4(val)
    return str(val)


def _hypothesis_label(h_type: str, subtype: str | None) -> str:
    return f"{h_type}:{subtype}" if subtype else h_type


def build_report_context(result: AnalysisResult) -> dict[str, Any]:
    """Build deterministic context ordered Assessment -> Hypotheses -> Experiments -> Verdict."""
    active_hypotheses: list[dict[str, Any]] = []
    inactive_hypotheses: list[dict[str, Any]] = []
    diagnostic_evidence_rows: list[dict[str, str]] = []
    supported_summary: list[dict[str, str]] = []
    has_target_proxy = False

    for h in result.hypotheses:
        label = _hypothesis_label(h.type.value, h.subtype)
        caveats = list(h.caveats)
        if h.type == HypothesisType.leakage and h.subtype == "target_proxy":
            has_target_proxy = True
            if H3C_LIMITATION_CAVEAT not in caveats:
                caveats.append(H3C_LIMITATION_CAVEAT)

        tv_items = [(str(k), _format_scalar(v)) for k, v in h.trigger.values.items()]
        criteria_items = [(str(k), bool(v)) for k, v in h.decision.criteria_met.items()]

        vm: dict[str, Any] = {
            "id": h.id,
            "label": label,
            "status": h.status.value,
            "severity": h.severity.value if h.severity else None,
            "priority_rank": h.priority_rank,
            "evidence_strength": h.evidence_strength,
            "decision_rule_id": h.decision.rule_id,
            "decision_rule_text": h.decision.rule_text,
            "rules_profile": h.decision.rules_profile.value,
            "trigger_rule_id": h.trigger.rule_id,
            "trigger_fired": h.trigger.fired,
            "trigger_values": tv_items,
            "criteria_met": criteria_items,
            "effect": h.effect,
            "caveats": caveats,
            "recommended_actions": list(h.recommended_actions),
            "explanation": h.explanation,
        }

        if h.status in _ACTIVE_STATUSES:
            active_hypotheses.append(vm)
        else:
            inactive_hypotheses.append(vm)

        if h.status in (Status.supported, Status.weakly_supported):
            if h.explanation is not None:
                summary_txt = h.explanation.text
            elif h.effect is not None:
                summary_txt = (
                    f"{h.effect.metric} delta {fmt_signed(h.effect.delta)} "
                    f"(CI [{fmt4(h.effect.ci_low)}, {fmt4(h.effect.ci_high)}], n={h.effect.n})"
                )
            else:
                summary_txt = h.decision.rule_text
            supported_summary.append(
                {
                    "label": label,
                    "status": h.status.value,
                    "severity": h.severity.value if h.severity else "",
                    "summary": summary_txt,
                }
            )

        ev_ids_str = ", ".join(h.diagnostic_evidence_ids)
        if tv_items:
            for k, v in tv_items:
                diagnostic_evidence_rows.append(
                    {
                        "hypothesis": label,
                        "rule_id": h.trigger.rule_id,
                        "key": k,
                        "value": v,
                        "ev_ids": ev_ids_str,
                    }
                )
        elif ev_ids_str:
            diagnostic_evidence_rows.append(
                {
                    "hypothesis": label,
                    "rule_id": h.trigger.rule_id,
                    "key": "(diagnostic)",
                    "value": f"strength={fmt4(h.evidence_strength)}",
                    "ev_ids": ev_ids_str,
                }
            )

    return {
        "result": result,
        "active_hypotheses": active_hypotheses,
        "inactive_hypotheses": inactive_hypotheses,
        "diagnostic_evidence_rows": diagnostic_evidence_rows,
        "supported_summary": supported_summary,
        "target_proxy_caveat": H3C_LIMITATION_CAVEAT if has_target_proxy else None,
    }
