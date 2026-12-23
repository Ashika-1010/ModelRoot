"""Deterministic Markdown report renderer (M26)."""

from __future__ import annotations

from modelroot.report._common import build_report_context, fmt4, fmt_signed
from modelroot.schemas.result import AnalysisResult


def render_markdown_report(result: AnalysisResult) -> str:
    """Render an :class:`AnalysisResult` as structured Markdown.

    Follows exact section order: Assessment → Hypotheses → Experiments → Evidence → Verdict.

    Args:
        result: Completed or partial analysis artifact.

    Returns:
        UTF-8 Markdown string.
    """
    ctx = build_report_context(result)
    lines: list[str] = [
        f"# ModelRoot Diagnosis Report ({result.analysis_id})",
        "",
        f"- **Status:** `{result.status}`",
        f"- **Dataset:** `{result.config.data_path}` (`target={result.config.target}`, "
        f"`positive={result.config.positive_class}`)",
        f"- **Model:** `{result.config.model_spec.algorithm.value}` | "
        f"**Metric:** `{result.config.primary_metric.value}`",
        f"- **Rule set:** `{result.rule_set_version}` | **Schema:** `{result.schema_version}`",
        f"- **Reproducibility hash:** `{result.reproducibility_hash}`",
        "",
        "## 1. Assessment",
        "",
        f"**Headline:** {result.assessment.headline}",
        "",
        f"- **Underperforming:** {'Yes' if result.assessment.underperforming else 'No'}",
        f"- **Headroom:** {fmt4(result.assessment.headroom)}",
        f"- **Train-holdout gap:** {fmt4(result.assessment.train_holdout_gap)}",
    ]
    if result.assessment.current_drop is not None:
        lines.append(f"- **Current drop:** {fmt4(result.assessment.current_drop)}")
    if result.assessment.reasons:
        lines.append("- **Reasons:** " + "; ".join(result.assessment.reasons))

    lines.extend(
        [
            "",
            "| Source | Metric | Split | Value | n | 95% CI |",
            "|---|---|---|---|---:|---|",
        ]
    )
    for m in result.assessment.baseline_metrics:
        ci = (
            f"[{fmt4(m.ci_low)}, {fmt4(m.ci_high)}]"
            if m.ci_low is not None and m.ci_high is not None
            else "-"
        )
        lines.append(
            f"| Baseline ({result.config.model_spec.algorithm.value}) | {m.name} | {m.split} | "
            f"{fmt4(m.value)} | {m.n} | {ci} |"
        )
    for m in result.assessment.dummy_metrics:
        ci = (
            f"[{fmt4(m.ci_low)}, {fmt4(m.ci_high)}]"
            if m.ci_low is not None and m.ci_high is not None
            else "-"
        )
        lines.append(f"| Majority dummy | {m.name} | {m.split} | {fmt4(m.value)} | {m.n} | {ci} |")
    for m in result.assessment.reference.metrics:
        ci = (
            f"[{fmt4(m.ci_low)}, {fmt4(m.ci_high)}]"
            if m.ci_low is not None and m.ci_high is not None
            else "-"
        )
        lines.append(
            f"| Reference ({result.assessment.reference.algorithm.value}) | {m.name} | "
            f"{m.split} | {fmt4(m.value)} | {m.n} | {ci} |"
        )

    lines.extend(["", "## 2. Hypotheses", ""])
    for section_title, hyp_list in (
        ("### Active / Inconclusive Hypotheses", ctx["active_hypotheses"]),
        (
            "### Rejected, Not-Triggered, and Not-Applicable Hypotheses",
            ctx["inactive_hypotheses"],
        ),
    ):
        if not hyp_list:
            continue
        lines.append(section_title)
        lines.append("")
        for h in hyp_list:
            rank_prefix = f"#{h['priority_rank']} " if h["priority_rank"] is not None else ""
            sev_str = f", severity=`{h['severity']}`" if h["severity"] else ""
            lines.append(
                f"#### {rank_prefix}{h['label']} — `{h['status']}`"
                f"{sev_str} (strength={fmt4(h['evidence_strength'])})"
            )
            lines.append("")
            if h["explanation"] is not None:
                lines.append(
                    f"- **Explanation ({h['explanation'].source}):** {h['explanation'].text}"
                )
            lines.append(
                f"- **Rule:** `{h['decision_rule_id']}` ({h['rules_profile']}) — "
                f"{h['decision_rule_text']}"
            )
            if h["effect"] is not None:
                eff = h["effect"]
                lines.append(
                    f"- **Effect ({eff.metric}):** baseline={fmt4(eff.baseline)}, "
                    f"intervention={fmt4(eff.intervention)}, delta={fmt_signed(eff.delta)}, "
                    f"CI=[{fmt4(eff.ci_low)}, {fmt4(eff.ci_high)}], n={eff.n}"
                )
            if h["trigger_values"]:
                tv_str = ", ".join(f"{k}={v}" for k, v in h["trigger_values"])
                rule_id = h["trigger_rule_id"]
                fired = h["trigger_fired"]
                lines.append(f"- **Trigger (`{rule_id}`, fired={fired}):** {tv_str}")
            if h["criteria_met"]:
                crit_str = ", ".join(f"{k}={'pass' if v else 'fail'}" for k, v in h["criteria_met"])
                lines.append(f"- **Criteria:** {crit_str}")
            for cav in h["caveats"]:
                lines.append(f"- **Caveat:** {cav}")
            for act in h["recommended_actions"]:
                lines.append(f"- **Recommended action:** {act}")
            lines.append("")

    lines.extend(["## 3. Experiments", ""])
    if result.experiments:
        lines.extend(
            [
                "| Spec ID | Status | Baseline | Intervention | Delta | 95% CI | n_eval |",
                "|---|---|---:|---:|---:|---|---:|",
            ]
        )
        for exp in result.experiments:
            lines.append(
                f"| `{exp.spec_id}` | {exp.status.value} | {fmt4(exp.baseline_metric)} | "
                f"{fmt4(exp.intervention_metric)} | {fmt_signed(exp.delta)} | "
                f"[{fmt4(exp.ci_low)}, {fmt4(exp.ci_high)}] | {exp.n_eval} |"
            )
    else:
        lines.append("No paired intervention experiments were executed.")

    lines.extend(["", "## 4. Evidence", ""])
    if result.evidence:
        lines.extend(
            [
                "| ID | Kind | Name | Value | n | Method |",
                "|---|---|---|---:|---:|---|",
            ]
        )
        for ev in result.evidence:
            n_str = str(ev.n) if ev.n is not None else "-"
            lines.append(
                f"| `{ev.id}` | {ev.kind.value} | {ev.name} | {fmt4(ev.value)} | "
                f"{n_str} | {ev.method} |"
            )
        lines.append("")
    if ctx["diagnostic_evidence_rows"]:
        lines.extend(
            [
                "| Hypothesis | Trigger Rule | Measurement | Value | Evidence IDs |",
                "|---|---|---|---|---|",
            ]
        )
        for row in ctx["diagnostic_evidence_rows"]:
            lines.append(
                f"| {row['hypothesis']} | `{row['rule_id']}` | `{row['key']}` | "
                f"{row['value']} | {row['ev_ids'] or '-'} |"
            )

    lines.extend(["", "## 5. Verdict", ""])
    lines.append(f"**Assessment headline:** {result.assessment.headline}")
    lines.append("")
    if ctx["supported_summary"]:
        for item in ctx["supported_summary"]:
            sev = f", severity={item['severity']}" if item["severity"] else ""
            lines.append(f"- **{item['label']}** (`{item['status']}`{sev}): {item['summary']}")
    else:
        lines.append("No failure hypothesis reached `supported` or `weakly_supported` status.")
    if result.warnings:
        lines.extend(["", "### Warnings", ""])
        for w in result.warnings:
            lines.append(f"- {w}")
    if ctx["target_proxy_caveat"]:
        lines.extend(["", f"> **Limitation (H3c target-proxy):** {ctx['target_proxy_caveat']}"])
    lines.append("")
    return "\n".join(lines)
