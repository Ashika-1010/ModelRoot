"""False Positive / False Negative diagnostic listing and tagging tool (M24)."""

from __future__ import annotations

import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

from modelroot.schemas.hypothesis import HypothesisResult
from modelroot.schemas.result import AnalysisResult
from pydantic import BaseModel, ConfigDict, Field

from modelroot_bench.io import read_benchmark_records
from modelroot_bench.scenario import BenchmarkRecord, ScenarioResult
from modelroot_bench.scoring import (
    _aggregate_statuses,
    _canonicalize_label,
    _is_detected,
    _is_subtype,
    _status_order,
    _type_level_name,
)

ALLOWED_FPFN_TAGS: tuple[str, ...] = (
    "natural_flag",
    "weak_status",
    "gate_inconclusive",
    "cap_applied",
    "not_triggered",
    "trigger_but_rejected",
    "cross_label",
)

TAG_DISCLAIMER = (
    "Descriptive tags summarize observed diagnostic states only and do not establish causality."
)


class FPFNEntry(BaseModel):
    """Single unique (scenario_id, label) false-positive or false-negative entry."""

    model_config = ConfigDict(extra="forbid")

    scenario_id: str
    dataset: str
    algorithm: str
    seed: int
    scenario_class: str
    role: str
    label: str
    injected_labels: list[str] = Field(default_factory=list)
    distractors: list[str] = Field(default_factory=list)
    impact: float
    no_effect: bool
    status: str
    control_status: str
    lenient_error: Literal["FP", "FN"] | None = None
    strict_error: Literal["FP", "FN"] | None = None
    analysis_available: bool = False
    rule_id: str | None = None
    criteria_met: dict[str, bool] | None = None
    effect: dict[str, Any] | None = None
    gate_failures: list[str] = Field(default_factory=list)
    trigger_fired: bool | None = None
    trigger_values: dict[str, float | str | bool | int | None] | None = None
    tags: list[str] = Field(default_factory=list)


class FPFNReport(BaseModel):
    """Complete deterministic FP/FN breakdown matching ScoreReport counts."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    n_scenarios: int
    n_analyses_loaded: int = 0
    total_entries: int = 0
    lenient_fp: int = 0
    lenient_fn: int = 0
    strict_fp: int = 0
    strict_fn: int = 0
    per_label_counts: dict[str, dict[str, int]] = Field(default_factory=dict)
    tag_disclaimer: str = TAG_DISCLAIMER
    entries: list[FPFNEntry] = Field(default_factory=list)


def _atomic_write_text(text: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=out_path.parent,
            prefix=f".{out_path.name}.tmp.",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _collect_all_targets(records: list[BenchmarkRecord]) -> list[str]:
    """Mirror target collection in ``scoring.score()`` exactly."""
    all_targets: set[str] = set()
    for rec in records:
        for inj in rec.ground_truth.injected:
            lbl = _canonicalize_label(inj.label)
            all_targets.add(lbl)
            if _is_subtype(lbl):
                all_targets.add(_type_level_name(lbl))
        for sub in rec.ground_truth.expected_subtypes:
            all_targets.add(_canonicalize_label(sub))
        if rec.result:
            for lbl in rec.result.statuses:
                c_lbl = _canonicalize_label(lbl)
                all_targets.add(c_lbl)
                if _is_subtype(c_lbl):
                    all_targets.add(_type_level_name(c_lbl))
    if not all_targets:
        all_targets.add("overfitting")
    return sorted(all_targets)


def _evaluate_target_error(
    rec: BenchmarkRecord,
    target: str,
    *,
    strict: bool,
) -> Literal["FP", "FN"] | None:
    gt = rec.ground_truth
    res = rec.result or ScenarioResult(scenario_id=rec.spec.id)
    statuses = _aggregate_statuses(res.statuses)
    st = statuses.get(target, "not_triggered")
    detected = _is_detected(st, strict=strict)

    if _is_subtype(target):
        expected: bool | None = None
        for k, v in gt.expected_subtypes.items():
            if _canonicalize_label(k) == target:
                expected = bool(v)
                break
        if expected is None:
            injected_labels = [_canonicalize_label(i.label) for i in gt.injected]
            if target in injected_labels:
                expected = True
            elif any(
                _type_level_name(i) == _type_level_name(target)
                for i in injected_labels
                if _is_subtype(i)
            ):
                expected = False
            else:
                return None
        if expected is True:
            if gt.no_effect:
                return "FP" if detected else None
            return None if detected else "FN"
        return "FP" if detected else None

    injected_labels = [_canonicalize_label(i.label) for i in gt.injected]
    is_injected = (target in injected_labels) or any(
        _type_level_name(i) == target for i in injected_labels
    )
    if is_injected:
        if gt.no_effect:
            return "FP" if detected else None
        return None if detected else "FN"
    return "FP" if detected else None


def _match_hypothesis_result(
    analysis: AnalysisResult | None, target: str
) -> HypothesisResult | None:
    if analysis is None or not analysis.hypotheses:
        return None
    if _is_subtype(target):
        t_type, t_sub = target.split(":", 1)
        for h in analysis.hypotheses:
            if h.type.value == t_type and (h.subtype or "").lower() == t_sub:
                return h
        return None

    matching = [h for h in analysis.hypotheses if h.type.value == target]
    if not matching:
        return None
    return max(matching, key=lambda h: _status_order(h.status.value))


def _extract_gate_failures(h: HypothesisResult | None) -> list[str]:
    if h is None:
        return []
    failures: list[str] = []
    criteria = h.decision.criteria_met
    for key in sorted(criteria.keys()):
        val = criteria[key]
        if key == "resolution_limited" and val is True:
            failures.append("resolution_limited")
        elif val is False and (
            "power" in key
            or "gate" in key
            or "sample_size" in key
            or "ci_" in key
            or "delta" in key
            or "slice_confirmed" in key
        ):
            failures.append(key)
    for cav in h.caveats:
        low = cav.lower()
        if "underpowered" in low and "underpowered" not in failures:
            failures.append("underpowered")
        if "resolution limit" in low and "resolution_limited" not in failures:
            failures.append("resolution_limited")
    return sorted(failures)


def _compute_tags(
    *,
    target: str,
    status: str,
    control_status: str,
    lenient_error: Literal["FP", "FN"] | None,
    strict_error: Literal["FP", "FN"] | None,
    injected_labels: list[str],
    hyp: HypothesisResult | None,
    gate_failures: list[str],
) -> list[str]:
    tags: list[str] = []
    has_fp = lenient_error == "FP" or strict_error == "FP"
    has_fn = lenient_error == "FN" or strict_error == "FN"

    if has_fp:
        ctrl_match = (lenient_error == "FP" and _is_detected(control_status, strict=False)) or (
            strict_error == "FP" and _is_detected(control_status, strict=True)
        )
        if ctrl_match:
            tags.append("natural_flag")

    if status == "weakly_supported":
        tags.append("weak_status")

    if status == "inconclusive" or any(
        gf in gate_failures
        for gf in (
            "adequately_powered",
            "testable_sample_size",
            "underpowered",
            "resolution_limited",
        )
    ):
        tags.append("gate_inconclusive")

    if hyp is not None and status == "weakly_supported":
        cav_text = " ".join(hyp.caveats).lower()
        if (
            bool(hyp.confounders_checked)
            or "downgraded" in cav_text
            or "capped" in cav_text
            or "unavailable_at_inference" in cav_text
            or (hyp.type.value == "leakage" and hyp.subtype == "target_proxy")
        ):
            tags.append("cap_applied")

    if has_fn and (status == "not_triggered" or (hyp is not None and not hyp.trigger.fired)):
        tags.append("not_triggered")

    if has_fn and status == "rejected":
        tags.append("trigger_but_rejected")

    if has_fp and injected_labels:
        inj_expanded = set(injected_labels) | {_type_level_name(i) for i in injected_labels}
        if target not in inj_expanded and _type_level_name(target) not in inj_expanded:
            tags.append("cross_label")

    # Preserve exact canonical order from ALLOWED_FPFN_TAGS
    return [t for t in ALLOWED_FPFN_TAGS if t in tags]


def build_fpfn_report(
    *,
    in_path: str | Path,
    analyses_dir: str | Path | None = None,
    out_path: str | Path | None = None,
) -> FPFNReport:
    """List every FP and FN across lenient and strict thresholds (once per scenario-label)."""
    records = read_benchmark_records(in_path)
    sorted_records = sorted(records, key=lambda r: r.spec.id)
    all_targets = _collect_all_targets(sorted_records)

    analyses_by_id: dict[str, AnalysisResult] = {}
    a_dir = Path(analyses_dir) if analyses_dir is not None else None
    if a_dir is not None and a_dir.is_dir():
        for rec in sorted_records:
            cand = a_dir / f"{rec.spec.id}.json"
            if cand.is_file():
                analyses_by_id[rec.spec.id] = AnalysisResult.model_validate_json(
                    cand.read_text(encoding="utf-8")
                )

    entries: list[FPFNEntry] = []
    per_label: dict[str, dict[str, int]] = defaultdict(
        lambda: {"lenient_fp": 0, "lenient_fn": 0, "strict_fp": 0, "strict_fn": 0}
    )
    tot_l_fp = tot_l_fn = tot_s_fp = tot_s_fn = 0

    for rec in sorted_records:
        res = rec.result or ScenarioResult(scenario_id=rec.spec.id)
        agg_statuses = _aggregate_statuses(res.statuses)
        agg_ctrl = _aggregate_statuses(res.control_statuses)
        analysis = analyses_by_id.get(rec.spec.id)
        algo = (
            str(rec.spec.model_spec.get("algorithm", "random_forest"))
            if isinstance(rec.spec.model_spec, dict)
            else rec.spec.model_spec.algorithm.value
        )
        injected_labels = sorted({_canonicalize_label(i.label) for i in rec.ground_truth.injected})

        for target in all_targets:
            l_err = _evaluate_target_error(rec, target, strict=False)
            s_err = _evaluate_target_error(rec, target, strict=True)
            if l_err is None and s_err is None:
                continue

            if l_err == "FP":
                tot_l_fp += 1
                per_label[target]["lenient_fp"] += 1
            elif l_err == "FN":
                tot_l_fn += 1
                per_label[target]["lenient_fn"] += 1

            if s_err == "FP":
                tot_s_fp += 1
                per_label[target]["strict_fp"] += 1
            elif s_err == "FN":
                tot_s_fn += 1
                per_label[target]["strict_fn"] += 1

            status = agg_statuses.get(target, "not_triggered")
            ctrl_status = agg_ctrl.get(target, "not_triggered")
            hyp = _match_hypothesis_result(analysis, target)
            gate_failures = _extract_gate_failures(hyp)
            tags = _compute_tags(
                target=target,
                status=status,
                control_status=ctrl_status,
                lenient_error=l_err,
                strict_error=s_err,
                injected_labels=injected_labels,
                hyp=hyp,
                gate_failures=gate_failures,
            )

            entries.append(
                FPFNEntry(
                    scenario_id=rec.spec.id,
                    dataset=rec.spec.dataset,
                    algorithm=algo,
                    seed=rec.spec.seed,
                    scenario_class=rec.spec.scenario_class,
                    role=rec.spec.role,
                    label=target,
                    injected_labels=injected_labels,
                    distractors=list(rec.ground_truth.distractors),
                    impact=float(rec.ground_truth.impact),
                    no_effect=bool(rec.ground_truth.no_effect),
                    status=status,
                    control_status=ctrl_status,
                    lenient_error=l_err,
                    strict_error=s_err,
                    analysis_available=hyp is not None,
                    rule_id=hyp.decision.rule_id if hyp is not None else None,
                    criteria_met=(
                        dict(sorted(hyp.decision.criteria_met.items())) if hyp is not None else None
                    ),
                    effect=(
                        hyp.effect.model_dump(mode="json")
                        if hyp is not None and hyp.effect is not None
                        else None
                    ),
                    gate_failures=gate_failures,
                    trigger_fired=bool(hyp.trigger.fired) if hyp is not None else None,
                    trigger_values=(
                        dict(sorted(hyp.trigger.values.items())) if hyp is not None else None
                    ),
                    tags=tags,
                )
            )

    report = FPFNReport(
        n_scenarios=len(sorted_records),
        n_analyses_loaded=len(analyses_by_id),
        total_entries=len(entries),
        lenient_fp=tot_l_fp,
        lenient_fn=tot_l_fn,
        strict_fp=tot_s_fp,
        strict_fn=tot_s_fn,
        per_label_counts={k: dict(per_label[k]) for k in sorted(per_label)},
        entries=entries,
    )
    if out_path is not None:
        _atomic_write_text(report.model_dump_json(indent=2) + "\n", Path(out_path))
    return report
