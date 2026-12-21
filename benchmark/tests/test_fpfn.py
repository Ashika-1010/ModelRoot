"""Tests for M24 FP/FN diagnostic listing and deterministic tags (group 6)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from modelroot.schemas.common import Algorithm, HypothesisType, RulesProfile, Status
from modelroot.schemas.config import AnalysisConfig, ModelSpec
from modelroot.schemas.hypothesis import (
    Decision,
    EffectResult,
    ExplanationOutput,
    HypothesisResult,
    TriggerResult,
)
from modelroot.schemas.metrics import MetricResult
from modelroot.schemas.result import (
    AnalysisResult,
    AssessmentResult,
    ReferenceResult,
)

from modelroot_bench.fpfn import ALLOWED_FPFN_TAGS, TAG_DISCLAIMER, build_fpfn_report
from modelroot_bench.io import rewrite_jsonl_atomic
from modelroot_bench.scenario import (
    BenchmarkRecord,
    GroundTruth,
    InjectedFailure,
    InjectionSpec,
    ScenarioResult,
    ScenarioSpec,
)
from modelroot_bench.scoring import score


def _make_record(
    sid: str,
    scenario_class: str,
    injected: list[str],
    statuses: dict[str, str],
    control_statuses: dict[str, str] | None = None,
) -> BenchmarkRecord:
    spec = ScenarioSpec(
        id=sid,
        dataset="synth_ds",
        model_spec={"algorithm": "random_forest", "params": {}},
        scenario_class=scenario_class,  # type: ignore[arg-type]
        injections=[InjectionSpec(label=lbl, severity="S2") for lbl in injected],
        seed=100,
        role="heldout",
    )
    gt = GroundTruth(
        injected=[InjectedFailure(label=lbl, severity="S2") for lbl in injected],
        impact=0.08 if injected else 0.0,
        no_effect=False,
    )
    res = ScenarioResult(
        scenario_id=sid,
        statuses=statuses,
        control_statuses=control_statuses or {},
        top1=next(iter(statuses.keys()), None),
        runtime_s=0.1,
        analysis_hash=f"h_{sid}",
    )
    return BenchmarkRecord(spec=spec, ground_truth=gt, result=res)


def _analysis_with_hyps(sid: str, hyps: list[HypothesisResult]) -> AnalysisResult:
    return AnalysisResult(
        analysis_id=sid,
        created_at=datetime(2026, 12, 14, tzinfo=UTC),
        status="completed",
        config=AnalysisConfig(
            data_path=Path("synth_ds.csv"),
            target="target",
            positive_class="1",
            model_spec=ModelSpec(algorithm=Algorithm.random_forest),
        ),
        dataset_fingerprint="dfp",
        split_fingerprint="sfp",
        versions={"modelroot": "0.1.0"},
        rule_set_version="1.0.0",
        assessment=AssessmentResult(
            baseline_metrics=[MetricResult(name="roc_auc", value=0.8, split="holdout", n=100)],
            dummy_metrics=[MetricResult(name="roc_auc", value=0.5, split="holdout", n=100)],
            reference=ReferenceResult(
                algorithm=Algorithm.logistic_regression,
                metrics=[MetricResult(name="roc_auc", value=0.78, split="holdout", n=100)],
            ),
            headroom=0.0,
            train_holdout_gap=0.04,
            underperforming=False,
            headline="ok",
        ),
        hypotheses=hyps,
        experiments=[],
        reproducibility_hash="rh1",
    )


def _hyp(
    hid: str,
    htype: HypothesisType,
    status: Status,
    *,
    subtype: str | None = None,
    fired: bool = True,
    criteria: dict[str, bool] | None = None,
    caveats: list[str] | None = None,
    confounded: bool = False,
) -> HypothesisResult:
    return HypothesisResult(
        id=hid,
        type=htype,
        subtype=subtype,
        status=status,
        evidence_strength=0.6,
        priority_rank=1,
        trigger=TriggerResult(fired=fired, rule_id=f"T_{hid}", values={"val": 0.12}),
        effect=EffectResult(
            metric="roc_auc",
            baseline=0.75,
            intervention=0.82,
            delta=0.07,
            ci_low=0.03,
            ci_high=0.11,
            n=100,
        ),
        confounders_checked=["c1"] if confounded else [],
        caveats=caveats or [],
        decision=Decision(
            rule_id=f"R_{hid}",
            rule_text="rule",
            rules_profile=RulesProfile.full,
            criteria_met=criteria or {"adequately_powered": False},
        ),
        explanation=ExplanationOutput(source="template", text="diag"),
    )


def test_fpfn_completeness_uniqueness_score_parity_and_all_tags(tmp_path: Path) -> None:
    """Group 6: Exact ScoreReport count parity, uniqueness, optional analyses, all 7 tags."""
    records = [
        # 1. Clean control flagged via natural control -> natural_flag
        _make_record(
            "s_nat",
            "clean_control",
            [],
            {"overfitting": "supported"},
            control_statuses={"overfitting": "supported"},
        ),
        # 2. Injected overfitting gets weakly_supported with cap caveat -> strict FN
        _make_record(
            "s_weak", "single_failure", ["overfitting"], {"overfitting": "weakly_supported"}
        ),
        # 3. Injected subgroup inconclusive with resolution limit -> gate_inconclusive
        _make_record("s_inc", "single_failure", ["subgroup"], {"subgroup": "inconclusive"}),
        # 4. Injected imbalance not_triggered -> not_triggered
        _make_record("s_nt", "single_failure", ["imbalance"], {"imbalance": "not_triggered"}),
        # 5. Injected shift rejected -> trigger_but_rejected, plus cross-label FP on overfitting
        _make_record(
            "s_rej_cross",
            "single_failure",
            ["shift"],
            {"shift": "rejected", "overfitting": "supported"},
        ),
    ]
    res_path = tmp_path / "res.jsonl"
    rewrite_jsonl_atomic(records, res_path)

    # First run without analyses_dir
    out_no_a = tmp_path / "fpfn_no_a.json"
    rep_no_a = build_fpfn_report(in_path=res_path, out_path=out_no_a)
    assert rep_no_a.n_analyses_loaded == 0
    assert rep_no_a.tag_disclaimer == TAG_DISCLAIMER
    assert out_no_a.is_file()

    # Every (scenario_id, label) appears at most once
    pairs = [(e.scenario_id, e.label) for e in rep_no_a.entries]
    assert len(pairs) == len(set(pairs))

    # Exact totals match M12 score() lenient/strict metric sums
    sc = score(records)
    expected_l_fp = sum(m.fp for m in sc.lenient_metrics.values())
    expected_l_fn = sum(m.fn for m in sc.lenient_metrics.values())
    expected_s_fp = sum(m.fp for m in sc.strict_metrics.values())
    expected_s_fn = sum(m.fn for m in sc.strict_metrics.values())
    assert rep_no_a.lenient_fp == expected_l_fp
    assert rep_no_a.lenient_fn == expected_l_fn
    assert rep_no_a.strict_fp == expected_s_fp
    assert rep_no_a.strict_fn == expected_s_fn

    # Now enrich with AnalysisResult JSONs and verify all 7 deterministic tags + metadata
    a_dir = tmp_path / "analyses"
    a_dir.mkdir()
    (a_dir / "s_weak.json").write_text(
        _analysis_with_hyps(
            "s_weak",
            [
                _hyp(
                    "overfitting",
                    HypothesisType.overfitting,
                    Status.weakly_supported,
                    caveats=["downgraded due to confounder"],
                    confounded=True,
                )
            ],
        ).model_dump_json(),
        encoding="utf-8",
    )
    (a_dir / "s_inc.json").write_text(
        _analysis_with_hyps(
            "s_inc",
            [
                _hyp(
                    "subgroup",
                    HypothesisType.subgroup,
                    Status.inconclusive,
                    criteria={"resolution_limited": True, "adequately_powered": False},
                    caveats=["Experiment was underpowered and resolution limit applied"],
                )
            ],
        ).model_dump_json(),
        encoding="utf-8",
    )

    rep_a = build_fpfn_report(in_path=res_path, analyses_dir=a_dir)
    assert rep_a.n_analyses_loaded == 2

    all_observed_tags = {tag for entry in rep_a.entries for tag in entry.tags}
    assert set(ALLOWED_FPFN_TAGS).issubset(all_observed_tags) or (
        all_observed_tags == set(ALLOWED_FPFN_TAGS)
    )
    assert all_observed_tags == set(ALLOWED_FPFN_TAGS)

    by_key = {(e.scenario_id, e.label): e for e in rep_a.entries}
    weak_entry = by_key[("s_weak", "overfitting")]
    assert weak_entry.analysis_available is True
    assert weak_entry.rule_id == "R_overfitting"
    assert weak_entry.trigger_values == {"val": 0.12}
    assert weak_entry.effect is not None and weak_entry.effect["delta"] == 0.07
    assert "weak_status" in weak_entry.tags
    assert "cap_applied" in weak_entry.tags

    inc_entry = by_key[("s_inc", "subgroup")]
    assert "gate_inconclusive" in inc_entry.tags
    assert "resolution_limited" in inc_entry.gate_failures
    assert "adequately_powered" in inc_entry.gate_failures
