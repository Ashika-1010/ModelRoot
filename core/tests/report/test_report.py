"""Unit, security, deterministic fixture, and CLI integration tests for M26 reports."""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
from datetime import UTC, datetime

import pytest

from modelroot.cli.main import main
from modelroot.engine.pipeline import diagnose
from modelroot.evidence.rules import RULE_SET_VERSION, check_wording
from modelroot.explain import TemplateExplainer
from modelroot.hypotheses.overfitting import OverfittingHypothesis
from modelroot.report import render_report
from modelroot.schemas.common import (
    Algorithm,
    EvidenceKind,
    ExperimentStatus,
    HypothesisType,
    PrimaryMetric,
    RulesProfile,
    Severity,
    SplitMode,
    Status,
)
from modelroot.schemas.config import AnalysisConfig, ModelSpec, SplitConfig
from modelroot.schemas.evidence import Evidence
from modelroot.schemas.experiment import ExperimentResult
from modelroot.schemas.hypothesis import Decision, EffectResult, HypothesisResult, TriggerResult
from modelroot.schemas.metrics import MetricResult
from modelroot.schemas.result import AnalysisResult, AssessmentResult, ReferenceResult

H3C_VERBATIM_CAVEAT = (
    "ModelRoot cannot distinguish proxy leakage from a legitimately strong feature "
    "without knowing whether the feature is available at prediction time; "
    "this finding requires domain review."
)


def _golden_report_fixture(*, poison: str | None = None) -> AnalysisResult:
    """Build a deterministic multi-status AnalysisResult fixture matching §3.2 contracts."""
    col_name = poison if poison is not None else "niche_plan"
    target_name = poison if poison is not None else "churn"
    headline_str = (
        f"Baseline underperforms reference on {target_name}"
        if poison is not None
        else "Baseline decision_tree underperforms random_forest on macro_f1 (gap=0.1800)."
    )

    h1 = HypothesisResult(
        id="h1-overfitting",
        type=HypothesisType.overfitting,
        status=Status.supported,
        evidence_strength=0.92,
        severity=Severity.high,
        priority_rank=1,
        trigger=TriggerResult(
            fired=True,
            rule_id="OF-T1",
            values={"train_score": 0.94, "holdout_score": 0.72, "gap": 0.22},
        ),
        diagnostic_evidence_ids=["ev_of_gap"],
        experiment_ids=["E-OF-1"],
        effect=EffectResult(
            metric="macro_f1",
            baseline=0.72,
            intervention=0.81,
            delta=0.09,
            ci_low=0.04,
            ci_high=0.14,
            n=800,
        ),
        decision=Decision(
            rule_id="OF-D1",
            rule_text="Supported when regularization reduces gap and improves holdout.",
            rules_profile=RulesProfile.full,
            criteria_met={"delta_min": True, "ci_excludes_zero": True, "consistency": True},
        ),
        caveats=["The gap may also arise from label noise."],
        recommended_actions=["Apply regularized depth constraints."],
    )
    h3c = HypothesisResult(
        id="leakage_target_proxy",
        type=HypothesisType.leakage,
        subtype="target_proxy",
        status=Status.weakly_supported,
        evidence_strength=0.60,
        severity=Severity.medium,
        priority_rank=2,
        trigger=TriggerResult(
            fired=True,
            rule_id="LK-C-T1",
            values={"suspects": col_name, "n_suspects": 1, "top_sf_auc": 0.93},
        ),
        diagnostic_evidence_ids=["ev_lk_proxy"],
        experiment_ids=["E-LK-3"],
        effect=EffectResult(
            metric="macro_f1",
            baseline=0.72,
            intervention=0.68,
            delta=0.04,
            ci_low=0.01,
            ci_high=0.07,
            n=800,
        ),
        decision=Decision(
            rule_id="LK-C-D1",
            rule_text="Target-proxy ceiling weakly_supported without transfer/user flag.",
            rules_profile=RulesProfile.full,
            criteria_met={"delta_min": True, "user_flagged_or_transfer": False},
        ),
        caveats=[H3C_VERBATIM_CAVEAT],
    )
    h4 = HypothesisResult(
        id="h4-subgroup",
        type=HypothesisType.subgroup,
        status=Status.inconclusive,
        evidence_strength=0.20,
        priority_rank=3,
        trigger=TriggerResult(
            fired=True,
            rule_id="SG-T1",
            values={
                "fired": True,
                "n_candidates": 1,
                "max_gap_train": 0.19,
                "top_feature": col_name,
                "top_slice": "niche",
            },
        ),
        decision=Decision(
            rule_id="SG-D1",
            rule_text="Inconclusive when holdout slice n is underpowered.",
            rules_profile=RulesProfile.full,
            criteria_met={"slice_confirmed": False, "testable_sample_size": False},
        ),
        caveats=["Holdout slice n=18 below testable minimum."],
    )
    h2_rej = HypothesisResult(
        id="h2-imbalance-harm",
        type=HypothesisType.imbalance,
        subtype="harm",
        status=Status.rejected,
        evidence_strength=0.0,
        priority_rank=4,
        trigger=TriggerResult(
            fired=True,
            rule_id="IM-T1",
            values={"minority_share": 0.11, "acc_bacc_gap": 0.08},
        ),
        effect=EffectResult(
            metric="macro_f1",
            baseline=0.72,
            intervention=0.715,
            delta=-0.005,
            ci_low=-0.02,
            ci_high=0.01,
            n=800,
        ),
        decision=Decision(
            rule_id="IM-D2",
            rule_text="Rejected when CI upper < delta_min.",
            rules_profile=RulesProfile.full,
            criteria_met={"delta_min": False},
        ),
    )
    h3a_nt = HypothesisResult(
        id="leakage_duplicate",
        type=HypothesisType.leakage,
        subtype="duplicate",
        status=Status.not_triggered,
        evidence_strength=0.0,
        priority_rank=5,
        trigger=TriggerResult(
            fired=False,
            rule_id="LK-A-T1",
            values={"dup_fraction": 0.0, "n_holdout": 800},
        ),
        decision=Decision(
            rule_id="LK-A-D1",
            rule_text="Trigger not fired.",
            rules_profile=RulesProfile.full,
        ),
    )
    h5_na = HypothesisResult(
        id="h5-shift",
        type=HypothesisType.shift,
        status=Status.not_applicable,
        evidence_strength=0.0,
        priority_rank=6,
        trigger=TriggerResult(
            fired=False,
            rule_id="SH-T1",
            values={"fired": False, "reason": "no_current_dataset"},
        ),
        decision=Decision(
            rule_id="SH-D1",
            rule_text="Requires current dataset.",
            rules_profile=RulesProfile.full,
        ),
    )

    ev_list = [
        Evidence(
            id="ev_of_gap",
            kind=EvidenceKind.diagnostic,
            name="train_holdout_gap",
            value=0.22,
            n=800,
            method="metric_difference",
            hint="gap=0.2200",
        ),
        Evidence(
            id="ev_lk_proxy",
            kind=EvidenceKind.diagnostic,
            name="top_sf_auc",
            value=0.93,
            n=800,
            method="single_feature_cv",
            hint="auc=0.9300",
        ),
    ]
    explainer = TemplateExplainer()
    hyps = explainer.explain_all([h1, h3c, h4, h2_rej, h3a_nt, h5_na], evidence=ev_list)

    return AnalysisResult(
        analysis_id="golden-demo-report-001",
        created_at=datetime(2026, 12, 21, 12, 0, tzinfo=UTC),
        status="completed",
        config=AnalysisConfig(
            data_path=pathlib.Path(f"{target_name}.csv"),
            target=target_name,
            positive_class="1",
            split=SplitConfig(mode=SplitMode.single_file),
            model_spec=ModelSpec(algorithm=Algorithm.decision_tree, params={"max_depth": 12}),
            primary_metric=PrimaryMetric.macro_f1,
            seed=0,
        ),
        dataset_fingerprint="a" * 64,
        split_fingerprint="b" * 64,
        versions={"modelroot": "0.0.1"},
        rule_set_version=RULE_SET_VERSION,
        thresholds={"gap": 0.10, "delta_min": 0.02},
        assessment=AssessmentResult(
            baseline_metrics=[
                MetricResult(
                    name="macro_f1",
                    value=0.72,
                    split="holdout",
                    n=800,
                    ci_low=0.69,
                    ci_high=0.75,
                )
            ],
            dummy_metrics=[MetricResult(name="macro_f1", value=0.47, split="holdout", n=800)],
            reference=ReferenceResult(
                algorithm=Algorithm.random_forest,
                metrics=[MetricResult(name="macro_f1", value=0.83, split="holdout", n=800)],
            ),
            headroom=0.11,
            train_holdout_gap=0.22,
            underperforming=True,
            reasons=["Headroom >= 0.03", "Train-holdout gap >= 0.10"],
            headline=headline_str,
        ),
        hypotheses=hyps,
        experiments=[
            ExperimentResult(
                spec_id="E-OF-1",
                status=ExperimentStatus.completed,
                baseline_metric=0.72,
                intervention_metric=0.81,
                delta=0.09,
                ci_low=0.04,
                ci_high=0.14,
                n_eval=800,
                n_valid_boot=1000,
                consistency=0.90,
                runtime_s=0.42,
            )
        ],
        evidence=ev_list,
        warnings=[f"Sample warning referencing {col_name}"],
        timings={"total": 1.25},
        reproducibility_hash="c" * 64,
    )


def test_report_renders_html_md_json_in_exact_section_order() -> None:
    """Golden fixture renders HTML, MD, and JSON deterministically with caveats (D)."""
    res = _golden_report_fixture()

    html = render_report(res, "html")
    md = render_report(res, "md")
    js = render_report(res, "json")

    assert html == render_report(res, "html")
    assert md == render_report(res, "md")
    assert js == render_report(res, "json")

    # Verify exact section order: Assessment -> Hypotheses -> Experiments -> Evidence -> Verdict
    html_tokens = [
        "1. Assessment",
        "2. Hypotheses",
        "3. Experiments",
        "4. Evidence",
        "5. Verdict",
    ]
    md_tokens = [
        "## 1. Assessment",
        "## 2. Hypotheses",
        "## 3. Experiments",
        "## 4. Evidence",
        "## 5. Verdict",
    ]
    for doc, tokens in ((html, html_tokens), (md, md_tokens)):
        positions = [doc.index(tok) for tok in tokens]
        assert positions == sorted(positions)
        # Active and rejected/not_triggered/not_applicable statuses all appear with their numbers
        assert "rejected" in doc and "-0.0050" in doc
        assert "not_triggered" in doc
        assert "not_applicable" in doc
        # H3c verbatim limitation caveat present in report
        assert H3C_VERBATIM_CAVEAT in doc

    for h in res.hypotheses:
        assert h.explanation is not None
        assert check_wording(h.explanation.text, h.status) == []

    # JSON output matches schema contract identically
    roundtrip = AnalysisResult.model_validate_json(js)
    assert roundtrip == res

    with pytest.raises(ValueError, match="Unsupported report format"):
        render_report(res, "pdf")


@pytest.mark.security
def test_html_report_escapes_xss_and_contains_no_external_urls() -> None:
    """HTML report escapes <script> payloads and contains zero external URLs (Sec)."""
    xss_payload = "<script>alert('xss')</script>"
    res = _golden_report_fixture(poison=xss_payload)

    html = render_report(res, "html")
    assert "<script" not in html.lower()
    assert "&lt;script&gt;alert(&#39;xss&#39;)&lt;/script&gt;" in html

    # No external URLs (http://, https://, protocol-relative //) in rendered HTML
    assert not re.search(r"https?://", html, re.IGNORECASE)
    assert not re.search(r"""(?:src|href|url)\s*[=:(]\s*['"]?//""", html, re.IGNORECASE)


@pytest.mark.integration
def test_cli_report_from_result_json(tmp_path: pathlib.Path) -> None:
    """CLI `modelroot report RESULT.json --format ... --out ...` works for html, md, json (I)."""
    from fixtures.synthetic import make_overfit

    csv_path = make_overfit(tmp_path, n_train=140, n_test=260, n_noise=8, seed=42)
    cfg = AnalysisConfig(
        data_path=csv_path,
        target="label",
        positive_class="pos",
        split=SplitConfig(mode=SplitMode.split_column, split_column="split"),
        model_spec=ModelSpec(algorithm=Algorithm.decision_tree, params={"max_depth": 12}),
        seed=0,
    )
    analysis_res = diagnose(cfg, hypotheses=[OverfittingHypothesis])
    res_json_path = tmp_path / "result.json"
    res_json_path.write_text(analysis_res.model_dump_json(indent=2), encoding="utf-8")

    for fmt, ext in (("html", "html"), ("md", "md"), ("json", "json")):
        out_path = tmp_path / f"out.{ext}"
        with pytest.raises(SystemExit) as exc:
            main(["report", str(res_json_path), "--format", fmt, "--out", str(out_path)])
        assert exc.value.code == 0
        assert out_path.is_file()
        assert len(out_path.read_text(encoding="utf-8")) > 50

    # Subprocess CLI verification + error exit code 2 on bad file
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{invalid", encoding="utf-8")
    proc_bad = subprocess.run(
        [sys.executable, "-m", "modelroot", "report", str(bad_json), "--format", "md"],
        capture_output=True,
        text=True,
    )
    assert proc_bad.returncode == 2
