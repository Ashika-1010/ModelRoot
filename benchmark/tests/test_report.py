"""Tests for M24 deterministic RESULTS.md / RESULTS.json reporting (group 5)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from modelroot.schemas.common import (
    Algorithm,
    ExperimentStatus,
    HypothesisType,
    RulesProfile,
    Status,
)
from modelroot.schemas.config import AnalysisConfig, ModelSpec
from modelroot.schemas.experiment import ExperimentResult
from modelroot.schemas.hypothesis import (
    Decision,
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

from modelroot_bench.freeze import (
    create_freeze,
    load_and_verify_freeze,
)
from modelroot_bench.guard import HeldoutRunLogEntry, append_heldout_log_entry
from modelroot_bench.io import rewrite_jsonl_atomic
from modelroot_bench.manifest import build_manifest, write_manifest
from modelroot_bench.report import (
    FIXED_LIMITATIONS,
    compute_cluster_bootstrap,
    generate_report,
)
from modelroot_bench.scenario import (
    BenchmarkRecord,
    GroundTruth,
    InjectedFailure,
    InjectionSpec,
    ScenarioResult,
    ScenarioSpec,
)
from modelroot_bench.scoring import score


def _rec(
    sid: str,
    dataset: str,
    seed: int,
    scenario_class: str,
    injected: list[tuple[str, str]],
    statuses: dict[str, str],
    *,
    no_effect: bool = False,
    error: str | None = None,
    algo: str = "random_forest",
    top1: str | None = None,
) -> BenchmarkRecord:
    spec = ScenarioSpec(
        id=sid,
        dataset=dataset,
        model_spec={"algorithm": algo, "params": {}},
        scenario_class=scenario_class,  # type: ignore[arg-type]
        injections=[InjectionSpec(label=lbl, severity=sev) for lbl, sev in injected],
        seed=seed,
        role="heldout",
    )
    gt = GroundTruth(
        injected=[InjectedFailure(label=lbl, severity=sev) for lbl, sev in injected],
        impact=0.01 if no_effect or not injected else 0.08,
        no_effect=no_effect,
    )
    res = ScenarioResult(
        scenario_id=sid,
        status="error" if error else "completed",
        error=error,
        statuses=statuses,
        top1=top1 or next(iter(statuses.keys()), None),
        runtime_s=0.4,
        analysis_hash=f"h_{sid}",
    )
    return BenchmarkRecord(spec=spec, ground_truth=gt, result=res)


def _sample_records() -> list[BenchmarkRecord]:
    return [
        _rec("s1", "ds_a", 100, "clean_control", [], {}),
        _rec(
            "s2",
            "ds_a",
            100,
            "single_failure",
            [("overfitting", "S2")],
            {"overfitting": "supported"},
        ),
        _rec(
            "s3",
            "ds_a",
            101,
            "single_failure",
            [("leakage:duplicate", "S1")],
            {"leakage:duplicate": "weakly_supported"},
        ),
        _rec(
            "s4",
            "ds_b",
            100,
            "distractor",
            [("distractor:noise", "S1")],
            {"overfitting": "supported"},
        ),
        _rec("s5", "ds_b", 101, "single_failure", [("shift", "S3")], {}, no_effect=True),
        _rec("s6", "ds_b", 102, "single_failure", [("subgroup", "S2")], {}, error="timeout"),
    ]


def _minimal_analysis(sid: str) -> AnalysisResult:
    return AnalysisResult(
        analysis_id=sid,
        created_at=datetime(2026, 12, 14, tzinfo=UTC),
        status="completed",
        config=AnalysisConfig(
            data_path=Path("ds_a.csv"),
            target="target",
            positive_class="1",
            model_spec=ModelSpec(algorithm=Algorithm.random_forest),
        ),
        dataset_fingerprint="dfp",
        split_fingerprint="sfp",
        versions={"modelroot": "0.1.0"},
        rule_set_version="1.0.0",
        assessment=AssessmentResult(
            baseline_metrics=[
                MetricResult(
                    name="roc_auc", value=0.85, split="holdout", ci_low=0.8, ci_high=0.9, n=100
                )
            ],
            dummy_metrics=[MetricResult(name="roc_auc", value=0.5, split="holdout", n=100)],
            reference=ReferenceResult(
                algorithm=Algorithm.logistic_regression,
                metrics=[MetricResult(name="roc_auc", value=0.8, split="holdout", n=100)],
            ),
            headroom=0.0,
            train_holdout_gap=0.05,
            underperforming=False,
            headline="ok",
        ),
        hypotheses=[
            HypothesisResult(
                id="overfitting",
                type=HypothesisType.overfitting,
                subtype=None,
                status=Status.supported,
                evidence_strength=0.9,
                priority_rank=1,
                trigger=TriggerResult(fired=True, rule_id="T1", values={"gap": 0.14}),
                decision=Decision(
                    rule_id="R1",
                    rule_text="rule",
                    rules_profile=RulesProfile.full,
                    criteria_met={"gap": True},
                ),
                explanation=ExplanationOutput(source="template", text="ok"),
            )
        ],
        experiments=[
            ExperimentResult(
                spec_id="e1",
                status=ExperimentStatus.completed,
                baseline_metric=0.8,
                intervention_metric=0.88,
                delta=0.08,
                ci_low=0.04,
                ci_high=0.12,
                n_eval=50,
                n_valid_boot=50,
                runtime_s=0.1,
            ),
            ExperimentResult(
                spec_id="e2",
                status=ExperimentStatus.timeout,
                baseline_metric=0.0,
                intervention_metric=0.0,
                delta=0.0,
                ci_low=0.0,
                ci_high=0.0,
                n_eval=50,
                n_valid_boot=0,
                runtime_s=0.2,
                error="timed out",
            ),
        ],
        timings={"assess": 0.1, "hypotheses": 0.25},
        reproducibility_hash="rh1",
    )


def test_report_parity_determinism_provenance_and_telemetry(tmp_path: Path) -> None:
    """Group 5: M12 score parity, confusion/per-dataset/telemetry, guard provenance, byte parity."""
    records = _sample_records()
    res_path = tmp_path / "heldout.jsonl"
    rewrite_jsonl_atomic(records, res_path)

    _, frozen_path, _ = create_freeze(
        version="v1", seed_set="A", defaults=True, out_dir=tmp_path / "fr"
    )

    frozen = load_and_verify_freeze(frozen_path)
    manifest = build_manifest(
        grid_name="heldout_test_grid",
        specs=[r.spec for r in records],
        records=records,
        thresholds=frozen.thresholds,
        freeze_version=frozen.freeze_version,
        frozen_hash=frozen.frozen_hash,
        seed_set=frozen.seed_set,
        run_id="run_ok",
    )
    manifest_path = tmp_path / "heldout.jsonl.manifest.json"
    write_manifest(manifest, manifest_path)

    # Without matching guard log -> explicitly UNVERIFIED / NON-HELDOUT
    out_unv = tmp_path / "rep_unverified"
    doc_unv, md_unv, js_unv = generate_report(
        in_path=res_path,
        frozen_path=frozen_path,
        manifest_path=manifest_path,
        out_dir=out_unv,
        guard_log_path=tmp_path / "missing_guard.jsonl",
    )
    assert doc_unv.provenance.verified_heldout is False
    assert doc_unv.provenance.classification_label == "UNVERIFIED / NON-HELDOUT"
    assert doc_unv.experiment_telemetry.available is False
    assert "unavailable" in doc_unv.experiment_telemetry.message.lower()

    # Exact parity with M12 scoring.score()
    expected_score = score(sorted(records, key=lambda r: r.spec.id), n_boot=500, seed=42)
    assert doc_unv.score_report.model_dump() == expected_score.model_dump()
    assert doc_unv.silent_no_effect_count == 1
    assert doc_unv.silent_no_effect_by_label == {"shift": 1}
    assert doc_unv.silent_no_effect_by_dataset == {"ds_b": 1}
    assert len(doc_unv.error_scenarios) == 1
    assert doc_unv.error_scenarios[0]["scenario_id"] == "s6"
    assert len(doc_unv.per_dataset) == 2
    assert doc_unv.confusion_matrix_lenient["overfitting"]["overfitting"] == 1
    assert doc_unv.confusion_matrix_lenient["distractor:noise"]["overfitting"] == 1
    assert doc_unv.confusion_matrix_lenient["none"]["none"] == 1
    assert doc_unv.fixed_limitations == list(FIXED_LIMITATIONS)
    assert doc_unv.small_sample_warnings  # small dataset triggers small-sample warnings

    # With matching guard log + analyses dir -> HELD-OUT VERIFIED + telemetry populated
    guard_log = tmp_path / "guard.jsonl"
    append_heldout_log_entry(
        HeldoutRunLogEntry(
            run_id="run_ok",
            status="completed",
            freeze_version=frozen.freeze_version,
            frozen_hash=frozen.frozen_hash,
            rule_set_version=frozen.rule_set_version,
            seed_set=frozen.seed_set,
            seeds=list(frozen.seeds),
            assignment_sha256=frozen.assignment_sha256,
            code_fingerprint=frozen.code_fingerprint,
            out_path=str(res_path),
            n_scenarios=len(records),
            n_completed=5,
            n_errors=1,
            manifest_hash=manifest.manifest_hash,
        ),
        guard_log,
    )
    analyses_dir = tmp_path / "analyses"
    analyses_dir.mkdir()
    (analyses_dir / "s2.json").write_text(
        _minimal_analysis("s2").model_dump_json(), encoding="utf-8"
    )

    out1 = tmp_path / "rep1"
    out2 = tmp_path / "rep2"
    doc1, md1, js1 = generate_report(
        in_path=res_path,
        frozen_path=frozen_path,
        manifest_path=manifest_path,
        analyses_dir=analyses_dir,
        out_dir=out1,
        guard_log_path=guard_log,
    )
    doc2, md2, js2 = generate_report(
        in_path=res_path,
        frozen_path=frozen_path,
        manifest_path=manifest_path,
        analyses_dir=analyses_dir,
        out_dir=out2,
        guard_log_path=guard_log,
    )
    assert doc1.provenance.verified_heldout is True
    assert doc1.provenance.classification_label == "HELD-OUT VERIFIED"
    assert doc1.experiment_telemetry.available is True
    assert doc1.experiment_telemetry.completed_experiments == 1
    assert doc1.experiment_telemetry.timeout_experiments == 1
    assert doc1.experiment_telemetry.experiment_success_rate == pytest.approx(0.5)
    assert "assess" in doc1.experiment_telemetry.mean_stage_timings_s

    # Byte-identical deterministic outputs across repeated executions
    assert md1.read_bytes() == md2.read_bytes()
    assert js1.read_bytes() == js2.read_bytes()


def test_cluster_bootstrap_determinism_and_correlated_clusters() -> None:
    """Group 5: Cluster bootstrap is deterministic and reflects intra-cluster correlation."""
    # Construct 6 clusters with strong within-cluster correlation vs dispersed across clusters:
    # Correlated: 3 clusters all detected (F1=1), 3 clusters all missed (F1=0)
    # Dispersed: all 6 clusters half detected / half missed identically (F1~0.667 each)
    correlated: list[BenchmarkRecord] = []
    uncorrelated: list[BenchmarkRecord] = []
    for c_idx in range(6):
        ds = "ds_a" if c_idx < 3 else "ds_b"
        seed = 100 + (c_idx % 3)
        for j in range(4):
            sid = f"c_{c_idx}_{j}"
            det_corr = c_idx < 3
            correlated.append(
                _rec(
                    sid,
                    ds,
                    seed,
                    "single_failure",
                    [("overfitting", "S2")],
                    {"overfitting": "supported"} if det_corr else {},
                )
            )
            det_disp = j < 2
            uncorrelated.append(
                _rec(
                    sid,
                    ds,
                    seed,
                    "single_failure",
                    [("overfitting", "S2")],
                    {"overfitting": "supported"} if det_disp else {},
                )
            )

    ci_corr_1 = compute_cluster_bootstrap(correlated, n_boot=200, seed=42)
    ci_corr_2 = compute_cluster_bootstrap(correlated, n_boot=200, seed=42)
    ci_uncorr = compute_cluster_bootstrap(uncorrelated, n_boot=200, seed=42)

    assert ci_corr_1.model_dump() == ci_corr_2.model_dump()
    assert ci_corr_1.n_clusters == 6
    assert "coarse" in ci_corr_1.coarse_interval_note.lower()
    assert ci_corr_1.macro_strict_f1 is not None
    assert ci_uncorr.macro_strict_f1 is not None
    corr_width = ci_corr_1.macro_strict_f1[1] - ci_corr_1.macro_strict_f1[0]
    uncorr_width = ci_uncorr.macro_strict_f1[1] - ci_uncorr.macro_strict_f1[0]
    assert corr_width > uncorr_width
