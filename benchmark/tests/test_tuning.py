"""Tests for M24 dev-only coordinate-wise threshold tuning (groups 1 & 2)."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from modelroot.config.thresholds import Thresholds

from modelroot_bench.grid import build_grid, load_grid_config
from modelroot_bench.scenario import (
    BenchmarkRecord,
    GroundTruth,
    InjectedFailure,
    ScenarioResult,
    ScenarioSpec,
)
from modelroot_bench.tune import (
    TuningConfirmationRequired,
    TuningDryRunSummary,
    TuningError,
    TuningInfeasible,
    TuningReport,
    _select_representative_probe_specs,
    run_tuning,
)


def _write_grid(path: Path, grid: dict[str, Any]) -> Path:
    path.write_text(json.dumps(grid, indent=2), encoding="utf-8")
    return path


def _make_record(
    spec: ScenarioSpec,
    *,
    statuses: dict[str, str],
    control_statuses: dict[str, str] | None = None,
    no_effect: bool = False,
) -> BenchmarkRecord:
    injected = (
        [InjectedFailure(label=inj.label, severity=inj.severity) for inj in spec.injections]
        if spec.scenario_class in ("single_failure", "multi_failure")
        else []
    )
    gt = GroundTruth(
        injected=injected,
        impact=0.0 if no_effect or not injected else 0.08,
        no_effect=no_effect,
    )
    res = ScenarioResult(
        scenario_id=spec.id,
        statuses=statuses,
        top1=next(iter(statuses.keys()), None),
        runtime_s=0.05,
        analysis_hash=f"h_{spec.id}",
        control_statuses=control_statuses or {},
    )
    return BenchmarkRecord(spec=spec, ground_truth=gt, result=res)


def _scenarios_from_variants(
    *,
    dataset: str,
    seeds: list[int],
    variants: list[dict[str, Any]],
    role: str = "dev",
    model: str = "random_forest",
    params: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    scenarios: list[dict[str, Any]] = []
    for seed in seeds:
        for var in variants:
            scenarios.append(
                {
                    "id": f"{dataset}_{var['id']}_{model}_s{seed}",
                    "dataset": dataset,
                    "model": model,
                    "params": dict(params or {}),
                    "scenario_class": var["scenario_class"],
                    "injections": var["injections"],
                    "seed": seed,
                    "role": role,
                }
            )
    return scenarios


def _dev_toy_grid() -> dict[str, Any]:
    variants = [
        {"id": "clean_control", "scenario_class": "clean_control", "injections": []},
        {
            "id": "distractor_mild",
            "scenario_class": "distractor",
            "injections": [{"label": "distractor:missing", "severity": "S1"}],
        },
        {
            "id": "hard_neg_imbalance",
            "scenario_class": "hard_negative",
            "injections": [{"label": "overfitting", "severity": "S1"}],
        },
        {
            "id": "overfitting_S2",
            "scenario_class": "single_failure",
            "injections": [{"label": "overfitting", "severity": "S2"}],
        },
        {
            "id": "imbalance_S2",
            "scenario_class": "single_failure",
            "injections": [{"label": "imbalance", "severity": "S2"}],
        },
        {
            "id": "leak_proxy_S2",
            "scenario_class": "single_failure",
            "injections": [{"label": "leakage:target_proxy", "severity": "S2"}],
        },
        {
            "id": "subgroup_S2",
            "scenario_class": "single_failure",
            "injections": [{"label": "subgroup", "severity": "S2"}],
        },
        {
            "id": "shift_S2",
            "scenario_class": "single_failure",
            "injections": [{"label": "shift", "severity": "S2"}],
        },
    ]
    return {
        "name": "toy_dev_tune",
        "scenarios": _scenarios_from_variants(
            dataset="synthetic_easy",
            seeds=[42, 43],
            variants=variants,
            params={"n_estimators": 10},
        ),
    }


def _dev_tuning_cfg(tmp_path: Path, *, threshold_s: float = 300.0) -> Path:
    cfg = {
        "schema_version": "1.0",
        "dev_seed_index": 0,
        "dry_run_probe_count": 5,
        "confirm_runtime_threshold_s": threshold_s,
        "max_strict_unadjusted_fpr": 0.05,
        "stages": [
            {
                "name": "delta_min",
                "param": "delta_min",
                "alias": "delta_min",
                "scope": "global",
                "values": [0.01, 0.02, 0.03],
                "hypotheses": ["overfitting", "imbalance", "subgroup", "shift"],
            },
            {
                "name": "overfitting_gap",
                "param": "gap",
                "alias": "gap",
                "scope": "trigger",
                "values": [0.08, 0.10, 0.12],
                "hypotheses": ["overfitting"],
            },
            {
                "name": "imbalance_minority_share",
                "param": "minority_share",
                "alias": "minority_share",
                "scope": "trigger",
                "values": [0.15, 0.20, 0.25],
                "hypotheses": ["imbalance"],
            },
            {
                "name": "leakage_target_proxy_sf_auc",
                "param": "sf_auc",
                "alias": "sf_auc",
                "scope": "trigger",
                "values": [0.85, 0.90, 0.95],
                "hypotheses": ["leakage:target_proxy"],
            },
            {
                "name": "subgroup_slice_gap",
                "param": "slice_gap",
                "alias": "slice_gap",
                "scope": "trigger",
                "values": [0.04, 0.05, 0.07],
                "hypotheses": ["subgroup"],
            },
            {
                "name": "shift_domain_auc",
                "param": "drift_auc_min",
                "alias": "domain_auc",
                "scope": "trigger",
                "values": [0.55, 0.60, 0.65],
                "hypotheses": ["shift"],
            },
        ],
    }
    cfg_path = tmp_path / "tuning.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return cfg_path


def test_tuning_refuses_heldout_grid_dataset_and_seed(tmp_path: Path) -> None:
    """Group 1: Tuning rejects held-out role, held-out dataset, and Seed Set A/B/C seeds."""
    # 1. Explicit heldout grid -> refused (either role='heldout' or held-out dataset)
    with pytest.raises(ValueError, match="held-out|role="):
        run_tuning(grid="heldout", out_dir=tmp_path / "h1", yes=True)

    # 2. Custom grid using held-out role
    g_role = _write_grid(
        tmp_path / "g_role.json",
        {
            "name": "bad_role",
            "scenarios": [
                {
                    "id": "bad_role_s42",
                    "dataset": "synthetic_easy",
                    "model": "random_forest",
                    "params": {},
                    "scenario_class": "clean_control",
                    "injections": [],
                    "seed": 42,
                    "role": "heldout",
                }
            ],
        },
    )
    with pytest.raises(ValueError, match="held-out|non-dev"):
        run_tuning(grid=g_role, out_dir=tmp_path / "h2", yes=True)

    # 3. Dev role scenario using reserved Seed Set A seed (100)
    g_seed = _write_grid(
        tmp_path / "g_seed.json",
        {
            "name": "bad_seed",
            "scenarios": [
                {
                    "id": "bad_seed_s100",
                    "dataset": "synthetic_easy",
                    "model": "random_forest",
                    "params": {},
                    "scenario_class": "clean_control",
                    "injections": [],
                    "seed": 100,
                    "role": "dev",
                }
            ],
        },
    )
    with pytest.raises(ValueError, match="reserved for held-out"):
        run_tuning(grid=g_seed, out_dir=tmp_path / "h3", yes=True)


def test_tuning_coordinate_order_objective_fpr_tiebreak_and_first_seed(tmp_path: Path) -> None:
    """Group 1: Coordinate-wise order, delta fixed after stage 1, FPR<=5%, tiebreak, first seed."""
    grid_path = _write_grid(tmp_path / "grid.json", _dev_toy_grid())
    cfg_path = _dev_tuning_cfg(tmp_path)

    seen_seeds: set[int] = set()
    param_history: list[tuple[float, float, float, float, float, float]] = []
    seen_hypotheses_per_call: list[list[str]] = []

    def fake_eval(
        spec: ScenarioSpec,
        thresholds: Thresholds,
        hypotheses: Sequence[str],
        cache: dict[tuple[str, str, int, str], dict[str, str]],
    ) -> BenchmarkRecord:
        seen_seeds.add(spec.seed)
        seen_hypotheses_per_call.append(list(hypotheses))
        param_history.append(
            (
                thresholds.delta_min,
                thresholds.gap,
                thresholds.minority_share,
                thresholds.sf_auc,
                thresholds.slice_gap,
                thresholds.drift_auc_min,
            )
        )
        statuses: dict[str, str] = {}
        ctrl_statuses: dict[str, str] = {}

        # Stage-specific signal cleanly separating strict vs lenient and unadjusted vs adjusted FPR
        if "overfitting" in hypotheses and "imbalance" in hypotheses:
            # Stage 1: delta_min=0.01 violates strict FPR on distractor EVEN WITH control flag
            # (proves unadjusted strict FPR is enforced, not adjusted FPR!)
            # delta_min=0.02 and 0.03 tie on strict F1=1.0 -> default 0.02 must win by tie-break!
            if spec.scenario_class == "distractor" and thresholds.delta_min == 0.01:
                statuses["overfitting"] = "supported"
                ctrl_statuses["overfitting"] = "supported"
            elif "_overfitting_S2_" in spec.id and spec.scenario_class == "single_failure":
                statuses["overfitting"] = "supported"
            elif "_imbalance_S2_" in spec.id:
                statuses["imbalance"] = "supported"
            elif "_subgroup_S2_" in spec.id:
                statuses["subgroup"] = "supported"
            elif "_shift_S2_" in spec.id:
                statuses["shift"] = "supported"
        elif hypotheses == ["overfitting"]:
            # Test lenient vs strict: gap=0.08 gets weakly_supported (strict=0, lenient=1),
            # gap=0.12 gets supported -> gap=0.12 must win strict F1 even though lenient F1 ties!
            if "_overfitting_S2_" in spec.id:
                if thresholds.gap == 0.08:
                    statuses["overfitting"] = "weakly_supported"
                elif thresholds.gap == 0.12:
                    statuses["overfitting"] = "supported"
                else:
                    statuses["overfitting"] = "not_triggered"
        elif hypotheses == ["imbalance"] and "_imbalance_S2_" in spec.id:
            # minority_share=0.20 and 0.25 tie -> default 0.20 (0 changed) beats 0.25 (tie-break)
            statuses["imbalance"] = (
                "supported" if thresholds.minority_share >= 0.20 else "not_triggered"
            )
        elif hypotheses == ["leakage:target_proxy"] and "_leak_proxy_S2_" in spec.id:
            # All 3 tie at 1.0 except 0.95 -> wait: 0.85 and 0.90 tie at 1.0 -> default 0.90 wins
            statuses["leakage:target_proxy"] = (
                "supported" if thresholds.sf_auc <= 0.90 else "not_triggered"
            )
        elif hypotheses == ["subgroup"] and "_subgroup_S2_" in spec.id:
            # 0.04 and 0.07 tie at 1.0 (0.05 fails) -> 0.04 (20% rel change) vs 0.07 (40%)
            statuses["subgroup"] = "supported" if thresholds.slice_gap != 0.05 else "rejected"
        elif hypotheses == ["shift"] and "_shift_S2_" in spec.id:
            statuses["shift"] = "supported" if thresholds.drift_auc_min == 0.55 else "not_triggered"

        # Leave leak_proxy/others undefined during non-matching stages so macro F1 excludes None
        return _make_record(spec, statuses=statuses, control_statuses=ctrl_statuses)

    out_dir = tmp_path / "tune_out"
    report = run_tuning(
        grid=grid_path,
        out_dir=out_dir,
        tuning_config_path=cfg_path,
        yes=True,
        scenario_eval_fn=fake_eval,
    )
    assert isinstance(report, TuningReport)
    assert report.feasible is True

    # Only first dev seed used (42), never seed 43
    assert seen_seeds == {42}
    assert report.dev_seed == 42
    assert report.n_tuning_scenarios == 8

    # Coordinate-wise order preserved and delta_min fixed at 0.02 after stage 1
    assert [s.param for s in report.stages] == [
        "delta_min",
        "gap",
        "minority_share",
        "sf_auc",
        "slice_gap",
        "drift_auc_min",
    ]
    assert report.stages[0].selected_value == pytest.approx(0.02)
    assert report.best_thresholds["delta_min"] == pytest.approx(0.02)
    # After stage 1 (3 candidates * 8 scenarios = 24 calls), delta_min stays at 0.02
    assert all(p[0] == pytest.approx(0.02) for p in param_history[24:])

    # Strict F1 over lenient, default tie-break, smallest rel change tie-break
    assert report.best_thresholds["gap"] == pytest.approx(0.12)
    assert report.best_thresholds["minority_share"] == pytest.approx(0.20)
    assert report.best_thresholds["sf_auc"] == pytest.approx(0.90)
    assert report.best_thresholds["slice_gap"] == pytest.approx(0.04)
    assert report.best_thresholds["drift_auc_min"] == pytest.approx(0.55)

    # Outputs exist cleanly
    assert (out_dir / "candidates.jsonl").is_file()
    assert (out_dir / "tuning_report.json").is_file()
    assert (out_dir / "tuning_report.md").is_file()
    lines = (out_dir / "candidates.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 18  # 6 stages * 3 candidates
    # Check lenient reported on gap stage without distorting strict selection
    gap_cands = report.stages[1].candidates
    c_08 = next(c for c in gap_cands if c.value == pytest.approx(0.08))
    assert c_08.macro_lenient_f1 is not None and c_08.macro_lenient_f1 > 0.9
    assert c_08.macro_strict_f1 is None


def test_tuning_infeasible_writes_report_and_raises(tmp_path: Path) -> None:
    """Group 1: When strict per-label FPR > 5% for every candidate, raise TuningInfeasible."""
    grid_path = _write_grid(tmp_path / "grid.json", _dev_toy_grid())
    cfg_path = _dev_tuning_cfg(tmp_path)

    def always_fp_eval(
        spec: ScenarioSpec,
        thresholds: Thresholds,
        hypotheses: Sequence[str],
        cache: dict[tuple[str, str, int, str], dict[str, str]],
    ) -> BenchmarkRecord:
        statuses = {"overfitting": "supported"} if spec.scenario_class == "clean_control" else {}
        return _make_record(spec, statuses=statuses)

    out_dir = tmp_path / "infeasible_out"
    with pytest.raises(TuningInfeasible, match="no candidate achieved"):
        run_tuning(
            grid=grid_path,
            out_dir=out_dir,
            tuning_config_path=cfg_path,
            yes=True,
            scenario_eval_fn=always_fp_eval,
        )

    assert (out_dir / "candidates.jsonl").is_file()
    report_path = out_dir / "tuning_report.json"
    assert report_path.is_file()
    saved = TuningReport.model_validate_json(report_path.read_text(encoding="utf-8"))
    assert saved.feasible is False
    assert (out_dir / "tuning_report.md").is_file()


def test_tuning_real_isolated_diagnose_and_dry_run_probe(tmp_path: Path) -> None:
    """Group 2: Real isolated diagnose(), determinism, delta_min sensitivity, and --dry-run."""
    mini_variants = [
        {"id": "clean_control", "scenario_class": "clean_control", "injections": []},
        {
            "id": "overfitting_S2",
            "scenario_class": "single_failure",
            "injections": [{"label": "overfitting", "severity": "S2"}],
        },
        {
            "id": "imbalance_S2",
            "scenario_class": "single_failure",
            "injections": [{"label": "imbalance", "severity": "S2"}],
        },
        {
            "id": "leak_proxy_S2",
            "scenario_class": "single_failure",
            "injections": [{"label": "leakage:target_proxy", "severity": "S2"}],
        },
        {
            "id": "subgroup_S2",
            "scenario_class": "single_failure",
            "injections": [{"label": "subgroup", "severity": "S2"}],
        },
    ]
    mini_real_grid = {
        "name": "real_iso_mini",
        "scenarios": _scenarios_from_variants(
            dataset="synthetic_easy",
            seeds=[42],
            variants=mini_variants,
            params={"n_estimators": 10, "max_depth": 4},
        ),
    }
    grid_path = _write_grid(tmp_path / "mini_real.json", mini_real_grid)
    small_cfg = {
        "schema_version": "1.0",
        "dev_seed_index": 0,
        "dry_run_probe_count": 5,
        "confirm_runtime_threshold_s": 0.0001,
        "max_strict_unadjusted_fpr": 0.05,
        "stages": [
            {
                "name": "delta_min",
                "param": "delta_min",
                "alias": "delta_min",
                "scope": "global",
                "values": [0.01, 0.03],
                "hypotheses": ["overfitting"],
            },
            {
                "name": "leakage_target_proxy_sf_auc",
                "param": "sf_auc",
                "alias": "sf_auc",
                "scope": "trigger",
                "values": [0.90],
                "hypotheses": ["leakage:target_proxy"],
            },
        ],
    }
    cfg_path = tmp_path / "small_tune.json"
    cfg_path.write_text(json.dumps(small_cfg, indent=2), encoding="utf-8")

    # 1. Dry run returns probe estimate without creating output tuning files
    dry_out = tmp_path / "dry_out"
    summary = run_tuning(
        grid=grid_path,
        out_dir=dry_out,
        tuning_config_path=cfg_path,
        dry_run=True,
    )
    assert isinstance(summary, TuningDryRunSummary)
    assert summary.probe_count == 5
    assert summary.evaluation_count == 2 * 1 * 5 + 1 * 1 * 5
    assert summary.requires_yes is True
    assert not (dry_out / "tuning_report.json").exists()

    # 2. Without --yes when estimated > threshold -> TuningConfirmationRequired
    with pytest.raises(TuningConfirmationRequired):
        run_tuning(
            grid=grid_path,
            out_dir=tmp_path / "no_yes",
            tuning_config_path=cfg_path,
            dry_run=False,
            yes=False,
        )

    # 3. With --yes runs deterministic isolated diagnose(hypotheses=[H]) twice
    r1 = run_tuning(
        grid=grid_path, out_dir=tmp_path / "run1", tuning_config_path=cfg_path, yes=True
    )
    r2 = run_tuning(
        grid=grid_path, out_dir=tmp_path / "run2", tuning_config_path=cfg_path, yes=True
    )
    assert isinstance(r1, TuningReport) and isinstance(r2, TuningReport)
    assert r1.best_thresholds == r2.best_thresholds
    assert len(r1.report_hash) == 64 and len(r2.report_hash) == 64
    assert [c.model_dump(exclude={"runtime_s"}) for s in r1.stages for c in s.candidates] == [
        c.model_dump(exclude={"runtime_s"}) for s in r2.stages for c in s.candidates
    ]
    # Prove only isolated hypotheses ran per candidate stage
    assert r1.stages[0].candidates[0].hypotheses == ["overfitting"]
    assert r1.stages[1].candidates[0].hypotheses == ["leakage:target_proxy"]


def test_tuning_invariant_caching_never_reuses_diagnose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Invariant load/injection/oracle run once per scenario while diagnose runs per candidate."""
    import modelroot_bench.tune as tune_mod

    variants = [
        {"id": "clean_control", "scenario_class": "clean_control", "injections": []},
        {
            "id": "leak_proxy_S2",
            "scenario_class": "single_failure",
            "injections": [{"label": "leakage:target_proxy", "severity": "S2"}],
        },
    ]
    grid_path = _write_grid(
        tmp_path / "cache_grid.json",
        {
            "name": "cache_check",
            "scenarios": _scenarios_from_variants(
                dataset="synthetic_easy",
                seeds=[42],
                variants=variants,
                params={"n_estimators": 8, "max_depth": 4},
            ),
        },
    )
    cfg_path = tmp_path / "cache_cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "dev_seed_index": 0,
                "dry_run_probe_count": 2,
                "confirm_runtime_threshold_s": 300.0,
                "max_strict_unadjusted_fpr": 0.05,
                "stages": [
                    {
                        "name": "delta_min",
                        "param": "delta_min",
                        "alias": "delta_min",
                        "scope": "global",
                        "values": [0.01, 0.02],
                        "hypotheses": ["overfitting"],
                    },
                    {
                        "name": "sf_auc",
                        "param": "sf_auc",
                        "alias": "sf_auc",
                        "scope": "trigger",
                        "values": [0.85, 0.90],
                        "hypotheses": ["leakage:target_proxy"],
                    },
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    oracle_calls = 0
    real_oracle = tune_mod.oracle_impact

    def spy_oracle(*args: Any, **kwargs: Any) -> tuple[float, bool]:
        nonlocal oracle_calls
        oracle_calls += 1
        return real_oracle(*args, **kwargs)

    diagnose_calls = 0
    real_diagnose = tune_mod.diagnose

    def spy_diagnose(*args: Any, **kwargs: Any) -> Any:
        nonlocal diagnose_calls
        diagnose_calls += 1
        return real_diagnose(*args, **kwargs)

    monkeypatch.setattr(tune_mod, "oracle_impact", spy_oracle)
    monkeypatch.setattr(tune_mod, "diagnose", spy_diagnose)

    report = run_tuning(
        grid=grid_path,
        out_dir=tmp_path / "out",
        tuning_config_path=cfg_path,
        yes=True,
        workers=1,
    )
    assert isinstance(report, TuningReport)
    # 2 scenarios across 4 candidate sweeps -> oracle called only twice (once per scenario)!
    assert oracle_calls == 2
    # 4 candidate sweeps * 2 scenarios (clean_control + 1 non-control cached per candidate = 2)
    assert diagnose_calls == 4 * 2


def test_tuning_checkpoint_resume_and_corrupt_tail_recovery(tmp_path: Path) -> None:
    """Interrupted tuning resumes from checkpoint without re-running completed scenarios."""
    grid_path = _write_grid(tmp_path / "grid.json", _dev_toy_grid())
    cfg_path = tmp_path / "resume_cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "dev_seed_index": 0,
                "dry_run_probe_count": 5,
                "confirm_runtime_threshold_s": 300.0,
                "max_strict_unadjusted_fpr": 0.05,
                "stages": [
                    {
                        "name": "delta_min",
                        "param": "delta_min",
                        "alias": "delta_min",
                        "scope": "global",
                        "values": [0.02, 0.03],
                        "hypotheses": ["overfitting"],
                    },
                    {
                        "name": "gap",
                        "param": "gap",
                        "alias": "gap",
                        "scope": "trigger",
                        "values": [0.10, 0.12],
                        "hypotheses": ["overfitting"],
                    },
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    def _eval(
        spec: ScenarioSpec,
        thresholds: Thresholds,
        hypotheses: Sequence[str],
        cache: dict[tuple[str, str, int, str], dict[str, str]],
    ) -> BenchmarkRecord:
        statuses: dict[str, str] = {}
        if "_overfitting_S2_" in spec.id and (
            (thresholds.delta_min <= 0.02 and thresholds.gap >= 0.12)
            or thresholds.delta_min == 0.02
        ):
            statuses["overfitting"] = "supported"
        return _make_record(spec, statuses=statuses)

    # Uninterrupted reference run (4 candidate sweeps * 8 scenarios = 32 calls)
    ref_out = tmp_path / "ref_out"
    ref_report = run_tuning(
        grid=grid_path,
        out_dir=ref_out,
        tuning_config_path=cfg_path,
        yes=True,
        scenario_eval_fn=_eval,
    )
    assert isinstance(ref_report, TuningReport)

    # Run 1: crash partway through Stage 2 candidate 1 (after 18 scenario calls)
    resume_out = tmp_path / "resume_out"
    call_count_1 = 0

    def crashing_eval(
        spec: ScenarioSpec,
        thresholds: Thresholds,
        hypotheses: Sequence[str],
        cache: dict[tuple[str, str, int, str], dict[str, str]],
    ) -> BenchmarkRecord:
        nonlocal call_count_1
        call_count_1 += 1
        if call_count_1 > 18:
            raise RuntimeError("Simulated mid-tuning interruption")
        return _eval(spec, thresholds, hypotheses, cache)

    with pytest.raises(RuntimeError, match="Simulated mid-tuning interruption"):
        run_tuning(
            grid=grid_path,
            out_dir=resume_out,
            tuning_config_path=cfg_path,
            yes=True,
            scenario_eval_fn=crashing_eval,
        )

    ckpt_path = resume_out / "tuning_checkpoint.jsonl"
    assert ckpt_path.is_file()
    assert len(ckpt_path.read_text(encoding="utf-8").splitlines()) == 18

    # Append a truncated trailing incomplete line (simulating power-loss mid-write)
    with ckpt_path.open("a", encoding="utf-8") as f:
        f.write('{"schema_version":"1.0","stage":"gap","truncated')

    # Run 2: resume cleanly executes only remaining 32 - 18 = 14 scenarios
    call_count_2 = 0

    def resuming_eval(
        spec: ScenarioSpec,
        thresholds: Thresholds,
        hypotheses: Sequence[str],
        cache: dict[tuple[str, str, int, str], dict[str, str]],
    ) -> BenchmarkRecord:
        nonlocal call_count_2
        call_count_2 += 1
        return _eval(spec, thresholds, hypotheses, cache)

    resumed_report = run_tuning(
        grid=grid_path,
        out_dir=resume_out,
        tuning_config_path=cfg_path,
        yes=True,
        scenario_eval_fn=resuming_eval,
    )
    assert isinstance(resumed_report, TuningReport)
    assert call_count_2 == 32 - 18
    assert resumed_report.best_thresholds == ref_report.best_thresholds
    assert [
        c.model_dump(exclude={"runtime_s"}) for s in resumed_report.stages for c in s.candidates
    ] == [c.model_dump(exclude={"runtime_s"}) for s in ref_report.stages for c in s.candidates]

    # Mismatched configuration in existing checkpoint directory refuses cleanly
    bad_cfg_path = tmp_path / "other_cfg.json"
    other_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    other_cfg["stages"][0]["values"] = [0.01, 0.02]
    bad_cfg_path.write_text(json.dumps(other_cfg, indent=2), encoding="utf-8")
    with pytest.raises(TuningError, match="does not match"):
        run_tuning(
            grid=grid_path,
            out_dir=resume_out,
            tuning_config_path=bad_cfg_path,
            yes=True,
            scenario_eval_fn=resuming_eval,
        )


def test_representative_five_scenario_probe_selection() -> None:
    """Dry-run probe selects both dev datasets, all three model families, and diverse types."""
    # Metadata-only inspection of full.json dev slice (no datasets loaded, held-out filtered out)
    full_cfg = load_grid_config("full")
    dev42_specs = [sp for sp in build_grid(full_cfg) if sp.role == "dev" and sp.seed == 42]
    assert len(dev42_specs) == 144

    probe = _select_representative_probe_specs(dev42_specs, 5)
    assert len(probe) == 5
    assert {sp.dataset for sp in probe} == {"default_credit", "magic_gamma"}
    assert {
        str(sp.model_spec["algorithm"])
        if isinstance(sp.model_spec, dict)
        else sp.model_spec.algorithm.value
        for sp in probe
    } == {"decision_tree", "random_forest", "logistic_regression"}
    assert len({sp.scenario_class for sp in probe}) >= 4
    assert "clean_control" in {sp.scenario_class for sp in probe}


def _parallel_toy_eval(
    spec: ScenarioSpec,
    thresholds: Thresholds,
    hypotheses: Sequence[str],
    cache: dict[tuple[str, str, int, str], dict[str, str]],
) -> BenchmarkRecord:
    statuses: dict[str, str] = {}
    if (
        "_overfitting_S2_" in spec.id
        and thresholds.delta_min <= 0.02
        and (thresholds.gap >= 0.12 or thresholds.delta_min == 0.02)
    ):
        statuses["overfitting"] = "supported"
    return _make_record(spec, statuses=statuses)


def _parallel_crash_on_second_eval(
    spec: ScenarioSpec,
    thresholds: Thresholds,
    hypotheses: Sequence[str],
    cache: dict[tuple[str, str, int, str], dict[str, str]],
) -> BenchmarkRecord:
    # Deterministically fail only on Stage 2 (gap == 0.12) for one scenario
    if thresholds.gap == pytest.approx(0.12) and "_overfitting_S2_" in spec.id:
        raise RuntimeError("Worker crash injected on Stage 2")
    return _parallel_toy_eval(spec, thresholds, hypotheses, cache)


def _parallel_slow_eval(
    spec: ScenarioSpec,
    thresholds: Thresholds,
    hypotheses: Sequence[str],
    cache: dict[tuple[str, str, int, str], dict[str, str]],
) -> BenchmarkRecord:
    time.sleep(1.5)
    return _make_record(spec, statuses={})


def _parallel_error_status_eval(
    spec: ScenarioSpec,
    thresholds: Thresholds,
    hypotheses: Sequence[str],
    cache: dict[tuple[str, str, int, str], dict[str, str]],
) -> BenchmarkRecord:
    return BenchmarkRecord(
        spec=spec,
        ground_truth=GroundTruth(injected=[], impact=0.0, no_effect=True),
        result=ScenarioResult(
            scenario_id=spec.id,
            statuses={},
            status="error",
            error="simulated worker error status",
            runtime_s=0.01,
        ),
    )


def _parallel_env_probe_eval(
    spec: ScenarioSpec,
    thresholds: Thresholds,
    hypotheses: Sequence[str],
    cache: dict[tuple[str, str, int, str], dict[str, str]],
) -> BenchmarkRecord:
    if spec.scenario_class == "clean_control" and (
        os.environ.get("OMP_NUM_THREADS") != "1"
        or os.environ.get("MKL_NUM_THREADS") != "1"
        or os.environ.get("OPENBLAS_NUM_THREADS") != "1"
    ):
        raise RuntimeError("Expected BLAS/OMP thread env vars pinned to '1' in worker")
    return _parallel_toy_eval(spec, thresholds, hypotheses, cache)


def test_tuning_workers_1_vs_2_parity_checkpoint_and_thread_pinning(tmp_path: Path) -> None:
    """workers=1 and workers=2 produce identical scores, thresholds, and resumed checkpoints."""
    grid_path = _write_grid(tmp_path / "grid.json", _dev_toy_grid())
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "dev_seed_index": 0,
                "dry_run_probe_count": 5,
                "confirm_runtime_threshold_s": 300.0,
                "max_strict_unadjusted_fpr": 0.05,
                "stages": [
                    {
                        "name": "delta_min",
                        "param": "delta_min",
                        "alias": "delta_min",
                        "scope": "global",
                        "values": [0.02, 0.03],
                        "hypotheses": ["overfitting"],
                    },
                    {
                        "name": "gap",
                        "param": "gap",
                        "alias": "gap",
                        "scope": "trigger",
                        "values": [0.10, 0.12],
                        "hypotheses": ["overfitting"],
                    },
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    rep_w1 = run_tuning(
        grid=grid_path,
        out_dir=tmp_path / "w1_out",
        tuning_config_path=cfg_path,
        yes=True,
        workers=1,
        scenario_eval_fn=_parallel_toy_eval,
    )
    rep_w2 = run_tuning(
        grid=grid_path,
        out_dir=tmp_path / "w2_out",
        tuning_config_path=cfg_path,
        yes=True,
        workers=2,
        scenario_eval_fn=_parallel_env_probe_eval,
    )
    assert isinstance(rep_w1, TuningReport) and isinstance(rep_w2, TuningReport)
    assert rep_w1.best_thresholds == rep_w2.best_thresholds
    assert [c.model_dump(exclude={"runtime_s"}) for s in rep_w1.stages for c in s.candidates] == [
        c.model_dump(exclude={"runtime_s"}) for s in rep_w2.stages for c in s.candidates
    ]

    # Interrupted workers=2 run crashes in Stage 2, preserves Stage 1 checkpoint, then resumes
    par_resume_dir = tmp_path / "par_resume"
    with pytest.raises(TuningError, match="Worker crash injected"):
        run_tuning(
            grid=grid_path,
            out_dir=par_resume_dir,
            tuning_config_path=cfg_path,
            yes=True,
            workers=2,
            scenario_eval_fn=_parallel_crash_on_second_eval,
        )
    ckpt_lines = (
        (par_resume_dir / "tuning_checkpoint.jsonl").read_text(encoding="utf-8").splitlines()
    )
    assert len(ckpt_lines) >= 16  # Stage 1 (16) preserved cleanly before Stage 2 crash

    resumed_w2 = run_tuning(
        grid=grid_path,
        out_dir=par_resume_dir,
        tuning_config_path=cfg_path,
        yes=True,
        workers=2,
        scenario_eval_fn=_parallel_toy_eval,
    )
    assert isinstance(resumed_w2, TuningReport)
    assert resumed_w2.best_thresholds == rep_w1.best_thresholds
    assert [
        c.model_dump(exclude={"runtime_s"}) for s in resumed_w2.stages for c in s.candidates
    ] == [c.model_dump(exclude={"runtime_s"}) for s in rep_w1.stages for c in s.candidates]


def test_tuning_real_diagnose_workers_1_vs_2_parity(tmp_path: Path) -> None:
    """Real isolated diagnose() yields identical candidate metrics for workers=1 and workers=2."""
    mini_variants = [
        {"id": "clean_control", "scenario_class": "clean_control", "injections": []},
        {
            "id": "overfitting_S2",
            "scenario_class": "single_failure",
            "injections": [{"label": "overfitting", "severity": "S2"}],
        },
        {
            "id": "leak_proxy_S2",
            "scenario_class": "single_failure",
            "injections": [{"label": "leakage:target_proxy", "severity": "S2"}],
        },
    ]
    grid_path = _write_grid(
        tmp_path / "real_par_grid.json",
        {
            "name": "real_par",
            "scenarios": _scenarios_from_variants(
                dataset="synthetic_easy",
                seeds=[42],
                variants=mini_variants,
                params={"n_estimators": 8, "max_depth": 4},
            ),
        },
    )
    cfg_path = tmp_path / "real_par_cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "dev_seed_index": 0,
                "dry_run_probe_count": 3,
                "confirm_runtime_threshold_s": 300.0,
                "max_strict_unadjusted_fpr": 0.05,
                "stages": [
                    {
                        "name": "delta_min",
                        "param": "delta_min",
                        "alias": "delta_min",
                        "scope": "global",
                        "values": [0.02],
                        "hypotheses": ["leakage:target_proxy"],
                    }
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    r_serial = run_tuning(
        grid=grid_path,
        out_dir=tmp_path / "serial_out",
        tuning_config_path=cfg_path,
        yes=True,
        workers=1,
    )
    r_parallel = run_tuning(
        grid=grid_path,
        out_dir=tmp_path / "parallel_out",
        tuning_config_path=cfg_path,
        yes=True,
        workers=2,
    )
    assert isinstance(r_serial, TuningReport) and isinstance(r_parallel, TuningReport)
    assert r_serial.best_thresholds == r_parallel.best_thresholds
    assert [c.model_dump(exclude={"runtime_s"}) for s in r_serial.stages for c in s.candidates] == [
        c.model_dump(exclude={"runtime_s"}) for s in r_parallel.stages for c in s.candidates
    ]


def _parallel_moderate_eval(
    spec: ScenarioSpec,
    thresholds: Thresholds,
    hypotheses: Sequence[str],
    cache: dict[tuple[str, str, int, str], dict[str, str]],
) -> BenchmarkRecord:
    time.sleep(0.30)
    return _parallel_toy_eval(spec, thresholds, hypotheses, cache)


def test_tuning_worker_timeout_error_and_dry_run_workers(tmp_path: Path) -> None:
    """Worker timeout/error raise TuningError cleanly; dry-run scales by workers."""
    grid_path = _write_grid(tmp_path / "grid.json", _dev_toy_grid())
    cfg_path = _dev_tuning_cfg(tmp_path)

    # 1. Timeout fails loudly with TuningError and does not write fake negative checkpoint
    with pytest.raises(TuningError, match="timed out"):
        run_tuning(
            grid=grid_path,
            out_dir=tmp_path / "timeout_out",
            tuning_config_path=cfg_path,
            yes=True,
            workers=2,
            timeout_s=0.25,
            scenario_eval_fn=_parallel_slow_eval,
        )
    assert not (tmp_path / "timeout_out" / "tuning_report.json").exists()

    # 2. Returned status='error' fails loudly with TuningError
    with pytest.raises(TuningError, match="failed with status='error'"):
        run_tuning(
            grid=grid_path,
            out_dir=tmp_path / "err_out",
            tuning_config_path=cfg_path,
            yes=True,
            workers=2,
            scenario_eval_fn=_parallel_error_status_eval,
        )
    assert not (tmp_path / "err_out" / "tuning_checkpoint.jsonl").exists()

    # 3. Dry-run estimate accounts for requested worker count
    d_w1 = run_tuning(
        grid=grid_path,
        out_dir=tmp_path / "dry1",
        tuning_config_path=cfg_path,
        dry_run=True,
        workers=1,
        scenario_eval_fn=_parallel_toy_eval,
    )
    d_w2 = run_tuning(
        grid=grid_path,
        out_dir=tmp_path / "dry2",
        tuning_config_path=cfg_path,
        dry_run=True,
        workers=2,
        scenario_eval_fn=_parallel_toy_eval,
    )
    assert isinstance(d_w1, TuningDryRunSummary) and isinstance(d_w2, TuningDryRunSummary)
    assert d_w1.workers == 1 and d_w2.workers == 2
    assert d_w2.estimated_runtime_s < d_w1.estimated_runtime_s


def test_tuning_queued_scenarios_do_not_consume_execution_timeout(tmp_path: Path) -> None:
    """Sliding-window scheduling starts timeout per active worker slot, not batch queue time."""
    grid_path = _write_grid(tmp_path / "grid.json", _dev_toy_grid())
    cfg_path = tmp_path / "single_cand_cfg.json"
    cfg_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "dev_seed_index": 0,
                "dry_run_probe_count": 2,
                "confirm_runtime_threshold_s": 300.0,
                "max_strict_unadjusted_fpr": 0.05,
                "stages": [
                    {
                        "name": "delta_min",
                        "param": "delta_min",
                        "alias": "delta_min",
                        "scope": "global",
                        "values": [0.02],
                        "hypotheses": ["overfitting"],
                    }
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 7 non-control scenarios across 2 workers at 0.30s each take 4 waves (>= 1.20s total),
    # intentionally exceeding timeout_s=0.80s as a batch while each task finishes in ~0.30s.
    t0 = time.monotonic()
    report = run_tuning(
        grid=grid_path,
        out_dir=tmp_path / "window_out",
        tuning_config_path=cfg_path,
        yes=True,
        workers=2,
        timeout_s=0.80,
        scenario_eval_fn=_parallel_moderate_eval,
    )
    elapsed_s = time.monotonic() - t0
    assert isinstance(report, TuningReport)
    assert elapsed_s > 0.80
    ckpt_lines = (
        (tmp_path / "window_out" / "tuning_checkpoint.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert len(ckpt_lines) == 8
