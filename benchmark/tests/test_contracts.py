"""Tests for benchmark data contracts (M12)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from modelroot_bench.scenario import (
    BenchmarkRecord,
    GroundTruth,
    InjectedFailure,
    InjectionSpec,
    ScenarioResult,
    ScenarioSpec,
)


def test_scenario_spec_valid() -> None:
    spec = ScenarioSpec(
        id="syn_cc_rf_0",
        dataset="synthetic_easy",
        model_spec={"algorithm": "random_forest", "params": {}},
        scenario_class="clean_control",
        injections=[],
        seed=42,
        role="dev",
    )
    assert spec.id == "syn_cc_rf_0"
    assert spec.scenario_class == "clean_control"
    assert spec.seed == 42


def test_scenario_spec_forbids_extra_fields() -> None:
    with pytest.raises(ValidationError):
        ScenarioSpec(
            id="bad_spec",
            dataset="synthetic_easy",
            model_spec={"algorithm": "random_forest", "params": {}},
            scenario_class="clean_control",
            seed=0,
            unknown_field=123,  # type: ignore[call-arg]
        )


def test_ground_truth_contract() -> None:
    gt = GroundTruth(
        injected=[InjectedFailure(label="overfitting", severity="S2")],
        distractors=["label_noise"],
        impact=0.08,
        no_effect=False,
    )
    assert len(gt.injected) == 1
    assert gt.injected[0].label == "overfitting"
    assert gt.impact == 0.08
    assert not gt.no_effect


def test_scenario_result_contract() -> None:
    res = ScenarioResult(
        scenario_id="syn_of_rf_0",
        statuses={"overfitting": "supported"},
        top1="overfitting",
        runtime_s=1.23,
        analysis_hash="deadbeef" * 8,
        control_statuses={"overfitting": "not_triggered"},
        effects={"overfitting": 0.05},
        ranking=["overfitting"],
    )
    assert res.top1 == "overfitting"
    assert res.statuses["overfitting"] == "supported"
    assert res.effects["overfitting"] == 0.05


def test_benchmark_record_contract() -> None:
    spec = ScenarioSpec(
        id="s1",
        dataset="d1",
        model_spec={"algorithm": "decision_tree", "params": {}},
        scenario_class="single_failure",
        injections=[InjectionSpec(label="overfitting", severity="S1")],
        seed=1,
        role="dev",
    )
    gt = GroundTruth(
        injected=[InjectedFailure(label="overfitting", severity="S1")],
        impact=0.05,
    )
    rec = BenchmarkRecord(spec=spec, ground_truth=gt)
    assert rec.result is None
    dumped = rec.model_dump()
    assert dumped["spec"]["id"] == "s1"
    assert dumped["ground_truth"]["injected"][0]["label"] == "overfitting"


def test_scenario_spec_expected_subtypes_default_and_explicit() -> None:
    s1 = ScenarioSpec(
        id="s_default_1",
        dataset="synthetic_easy",
        model_spec={"algorithm": "random_forest", "params": {}},
        scenario_class="clean_control",
        seed=1,
    )
    s2 = ScenarioSpec(
        id="s_default_2",
        dataset="synthetic_easy",
        model_spec={"algorithm": "random_forest", "params": {}},
        scenario_class="clean_control",
        seed=2,
    )
    assert s1.expected_subtypes == {}
    assert s2.expected_subtypes == {}
    s1.expected_subtypes["imbalance:harm"] = False
    assert s2.expected_subtypes == {}

    s_explicit = ScenarioSpec(
        id="s_explicit",
        dataset="synthetic_easy",
        model_spec={"algorithm": "random_forest", "params": {}},
        scenario_class="multi_failure",
        injections=[
            InjectionSpec(label="subgroup", severity="S2"),
            InjectionSpec(label="overfitting", severity="S2"),
        ],
        expected_subtypes={"subgroup": True},
        seed=3,
    )
    assert s_explicit.expected_subtypes == {"subgroup": True}

    # Existing dict/JSON payloads omitting expected_subtypes still validate
    legacy_payload = {
        "id": "s_legacy",
        "dataset": "synthetic_easy",
        "model_spec": {"algorithm": "random_forest", "params": {}},
        "scenario_class": "single_failure",
        "injections": [{"label": "overfitting", "severity": "S1"}],
        "seed": 4,
        "role": "dev",
    }
    validated = ScenarioSpec.model_validate(legacy_payload)
    assert validated.expected_subtypes == {}


def test_scenario_result_status_and_error_backwards_compatibility() -> None:
    legacy_res = ScenarioResult.model_validate(
        {
            "scenario_id": "s_legacy",
            "statuses": {"overfitting": "supported"},
            "runtime_s": 0.4,
        }
    )
    assert legacy_res.status == "completed"
    assert legacy_res.error is None

    err_res = ScenarioResult(
        scenario_id="s_err",
        status="error",
        error="Scenario timed out after 5.0s",
        runtime_s=5.01,
    )
    assert err_res.status == "error"
    assert err_res.error == "Scenario timed out after 5.0s"
    assert err_res.statuses == {}
