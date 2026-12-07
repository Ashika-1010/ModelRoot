"""Focused Stage 2B.2 regression tests for runner and grid multi-injection integration."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from modelroot.hypotheses.subgroup import SubgroupHypothesis

import modelroot_bench.datasets.registry as ds_reg
import modelroot_bench.inject as inject_mod
import modelroot_bench.runner as runner_mod
from modelroot_bench.datasets.registry import DatasetSpec
from modelroot_bench.grid import build_grid
from modelroot_bench.inject.base import InjectedScenario, Injector
from modelroot_bench.inject.compose import ComposedInjector
from modelroot_bench.scenario import (
    GroundTruth,
    InjectedFailure,
    InjectionSpec,
    ScenarioResult,
    ScenarioSpec,
)


def _register_tiny_dataset(
    monkeypatch: pytest.MonkeyPatch,
    name: str = "tiny_runner_test",
    n: int = 800,
    seed: int = 10,
) -> DatasetSpec:
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=n)
    x1 = rng.normal(size=n)
    y = (x0 + 0.5 * x1 + rng.normal(scale=0.7, size=n) > 0).astype(int)
    df = pd.DataFrame({"f0": x0, "f1": x1, "target": y})
    spec = DatasetSpec(
        name=name,
        load=lambda: df.copy(),
        target="target",
        positive="1",
        role="dev",
        description="Tiny offline dataset for runner compose tests",
    )
    monkeypatch.setitem(ds_reg._DATASETS, name, spec)
    return spec


def _stub_diagnose_pipeline(
    monkeypatch: pytest.MonkeyPatch,
    captured_calls: list[dict[str, Any]] | None = None,
) -> None:
    def _fake_diagnose(
        df: Any,
        target: str,
        positive_class: str,
        model_spec: dict[str, Any],
        seed: int,
        budget_s: int = 120,
        current_df: pd.DataFrame | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Any:
        if captured_calls is not None:
            captured_calls.append(
                {
                    "df": df.copy(),
                    "target": target,
                    "positive_class": positive_class,
                    "model_spec": copy.deepcopy(model_spec),
                    "seed": seed,
                    "current_df": current_df.copy() if current_df is not None else None,
                    "metadata": copy.deepcopy(metadata or {}),
                }
            )
        return SimpleNamespace(hypotheses=[], reproducibility_hash="stub_hash")

    monkeypatch.setattr(runner_mod, "_run_diagnose_pipeline", _fake_diagnose)
    monkeypatch.setattr(
        runner_mod,
        "run_scenario",
        lambda spec, fn: ScenarioResult(
            scenario_id=spec.id,
            statuses={"overfitting": "not_triggered"},
            runtime_s=0.01,
            analysis_hash=str(getattr(fn(spec), "reproducibility_hash", "stub_hash")),
        ),
    )


def test_runner_single_injection_direct_path_seed_and_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single-injection scenarios stay on the direct path with exact seed and output parity."""
    ds_spec = _register_tiny_dataset(monkeypatch, name="tiny_single_parity", n=900, seed=1)
    _stub_diagnose_pipeline(monkeypatch)

    # Spy checks direct seed and ensures ComposedInjector is never invoked
    def _forbid_compose(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ComposedInjector should not be used for single injection")

    monkeypatch.setattr(ComposedInjector, "apply", _forbid_compose)

    spec = ScenarioSpec(
        id="single_of",
        dataset="tiny_single_parity",
        model_spec={"algorithm": "decision_tree", "params": {"max_depth": 4}},
        scenario_class="single_failure",
        injections=[InjectionSpec(label="overfitting", severity="S2")],
        seed=77,
    )
    ctrl_cache: dict[tuple[str, str, int], dict[str, str]] = {}
    rec = runner_mod.execute_scenario(spec, control_cache=ctrl_cache)

    direct = inject_mod.get_injector("overfitting").apply(
        df=ds_spec.load(),
        dataset_spec=ds_spec,
        severity="S2",
        seed=77,
        model_spec={"algorithm": "decision_tree", "params": {"max_depth": 4}},
        params={},
    )
    assert [(f.label, f.severity) for f in rec.ground_truth.injected] == [
        (f.label, f.severity) for f in direct.ground_truth.injected
    ]
    assert rec.ground_truth.expected_subtypes == direct.ground_truth.expected_subtypes

    # Verify exact seed passthrough on a custom direct spy
    seen_seeds: list[int] = []

    class SeedSpyInjector(Injector):
        def apply(
            self,
            df: pd.DataFrame,
            dataset_spec: DatasetSpec,
            severity: str,
            seed: int,
            model_spec: dict[str, Any] | None = None,
            params: dict[str, Any] | None = None,
        ) -> InjectedScenario:
            seen_seeds.append(seed)
            return InjectedScenario(
                df=df.copy(),
                model_spec=model_spec or {},
                ground_truth=GroundTruth(
                    injected=[InjectedFailure(label="overfitting", severity=severity)]
                ),
                clean_df=df.copy(),
            )

    monkeypatch.setitem(inject_mod._INJECTORS, "seed_spy", SeedSpyInjector)
    seed_spec = ScenarioSpec(
        id="seed_spy_scen",
        dataset="tiny_single_parity",
        model_spec={"algorithm": "decision_tree", "params": {}},
        scenario_class="single_failure",
        injections=[InjectionSpec(label="seed_spy", severity="S1")],
        seed=31415,
    )
    runner_mod.execute_scenario(seed_spec, control_cache=ctrl_cache)
    assert seen_seeds == [31415]


def test_runner_multiple_injections_dispatch_order_params_and_ground_truth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multiple injections route through ComposedInjector keeping order, params, and GT."""
    _register_tiny_dataset(monkeypatch, name="tiny_multi_dispatch", n=1000, seed=2)
    diag_calls: list[dict[str, Any]] = []
    _stub_diagnose_pipeline(monkeypatch, diag_calls)

    spec = ScenarioSpec(
        id="multi_sg_of",
        dataset="tiny_multi_dispatch",
        model_spec={"algorithm": "decision_tree", "params": {"max_depth": 5}},
        scenario_class="multi_failure",
        injections=[
            InjectionSpec(
                label="subgroup",
                severity="S2",
                expected_subtypes={"subgroup": True},
            ),
            InjectionSpec(
                label="overfitting",
                severity="S2",
                expected_subtypes={"overfitting_extra": False},
            ),
        ],
        expected_subtypes={"scenario_tag": True},
        seed=42,
    )

    rec = runner_mod.execute_scenario(spec)
    assert [(f.label, f.severity) for f in rec.ground_truth.injected] == [
        ("subgroup", "S2"),
        ("overfitting", "S2"),
    ]
    assert rec.ground_truth.expected_subtypes == {
        "subgroup": True,
        "overfitting_extra": False,
        "scenario_tag": True,
    }
    assert len(diag_calls) == 2
    assert diag_calls[1]["metadata"].get("sensitive_columns") == ["user_segment"]
    assert any(c.startswith("noise_") for c in diag_calls[1]["df"].columns)


def test_runner_expected_subtypes_merge_and_conflict_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify single, composed, and scenario expected_subtypes precedence and conflict errors."""
    _register_tiny_dataset(monkeypatch, name="tiny_subtypes", n=800, seed=3)
    _stub_diagnose_pipeline(monkeypatch)

    # 1. Single injection: preserves injector defaults AND adds InjectionSpec & ScenarioSpec keys
    single_spec = ScenarioSpec(
        id="single_imb_merge",
        dataset="tiny_subtypes",
        model_spec={"algorithm": "random_forest", "params": {}},
        scenario_class="single_failure",
        injections=[
            InjectionSpec(
                label="imbalance",
                severity="S2",
                expected_subtypes={"custom_inj": True},
            )
        ],
        expected_subtypes={"custom_scen": False},
        seed=42,
    )
    single_rec = runner_mod.execute_scenario(single_spec)
    assert single_rec.ground_truth.expected_subtypes == {
        "imbalance:distortion": True,
        "custom_inj": True,
        "custom_scen": False,
    }

    # 2. Single injection conflict with injector GT raises ValueError (no silent overwrite)
    conflict_single = ScenarioSpec(
        id="conflict_single",
        dataset="tiny_subtypes",
        model_spec={"algorithm": "random_forest", "params": {}},
        scenario_class="single_failure",
        injections=[
            InjectionSpec(
                label="imbalance",
                severity="S2",
                expected_subtypes={"imbalance:distortion": False},
            )
        ],
        seed=42,
    )
    with pytest.raises(ValueError, match="Conflicting expected_subtypes value"):
        runner_mod.execute_scenario(conflict_single)

    # 3. Scenario-level conflict against ComposedInjector output raises ValueError
    conflict_multi = ScenarioSpec(
        id="conflict_multi",
        dataset="tiny_subtypes",
        model_spec={"algorithm": "random_forest", "params": {}},
        scenario_class="multi_failure",
        injections=[
            InjectionSpec(
                label="subgroup",
                severity="S2",
                expected_subtypes={"subgroup": True},
            ),
            InjectionSpec(label="overfitting", severity="S2"),
        ],
        expected_subtypes={"subgroup": False},
        seed=42,
    )
    with pytest.raises(ValueError, match="Conflicting expected_subtypes value"):
        runner_mod.execute_scenario(conflict_multi)


def test_runner_clean_control_and_zero_injection_preserve_behavior(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Zero-injection and scenario_class='clean_control' (even non-empty) stay clean controls."""
    _register_tiny_dataset(monkeypatch, name="tiny_clean", n=500, seed=4)
    _stub_diagnose_pipeline(monkeypatch)

    def _forbid_overfitting(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Failure injector must not run for clean_control scenarios")

    monkeypatch.setattr(inject_mod._INJECTORS["overfitting"], "apply", _forbid_overfitting)

    cc_empty = ScenarioSpec(
        id="cc_empty",
        dataset="tiny_clean",
        model_spec={"algorithm": "random_forest", "params": {}},
        scenario_class="clean_control",
        injections=[],
        expected_subtypes={"extra_clean_check": False},
        seed=5,
    )
    rec1 = runner_mod.execute_scenario(cc_empty)
    assert rec1.ground_truth.injected == []
    assert rec1.ground_truth.expected_subtypes["imbalance:harm"] is False
    assert rec1.ground_truth.expected_subtypes["extra_clean_check"] is False
    assert rec1.result is not None
    assert rec1.result.control_statuses == rec1.result.statuses

    # Non-empty injections with scenario_class='clean_control' must still use clean_control branch
    cc_non_empty = ScenarioSpec(
        id="cc_non_empty",
        dataset="tiny_clean",
        model_spec={"algorithm": "random_forest", "params": {}},
        scenario_class="clean_control",
        injections=[InjectionSpec(label="overfitting", severity="S3")],
        seed=5,
    )
    rec2 = runner_mod.execute_scenario(cc_non_empty)
    assert rec2.ground_truth.injected == []

    # Conflicting scenario-level expected_subtypes on clean_control fails fast
    cc_conflict = cc_empty.model_copy(update={"expected_subtypes": {"imbalance:harm": True}})
    with pytest.raises(ValueError, match="Conflicting expected_subtypes value"):
        runner_mod.execute_scenario(cc_conflict)


def test_runner_hard_negative_single_multi_and_distractor_gt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single/multi hard negatives and distractors preserve injected=[], distractors, subtypes."""
    _register_tiny_dataset(monkeypatch, name="tiny_hn", n=800, seed=6)
    _stub_diagnose_pipeline(monkeypatch)

    # Single hard negative
    hn_single = ScenarioSpec(
        id="hn_single",
        dataset="tiny_hn",
        model_spec={"algorithm": "random_forest", "params": {}},
        scenario_class="hard_negative",
        injections=[InjectionSpec(label="hard_negative_highcard", severity="")],
        seed=12,
    )
    rec_single = runner_mod.execute_scenario(hn_single)
    assert rec_single.ground_truth.injected == []
    assert rec_single.ground_truth.distractors == ["high_cardinality_token"]
    assert rec_single.ground_truth.expected_subtypes == {
        "leakage:duplicate": False,
        "leakage:identifier": False,
    }

    # Multi hard negative via grid -> runner
    grid_cfg: dict[str, Any] = {
        "scenarios": [
            {
                "dataset": "tiny_hn",
                "model": "decision_tree",
                "scenario_class": "hard_negative",
                "injections": [
                    {"label": "hard_negative_strong"},
                    {"label": "hard_negative_highcard"},
                ],
                "seed": 12,
            }
        ]
    }
    specs = build_grid(grid_cfg)
    rec_multi = runner_mod.execute_scenario(specs[0])
    assert rec_multi.ground_truth.injected == []
    assert rec_multi.ground_truth.distractors == ["high_cardinality_token"]
    assert rec_multi.ground_truth.expected_subtypes == {
        "leakage:duplicate": False,
        "leakage:identifier": False,
    }

    # Compatible distractor composition retains injected=[] and distractor labels
    class DistractorSpy(Injector):
        def apply(
            self,
            df: pd.DataFrame,
            dataset_spec: DatasetSpec,
            severity: str,
            seed: int,
            model_spec: dict[str, Any] | None = None,
            params: dict[str, Any] | None = None,
        ) -> InjectedScenario:
            return InjectedScenario(
                df=df.copy(),
                model_spec=model_spec or {},
                ground_truth=GroundTruth(
                    injected=[],
                    distractors=["label_noise"],
                    expected_subtypes={"overfitting": False},
                ),
                clean_df=df.copy(),
            )

    monkeypatch.setitem(inject_mod._INJECTORS, "label_noise", DistractorSpy)
    dist_cfg: dict[str, Any] = {
        "scenarios": [
            {
                "dataset": "tiny_hn",
                "model": "random_forest",
                "scenario_class": "distractor",
                "injections": [
                    {"label": "label_noise", "severity": "S1"},
                    {"label": "hard_negative_highcard"},
                ],
                "expected_subtypes": {"distractor_check": False},
                "seed": 12,
            }
        ]
    }
    dist_rec = runner_mod.execute_scenario(build_grid(dist_cfg)[0])
    assert dist_rec.ground_truth.injected == []
    assert dist_rec.ground_truth.distractors == ["label_noise", "high_cardinality_token"]
    assert dist_rec.ground_truth.expected_subtypes == {
        "overfitting": False,
        "leakage:duplicate": False,
        "leakage:identifier": False,
        "distractor_check": False,
    }


def test_runner_propagates_invalid_composition_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    _register_tiny_dataset(monkeypatch, name="tiny_invalid", n=400, seed=7)
    _stub_diagnose_pipeline(monkeypatch)

    for bad_list in (
        [
            InjectionSpec(label="overfitting", severity="S2"),
            InjectionSpec(label="imbalance", severity="S1"),
        ],
        [
            InjectionSpec(label="subgroup", severity="S2"),
            InjectionSpec(label="imbalance", severity="S1"),
            InjectionSpec(label="overfitting", severity="S2"),
        ],
        [
            InjectionSpec(label="hard_negative_highcard"),
            InjectionSpec(label="overfitting", severity="S1"),
        ],
    ):
        bad_spec = ScenarioSpec(
            id="bad_comp",
            dataset="tiny_invalid",
            model_spec={"algorithm": "random_forest", "params": {}},
            scenario_class="multi_failure",
            injections=bad_list,
            seed=1,
        )
        with pytest.raises(ValueError):
            runner_mod.execute_scenario(bad_spec)


def test_runner_does_not_mutate_spec_or_nested_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify nested model_spec.params and InjectionSpec.params remain unmutated."""
    _register_tiny_dataset(monkeypatch, name="tiny_immut", n=400, seed=8)
    _stub_diagnose_pipeline(monkeypatch)

    class MutatingSpyInjector(Injector):
        def apply(
            self,
            df: pd.DataFrame,
            dataset_spec: DatasetSpec,
            severity: str,
            seed: int,
            model_spec: dict[str, Any] | None = None,
            params: dict[str, Any] | None = None,
        ) -> InjectedScenario:
            if model_spec and isinstance(model_spec.get("params"), dict):
                model_spec["params"]["max_depth"] = 2
            if params and isinstance(params.get("nested"), dict):
                params["nested"]["mutated_param"] = True
            return InjectedScenario(
                df=df.copy(),
                model_spec=model_spec or {},
                ground_truth=GroundTruth(
                    injected=[InjectedFailure(label="subgroup", severity=severity)]
                ),
                clean_df=df.copy(),
            )

    class SecondNoopSpy(Injector):
        def apply(
            self,
            df: pd.DataFrame,
            dataset_spec: DatasetSpec,
            severity: str,
            seed: int,
            model_spec: dict[str, Any] | None = None,
            params: dict[str, Any] | None = None,
        ) -> InjectedScenario:
            if params and isinstance(params.get("nested"), dict):
                params["nested"]["mutated_second"] = True
            return InjectedScenario(
                df=df.copy(),
                model_spec=model_spec or {},
                ground_truth=GroundTruth(
                    injected=[InjectedFailure(label="overfitting", severity=severity)]
                ),
                clean_df=df.copy(),
            )

    monkeypatch.setitem(inject_mod._INJECTORS, "mut_spy_1", MutatingSpyInjector)
    monkeypatch.setitem(inject_mod._INJECTORS, "mut_spy_2", SecondNoopSpy)

    # Single-injection immutability
    single_spec = ScenarioSpec(
        id="single_immut",
        dataset="tiny_immut",
        model_spec={"algorithm": "decision_tree", "params": {"max_depth": 4}},
        scenario_class="single_failure",
        injections=[
            InjectionSpec(
                label="mut_spy_1",
                severity="S1",
                params={"nested": {"mutated_param": False}},
                expected_subtypes={"s_key": True},
            )
        ],
        expected_subtypes={"scen_key": False},
        seed=9,
    )
    single_copy = single_spec.model_copy(deep=True)
    runner_mod.execute_scenario(single_spec)
    assert single_spec == single_copy

    # Multi-injection immutability (including grid_cfg isolation)
    grid_cfg: dict[str, Any] = {
        "scenarios": [
            {
                "dataset": "tiny_immut",
                "model": "decision_tree",
                "params": {"max_depth": 4, "min_samples_leaf": 2},
                "scenario_class": "multi_failure",
                "injections": [
                    {
                        "label": "mut_spy_1",
                        "severity": "S1",
                        "params": {"nested": {"mutated_param": False}},
                    },
                    {
                        "label": "mut_spy_2",
                        "severity": "S2",
                        "params": {"nested": {"mutated_second": False}},
                    },
                ],
                "seed": 9,
            }
        ]
    }
    grid_snapshot = copy.deepcopy(grid_cfg)
    multi_spec = build_grid(grid_cfg)[0]
    multi_copy = multi_spec.model_copy(deep=True)

    runner_mod.execute_scenario(multi_spec)
    assert multi_spec == multi_copy
    assert grid_cfg == grid_snapshot


def test_runner_preserves_oracle_inputs_and_subgroup_oof_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify oracle_impact inputs stay unchanged and SubgroupHypothesis path is untouched."""
    _register_tiny_dataset(monkeypatch, name="tiny_oracle_check", n=900, seed=11)
    _stub_diagnose_pipeline(monkeypatch)

    oracle_calls: list[dict[str, Any]] = []

    def _spy_oracle(
        clean_df: pd.DataFrame,
        scenario_df: pd.DataFrame,
        target: str,
        clean_model_spec: dict[str, Any] | None = None,
        scenario_model_spec: dict[str, Any] | None = None,
        metric: str = "macro_f1",
        seed: int = 42,
        direction: str = "degradation",
        current_df: pd.DataFrame | None = None,
    ) -> tuple[float, bool]:
        oracle_calls.append(
            {
                "clean_cols": list(clean_df.columns),
                "scen_cols": list(scenario_df.columns),
                "target": target,
                "clean_model_spec": copy.deepcopy(clean_model_spec),
                "scenario_model_spec": copy.deepcopy(scenario_model_spec),
                "seed": seed,
                "direction": direction,
                "has_current_df": current_df is not None,
            }
        )
        return 0.05, False

    monkeypatch.setattr(runner_mod, "oracle_impact", _spy_oracle)

    spec = ScenarioSpec(
        id="oracle_multi",
        dataset="tiny_oracle_check",
        model_spec={"algorithm": "random_forest", "params": {"max_depth": 6}},
        scenario_class="multi_failure",
        injections=[
            InjectionSpec(label="subgroup", severity="S2"),
            InjectionSpec(label="shift", severity="S2"),
        ],
        seed=21,
    )
    rec = runner_mod.execute_scenario(spec)
    assert rec.ground_truth.impact == 0.05
    assert rec.ground_truth.no_effect is False
    assert len(oracle_calls) == 1
    assert oracle_calls[0]["target"] == "target"
    assert oracle_calls[0]["seed"] == 21
    assert oracle_calls[0]["direction"] == "degradation"
    assert oracle_calls[0]["clean_model_spec"] == {
        "algorithm": "random_forest",
        "params": {"max_depth": 6},
    }

    # Frozen boundary: SubgroupHypothesis._get_oof_predictions reads baseline_run.train_pred
    sentinel_train_preds = np.array([0, 1, 0, 1])
    ctx = SimpleNamespace(
        baseline_run=SimpleNamespace(
            train_pred=SimpleNamespace(y_pred=sentinel_train_preds),
            oof_predictions=None,
        )
    )
    resolved = SubgroupHypothesis()._get_oof_predictions(ctx)  # type: ignore[arg-type]
    assert np.array_equal(resolved, sentinel_train_preds)


def test_runner_forwards_dataset_categorical_columns_to_oracle_and_core_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Declared DatasetSpec.categorical_columns flow consistently to oracle and core metadata."""
    rng = np.random.default_rng(77)
    n = 300
    df = pd.DataFrame(
        {
            "SEX": rng.choice(["1", "2", "3"], size=n, p=[0.60, 0.20, 0.20]),
            "LIMIT_BAL": rng.normal(50000, 10000, size=n),
            "target": rng.integers(0, 2, size=n),
        }
    )
    spec_ds = DatasetSpec(
        name="credit_fixture_meta",
        load=lambda: df.copy(),
        target="target",
        positive="1",
        role="dev",
        categorical_columns=("SEX",),
    )
    monkeypatch.setitem(ds_reg._DATASETS, spec_ds.name, spec_ds)

    diag_calls: list[dict[str, Any]] = []
    _stub_diagnose_pipeline(monkeypatch, captured_calls=diag_calls)

    oracle_cats: list[Any] = []
    real_oracle = runner_mod.oracle_impact

    def _spy_oracle_with_cats(*args: Any, **kwargs: Any) -> tuple[float, bool]:
        oracle_cats.append(tuple(kwargs.get("categorical_columns") or ()))
        return real_oracle(*args, **kwargs)

    monkeypatch.setattr(runner_mod, "oracle_impact", _spy_oracle_with_cats)

    scen_spec = ScenarioSpec(
        id="credit_meta_single",
        dataset=spec_ds.name,
        model_spec={"algorithm": "random_forest", "params": {"max_depth": 4}},
        scenario_class="single_failure",
        injections=[InjectionSpec(label="subgroup", severity="S2")],
        seed=77,
    )
    runner_mod.execute_scenario(scen_spec)

    assert oracle_cats == [("SEX",)]
    assert len(diag_calls) == 2
    assert diag_calls[0]["metadata"].get("categorical_columns") == ["SEX"]
    assert diag_calls[1]["metadata"].get("categorical_columns") == ["SEX"]
    assert "SEX" in (diag_calls[1]["metadata"].get("sensitive_columns") or [])


def test_runner_compose_deterministic_component_seeds_and_reproducibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Multi-injection dispatch deterministically seeds components and repeats identically."""
    from modelroot.utils.seeds import SeedManager

    ds_name = "test_runner_compose_seed_det_v1"
    rng = np.random.default_rng(123)
    n = 240
    x0 = rng.normal(size=n)
    x1 = rng.normal(size=n)
    seg = rng.choice(["a", "b"], size=n)
    y = (x0 + 0.5 * x1 + rng.normal(scale=0.5, size=n) > 0).astype(int)
    df = pd.DataFrame({"f0": x0, "f1": x1, "segment": seg, "target": y})

    ds_reg._DATASETS.pop(ds_name, None)
    ds_reg.register_dataset(
        DatasetSpec(
            name=ds_name,
            load=lambda: df.copy(),
            target="target",
            positive="1",
            role="dev",
            categorical_columns=("segment",),
        )
    )

    recorded: list[tuple[str, str, int, dict[str, object] | None, int]] = []
    orig_get_injector = inject_mod.get_injector

    class _SpyWrapper:
        def __init__(self, label: str, inner: Any) -> None:
            self._label = label
            self._inner = inner

        def apply(
            self,
            df: pd.DataFrame,
            dataset_spec: DatasetSpec,
            severity: str,
            seed: int,
            model_spec: dict[str, Any] | None = None,
            params: dict[str, Any] | None = None,
        ) -> Any:
            recorded.append((self._label, severity, seed, copy.deepcopy(model_spec), len(df)))
            return self._inner.apply(
                df=df,
                dataset_spec=dataset_spec,
                severity=severity,
                seed=seed,
                model_spec=model_spec,
                params=params,
            )

    def _wrapped_get_injector(name: str) -> Any:
        inner = orig_get_injector(name)
        if name == "compose":
            return inner
        return _SpyWrapper(name, inner)

    monkeypatch.setattr(inject_mod, "get_injector", _wrapped_get_injector)
    monkeypatch.setattr(runner_mod, "oracle_impact", lambda **_kw: (0.25, False))

    try:
        scen_73 = ScenarioSpec(
            id="multi_seed_det_73",
            dataset=ds_name,
            model_spec={"algorithm": "decision_tree", "params": {"max_depth": 4}},
            scenario_class="multi_failure",
            injections=[
                InjectionSpec(label="subgroup", severity="S2"),
                InjectionSpec(label="overfitting", severity="S2"),
            ],
            seed=73,
        )
        rec1 = runner_mod.execute_scenario(scen_73)
        calls_run1 = list(recorded)
        recorded.clear()

        rec2 = runner_mod.execute_scenario(scen_73)
        calls_run2 = list(recorded)
        recorded.clear()

        expected_s0 = SeedManager(73).spawn("compose:0:subgroup")
        expected_s1 = SeedManager(73).spawn("compose:1:overfitting")

        comp_calls_1 = [c for c in calls_run1 if c[0] != "clean_control"]
        comp_calls_2 = [c for c in calls_run2 if c[0] != "clean_control"]

        assert [c[0] for c in comp_calls_1] == ["subgroup", "overfitting"]
        assert [c[2] for c in comp_calls_1] == [expected_s0, expected_s1]
        assert expected_s0 != expected_s1
        assert expected_s0 != 73 and expected_s1 != 73
        assert comp_calls_1 == comp_calls_2

        assert rec1.ground_truth == rec2.ground_truth
        assert rec1.result is not None and rec2.result is not None
        assert rec1.result.statuses == rec2.result.statuses
        assert rec1.result.control_statuses == rec2.result.control_statuses
        assert rec1.result.analysis_hash == rec2.result.analysis_hash

        scen_74 = scen_73.model_copy(update={"id": "multi_seed_det_74", "seed": 74})
        runner_mod.execute_scenario(scen_74)
        comp_calls_74 = [c for c in recorded if c[0] != "clean_control"]
        assert [c[2] for c in comp_calls_74] == [
            SeedManager(74).spawn("compose:0:subgroup"),
            SeedManager(74).spawn("compose:1:overfitting"),
        ]
        assert comp_calls_74[0][2] != expected_s0
        assert comp_calls_74[1][2] != expected_s1
    finally:
        ds_reg._DATASETS.pop(ds_name, None)


def test_runner_grid_to_execute_scenario_end_to_end_real_oracle_and_diagnose() -> None:
    """Run build_grid -> execute_scenario end-to-end without stubbing oracle or diagnose."""
    from modelroot_bench.datasets.synthetic import make_synthetic_dataset
    from modelroot_bench.scoring import _aggregate_statuses

    ds_name = "test_runner_compose_e2e_v1"
    rng = np.random.default_rng(7)
    df = make_synthetic_dataset(
        n_samples=1500,
        n_features=8,
        n_informative=6,
        n_redundant=2,
        class_sep=1.0,
        flip_y=0.10,
        seed=101,
    )
    df["segment"] = rng.choice(["s0", "s1", "s2", "s3", "s4"], size=len(df))

    ds_reg._DATASETS.pop(ds_name, None)
    ds_reg.register_dataset(
        DatasetSpec(
            name=ds_name,
            load=lambda: df.copy(),
            target="target",
            positive="1",
            role="dev",
            categorical_columns=("segment",),
        )
    )

    try:
        # Use a bounded tree baseline (max_depth=4) so clean/shift runs do not memorize
        # training labels via unbounded default tree depth while OverfittingInjector overrides
        # model_spec with high-capacity parameters (max_depth=30, min_samples_leaf=1).
        base_params = {"max_depth": 4}
        specs = build_grid(
            {
                "scenarios": [
                    {
                        "dataset": ds_name,
                        "model": "decision_tree",
                        "params": base_params,
                        "scenario_class": "clean_control",
                        "injections": [],
                        "seed": 11,
                        "role": "dev",
                    },
                    {
                        "dataset": ds_name,
                        "model": "decision_tree",
                        "params": base_params,
                        "scenario_class": "multi_failure",
                        "injections": [
                            {"label": "subgroup", "severity": "S2"},
                            {"label": "overfitting", "severity": "S2"},
                        ],
                        "seed": 11,
                        "role": "dev",
                    },
                    {
                        "dataset": ds_name,
                        "model": "decision_tree",
                        "params": base_params,
                        "scenario_class": "multi_failure",
                        "injections": [
                            {"label": "subgroup", "severity": "S2"},
                            {"label": "shift", "severity": "S3"},
                        ],
                        "seed": 11,
                        "role": "dev",
                    },
                ]
            }
        )
        assert len(specs) == 3

        ctrl_cache: dict[tuple[str, str, int], dict[str, str]] = {}
        records = [runner_mod.execute_scenario(s, control_cache=ctrl_cache) for s in specs]
        rec_clean, rec_sub_over, rec_sub_shift = records

        assert rec_clean.ground_truth.injected == []
        assert isinstance(rec_clean.ground_truth.impact, float)
        assert rec_clean.ground_truth.no_effect is True
        assert rec_clean.result is not None
        assert rec_clean.result.analysis_hash

        assert [f.label for f in rec_sub_over.ground_truth.injected] == ["subgroup", "overfitting"]
        assert isinstance(rec_sub_over.ground_truth.impact, float)
        assert rec_sub_over.ground_truth.impact >= 0.02
        assert rec_sub_over.ground_truth.no_effect is False
        assert rec_sub_over.result is not None
        assert rec_sub_over.result.analysis_hash
        assert rec_sub_over.result.control_statuses == rec_clean.result.statuses
        assert rec_sub_over.result.statuses.get("overfitting") in (
            "supported",
            "weakly_supported",
        )
        assert rec_sub_over.result.effects.get("overfitting", 0.0) > 0.0
        # OverfittingInjector achieves train_score=1.0 on in-sample train_pred, leaving 0 training
        # slice error gap so SubgroupHypothesis does not trigger in the combined diagnose run.
        assert rec_sub_over.result.statuses.get("subgroup") == "not_triggered"

        assert [f.label for f in rec_sub_shift.ground_truth.injected] == ["subgroup", "shift"]
        assert isinstance(rec_sub_shift.ground_truth.impact, float)
        assert rec_sub_shift.ground_truth.impact >= 0.02
        assert rec_sub_shift.ground_truth.no_effect is False
        assert rec_sub_shift.result is not None
        assert rec_sub_shift.result.analysis_hash
        assert rec_sub_shift.result.control_statuses == rec_clean.result.statuses
        agg_sub_shift = _aggregate_statuses(rec_sub_shift.result.statuses)
        assert agg_sub_shift.get("subgroup") in ("supported", "weakly_supported")
        assert rec_sub_shift.result.statuses.get("shift") in (
            "supported",
            "weakly_supported",
        )
    finally:
        ds_reg._DATASETS.pop(ds_name, None)
