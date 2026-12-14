"""Tests for grid generator and mini-grid configuration (M13)."""

from __future__ import annotations

import copy
from typing import Any

from modelroot_bench.grid import build_grid, load_grid_config


def test_load_mini_grid_config() -> None:
    cfg = load_grid_config("mini")
    assert cfg["name"] == "mini"
    assert len(cfg["scenarios"]) == 24


def test_build_grid_deterministic_ids() -> None:
    cfg = load_grid_config("mini")
    specs1 = build_grid(cfg)
    specs2 = build_grid(cfg)

    assert len(specs1) == 24
    ids1 = [s.id for s in specs1]
    ids2 = [s.id for s in specs2]
    assert ids1 == ids2
    # Ensure IDs are unique
    assert len(set(ids1)) == len(ids1)


def test_mini_grid_scenario_classes() -> None:
    cfg = load_grid_config("mini")
    specs = build_grid(cfg)
    classes = {s.scenario_class for s in specs}
    assert "clean_control" in classes
    assert "single_failure" in classes
    assert "hard_negative" in classes


def test_build_grid_multi_injection_order_subtypes_ids_and_deepcopy() -> None:
    cfg: dict[str, Any] = {
        "name": "multi_test",
        "scenarios": [
            {
                "dataset": "synthetic_easy",
                "model": "decision_tree",
                "params": {"max_depth": 6, "nested_model": {"leaf": 2}},
                "scenario_class": "multi_failure",
                "injections": [
                    {
                        "label": "subgroup",
                        "severity": "S2",
                        "params": {"nested_inj": {"flag": True}},
                        "expected_subtypes": {"subgroup": True},
                    },
                    {
                        "label": "overfitting",
                        "severity": "S2",
                        "expected_subtypes": {"overfitting_extra": False},
                    },
                ],
                "expected_subtypes": {"scenario_flag": True},
                "seed": 7,
                "role": "heldout",
            },
            {
                "dataset": "synthetic_easy",
                "model": "decision_tree",
                "params": {"max_depth": 6},
                "scenario_class": "multi_failure",
                "injections": [
                    {"label": "overfitting", "severity": "S2"},
                    {"label": "subgroup", "severity": "S2"},
                ],
                "seed": 7,
                "role": "heldout",
            },
            {
                "id": "custom_explicit_id",
                "dataset": "synthetic_easy",
                "model": "random_forest",
                "scenario_class": "multi_failure",
                "injections": [
                    {"label": "imbalance", "severity": "S1"},
                    {"label": "overfitting", "severity": "S2"},
                ],
                "seed": 9,
            },
        ],
    }
    original_cfg = copy.deepcopy(cfg)

    specs1 = build_grid(cfg)
    specs2 = build_grid(cfg)
    assert [s.id for s in specs1] == [s.id for s in specs2]

    # Forward vs reversed injection order produces distinct deterministic IDs
    assert specs1[0].id != specs1[1].id
    assert "subgroup_S2_overfitting_S2" in specs1[0].id
    assert "overfitting_S2_subgroup_S2" in specs1[1].id
    assert specs1[2].id == "custom_explicit_id"

    # Preserves order, params, per-injection and scenario-level expected_subtypes
    assert [i.label for i in specs1[0].injections] == ["subgroup", "overfitting"]
    assert specs1[0].injections[0].expected_subtypes == {"subgroup": True}
    assert specs1[0].injections[1].expected_subtypes == {"overfitting_extra": False}
    assert specs1[0].expected_subtypes == {"scenario_flag": True}

    # Deep copy isolation: mutating built specs does not mutate cfg
    assert isinstance(specs1[0].model_spec, dict)
    specs1[0].model_spec["params"]["nested_model"]["leaf"] = 999
    specs1[0].injections[0].params["nested_inj"]["flag"] = False
    specs1[0].injections[0].expected_subtypes["mutated"] = False
    specs1[0].expected_subtypes["mutated_scen"] = False
    assert cfg == original_cfg


def test_load_and_validate_dev_real_m22_grid() -> None:
    """Validate dev_real_m22 config uses only dev real datasets and covers all M22 classes."""
    from modelroot_bench.inject.compose import _validate_composition

    cfg = load_grid_config("dev_real_m22")
    specs = build_grid(cfg)
    assert len(specs) == 27
    ids = [s.id for s in specs]
    assert len(set(ids)) == len(ids)

    datasets = {s.dataset for s in specs}
    assert datasets == {"default_credit", "magic_gamma"}
    assert "adult_income" not in datasets
    assert "covertype_1v2" not in datasets
    assert all(s.role == "dev" for s in specs)

    for s in specs:
        if len(s.injections) > 1:
            _validate_composition(s.injections)

    classes = {s.scenario_class for s in specs}
    assert classes == {
        "clean_control",
        "single_failure",
        "hard_negative",
        "distractor",
        "multi_failure",
    }


def test_load_and_validate_full_grid() -> None:
    """Validate M23 full.json (~860 scenarios) structure, datasets, roles, and compositions."""
    from modelroot_bench.inject.compose import _validate_composition

    cfg = load_grid_config("full")
    assert cfg["name"] == "full"
    specs = build_grid(cfg)
    assert len(specs) == 864

    ids = [s.id for s in specs]
    assert len(set(ids)) == len(ids)

    datasets = {s.dataset for s in specs}
    assert datasets == {"default_credit", "magic_gamma", "adult_income", "covertype_1v2"}

    dev_specs = [s for s in specs if s.role == "dev"]
    heldout_specs = [s for s in specs if s.role == "heldout"]
    assert len(dev_specs) == 432
    assert len(heldout_specs) == 432
    assert {s.dataset for s in dev_specs} == {"default_credit", "magic_gamma"}
    assert {s.dataset for s in heldout_specs} == {"adult_income", "covertype_1v2"}

    algos = {
        s.model_spec["algorithm"] if isinstance(s.model_spec, dict) else s.model_spec.algorithm
        for s in specs
    }
    assert algos == {"decision_tree", "random_forest", "logistic_regression"}
    assert {s.seed for s in specs} == {42, 43, 44}

    classes = {s.scenario_class for s in specs}
    assert classes == {
        "clean_control",
        "single_failure",
        "hard_negative",
        "distractor",
        "multi_failure",
    }

    for s in specs:
        if len(s.injections) > 1:
            _validate_composition(s.injections)
