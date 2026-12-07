"""Tests for distractor injectors (label_noise, missing, outliers) and real-schema integration."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import modelroot_bench.runner as runner_mod
from modelroot_bench.datasets.registry import DatasetSpec
from modelroot_bench.inject import get_injector, list_injectors
from modelroot_bench.inject.compose import ComposedInjector
from modelroot_bench.inject.label_noise import LabelNoiseInjector
from modelroot_bench.inject.missing import MissingInjector
from modelroot_bench.inject.outliers import OutliersInjector
from modelroot_bench.oracle import oracle_impact
from modelroot_bench.scenario import InjectionSpec, ScenarioResult, ScenarioSpec
from modelroot_bench.scoring import score


def _make_mixed_real_like_df(seed: int = 7, n: int = 400) -> tuple[pd.DataFrame, DatasetSpec]:
    rng = np.random.default_rng(seed)
    age = rng.integers(20, 75, size=n)
    limit_bal = rng.normal(50000, 15000, size=n)
    workclass = rng.choice(["Private", "Self-emp", "Gov", None], size=n, p=[0.6, 0.2, 0.15, 0.05])
    sex = rng.choice(["1", "2"], size=n)
    wilderness = rng.choice(["area_1", "area_2", "area_3", "area_4"], size=n)
    y = (((limit_bal > 48000) & (sex == "1")) | (age > 55)).astype(int)

    df = pd.DataFrame(
        {
            "age": age,
            "limit_bal": limit_bal,
            "workclass": pd.Series(workclass, dtype=object),
            "sex": pd.Series(sex, dtype=object),
            "wilderness_area": pd.Series(wilderness, dtype=object),
            "target": y,
        }
    )
    spec = DatasetSpec(
        name="real_like_fixture",
        load=lambda: df.copy(),
        target="target",
        positive="1",
        role="dev",
    )
    return df, spec


def test_distractor_registration_and_ground_truth_contract() -> None:
    registered = list_injectors()
    assert "label_noise" in registered
    assert "missing" in registered
    assert "outliers" in registered

    assert isinstance(get_injector("label_noise"), LabelNoiseInjector)
    assert isinstance(get_injector("missing"), MissingInjector)
    assert isinstance(get_injector("outliers"), OutliersInjector)

    df, spec = _make_mixed_real_like_df(seed=1)
    for label in ("label_noise", "missing", "outliers"):
        inj = get_injector(label)
        s1 = inj.apply(df, spec, severity="S2", seed=99)
        s2 = inj.apply(df, spec, severity="S2", seed=99)

        pd.testing.assert_frame_equal(s1.df, s2.df)
        pd.testing.assert_frame_equal(s1.clean_df, df)
        assert s1.ground_truth.injected == []
        assert s1.ground_truth.distractors == [label]
        assert s1.ground_truth.expected_subtypes == {}
        assert s1.direction == "degradation"


def test_label_noise_severity_scaling_and_split_preservation() -> None:
    df, spec = _make_mixed_real_like_df(seed=2)
    df_split = df.copy()
    df_split["split"] = ["train"] * 280 + ["test"] * 120

    inj = LabelNoiseInjector()
    s1 = inj.apply(df_split, spec, severity="S1", seed=12)
    s3 = inj.apply(df_split, spec, severity="S3", seed=12)

    flips_s1 = int((s1.df["target"] != df_split["target"]).sum())
    flips_s3 = int((s3.df["target"] != df_split["target"]).sum())
    assert 5 <= flips_s1 < flips_s3
    assert list(s3.df["split"]) == list(df_split["split"])

    with pytest.raises(ValueError, match="flip_rate"):
        inj.apply(df, spec, severity="S2", seed=12, params={"flip_rate": 0.6})


def test_missing_injector_mixed_dtypes_and_non_empty_columns() -> None:
    df, spec = _make_mixed_real_like_df(seed=3)
    df["flag"] = np.random.default_rng(3).choice([True, False], size=len(df))
    df["tier"] = pd.Categorical(np.random.default_rng(3).choice(["a", "b"], size=len(df)))

    inj = MissingInjector()
    s1 = inj.apply(df, spec, severity="S1", seed=21)
    s3 = inj.apply(df, spec, severity="S3", seed=21)

    feat_cols = [c for c in df.columns if c != "target"]
    na_s1 = int(s1.df[feat_cols].isna().sum().sum())
    na_s3 = int(s3.df[feat_cols].isna().sum().sum())
    assert na_s1 < na_s3
    for col in feat_cols:
        assert int(s3.df[col].notna().sum()) >= 2

    impact, no_eff = oracle_impact(
        clean_df=s1.clean_df,
        scenario_df=s1.df,
        target="target",
        scenario_model_spec=s1.model_spec,
        seed=21,
    )
    assert np.isfinite(impact)
    assert isinstance(no_eff, bool)


def test_outliers_injector_numeric_only_and_severity_scaling() -> None:
    df, spec = _make_mixed_real_like_df(seed=4)
    inj = OutliersInjector()
    s1 = inj.apply(df, spec, severity="S1", seed=33)
    s3 = inj.apply(df, spec, severity="S3", seed=33)

    # Categoricals and target untouched
    pd.testing.assert_series_equal(s3.df["workclass"], df["workclass"])
    pd.testing.assert_series_equal(s3.df["wilderness_area"], df["wilderness_area"])
    pd.testing.assert_series_equal(s3.df["target"], df["target"])

    changed_s1 = int((s1.df["limit_bal"] != df["limit_bal"]).sum()) + int(
        (s1.df["age"] != df["age"]).sum()
    )
    changed_s3 = int((s3.df["limit_bal"] != df["limit_bal"]).sum()) + int(
        (s3.df["age"] != df["age"]).sum()
    )
    assert 0 < changed_s1 < changed_s3

    impact, _ = oracle_impact(
        clean_df=s3.clean_df,
        scenario_df=s3.df,
        target="target",
        scenario_model_spec=s3.model_spec,
        seed=33,
    )
    assert np.isfinite(impact)


def test_distractors_compose_with_failures_and_runner_scoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    df, spec = _make_mixed_real_like_df(seed=5, n=600)

    comp = ComposedInjector()
    scen_miss_of = comp.apply(
        df,
        spec,
        severity="",
        seed=44,
        params={
            "injections": [
                InjectionSpec(label="missing", severity="S1"),
                InjectionSpec(label="overfitting", severity="S2"),
            ]
        },
    )
    assert [f.label for f in scen_miss_of.ground_truth.injected] == ["overfitting"]
    assert scen_miss_of.ground_truth.distractors == ["missing"]
    assert "split" in scen_miss_of.df.columns

    scen_out_shift = comp.apply(
        df,
        spec,
        severity="",
        seed=45,
        params={
            "injections": [
                InjectionSpec(label="outliers", severity="S2"),
                InjectionSpec(label="shift", severity="S2"),
            ]
        },
    )
    assert [f.label for f in scen_out_shift.ground_truth.injected] == ["shift"]
    assert scen_out_shift.ground_truth.distractors == ["outliers"]
    assert scen_out_shift.current_df is not None

    impact_shift, no_eff_shift = oracle_impact(
        clean_df=scen_out_shift.clean_df,
        scenario_df=scen_out_shift.df,
        target="target",
        scenario_model_spec=scen_out_shift.model_spec,
        seed=45,
        direction=scen_out_shift.direction,
        current_df=scen_out_shift.current_df,
    )
    assert np.isfinite(impact_shift)
    assert isinstance(no_eff_shift, bool)

    # Full runner -> scoring smoke check with offline stubbed core diagnosis
    import modelroot_bench.datasets.registry as ds_reg

    monkeypatch.setitem(ds_reg._DATASETS, spec.name, spec)
    monkeypatch.setattr(
        runner_mod,
        "_run_diagnose_pipeline",
        lambda **kwargs: SimpleNamespace(hypotheses=[], reproducibility_hash="stub"),
    )
    monkeypatch.setattr(
        runner_mod,
        "run_scenario",
        lambda s, fn: ScenarioResult(
            scenario_id=s.id,
            statuses={
                "overfitting": (
                    "supported" if s.scenario_class == "multi_failure" else "not_triggered"
                )
            },
            runtime_s=0.01,
            analysis_hash="stub",
        ),
    )

    rec_dist = runner_mod.execute_scenario(
        ScenarioSpec(
            id="dist_missing",
            dataset=spec.name,
            model_spec={"algorithm": "random_forest", "params": {"max_depth": 6}},
            scenario_class="distractor",
            injections=[InjectionSpec(label="missing", severity="S1")],
            seed=50,
        )
    )
    rec_multi = runner_mod.execute_scenario(
        ScenarioSpec(
            id="multi_noise_of",
            dataset=spec.name,
            model_spec={"algorithm": "random_forest", "params": {"max_depth": 6}},
            scenario_class="multi_failure",
            injections=[
                InjectionSpec(label="label_noise", severity="S1"),
                InjectionSpec(label="overfitting", severity="S2"),
            ],
            seed=51,
        )
    )

    assert rec_dist.ground_truth.injected == []
    assert rec_dist.ground_truth.distractors == ["missing"]
    assert [f.label for f in rec_multi.ground_truth.injected] == ["overfitting"]
    assert rec_multi.ground_truth.distractors == ["label_noise"]

    report = score([rec_dist, rec_multi], n_boot=50, seed=5)
    assert report.n_scenarios == 2
    assert "distractor" in report.fpr_by_class


def test_distractor_severity_defaults_match_master_plan() -> None:
    """Verify distractor severity maps align with MASTER_PLAN §6.3."""
    from modelroot_bench.inject.label_noise import SEVERITY_FLIP_RATES
    from modelroot_bench.inject.missing import SEVERITY_MISSING_RATES
    from modelroot_bench.inject.outliers import SEVERITY_CONFIGS

    assert SEVERITY_FLIP_RATES == {"S1": 0.05, "S2": 0.15, "S3": 0.30}
    assert SEVERITY_MISSING_RATES == {"S1": 0.10, "S2": 0.30, "S3": 0.50}
    assert {k: v["row_frac"] for k, v in SEVERITY_CONFIGS.items()} == {
        "S1": 0.01,
        "S2": 0.03,
        "S3": 0.05,
    }
