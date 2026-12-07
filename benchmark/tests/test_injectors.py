"""Tests for failure injectors (M13)."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from modelroot_bench.datasets.registry import get_dataset
from modelroot_bench.inject.clean import CleanControlInjector
from modelroot_bench.inject.overfitting import OverfittingInjector


def _hash_df(df: pd.DataFrame) -> str:
    """Stable hash of a DataFrame for determinism testing."""
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values).hexdigest()


def test_clean_control_injector() -> None:
    ds = get_dataset("synthetic_easy")
    df = ds.load()
    inj = CleanControlInjector()
    scen = inj.apply(df, ds, severity="", seed=42)

    assert scen.ground_truth.injected == []
    assert scen.ground_truth.impact == 0.0
    assert not scen.ground_truth.no_effect
    assert len(scen.df) == len(df)


def test_overfitting_injector_severities_and_features() -> None:
    ds = get_dataset("synthetic_easy")
    df = ds.load()
    inj = OverfittingInjector()

    for sev in ("S1", "S2", "S3"):
        scen = inj.apply(df, ds, severity=sev, seed=42)

        # Ground truth check
        assert len(scen.ground_truth.injected) == 1
        assert scen.ground_truth.injected[0].label == "overfitting"
        assert scen.ground_truth.injected[0].severity == sev

        # Noise columns check (30 noise features)
        noise_cols = [c for c in scen.df.columns if c.startswith("noise_")]
        assert len(noise_cols) == 30

        # Split column check
        assert "split" in scen.df.columns
        split_vals = set(scen.df["split"].unique())
        assert split_vals.issubset({"train", "test"})

        n_train = int(np.sum(scen.df["split"] == "train"))
        if sev == "S1":
            assert n_train == 1000
        elif sev == "S2":
            assert n_train == 400
        elif sev == "S3":
            assert n_train == 150

        # High-capacity model spec
        assert scen.model_spec["algorithm"] == "random_forest"
        assert scen.model_spec["params"]["min_samples_leaf"] == 1


def test_overfitting_injector_determinism() -> None:
    """Same seed must produce bitwise identical scenario DataFrames."""
    ds = get_dataset("synthetic_easy")
    df = ds.load()
    inj = OverfittingInjector()

    scen1 = inj.apply(df, ds, severity="S2", seed=99)
    scen2 = inj.apply(df, ds, severity="S2", seed=99)

    h1 = _hash_df(scen1.df)
    h2 = _hash_df(scen2.df)
    assert h1 == h2


def test_overfitting_injector_holdout_scaling_and_disjoint_splits() -> None:
    """Verify holdout allocation scales up to 2,000 on large datasets while staying >= 200."""
    from modelroot_bench.datasets.registry import DatasetSpec

    inj = OverfittingInjector()

    # 1. Small dataset (n=1500): proportional 25% = 375 holdout, train still 1000/400/150
    ds_small = get_dataset("synthetic_easy")
    df_small = ds_small.load()
    scen_small = inj.apply(df_small, ds_small, severity="S1", seed=42)
    assert int((scen_small.df["split"] == "train").sum()) == 1000
    assert int((scen_small.df["split"] == "test").sum()) == 375

    # 2. Large real-scale dataset (n=18000): holdout scales to 2,000, train remains 400 (S2)
    rng = np.random.default_rng(18)
    n_large = 18000
    df_large = pd.DataFrame(
        {
            "f0": rng.normal(size=n_large),
            "f1": rng.normal(size=n_large),
            "row_marker": np.arange(n_large, dtype=float),
            "target": rng.integers(0, 2, size=n_large),
        }
    )
    ds_large = DatasetSpec(
        name="large_overfit_stub",
        load=lambda: df_large.copy(),
        target="target",
        positive="1",
        role="dev",
    )
    scen_large = inj.apply(df_large, ds_large, severity="S2", seed=77)
    tr = scen_large.df[scen_large.df["split"] == "train"]
    ho = scen_large.df[scen_large.df["split"] == "test"]
    assert len(tr) == 400
    assert len(ho) == 2000
    assert set(tr["row_marker"]).isdisjoint(set(ho["row_marker"]))

    # Determinism on large dataset
    scen_large_2 = inj.apply(df_large, ds_large, severity="S2", seed=77)
    pd.testing.assert_frame_equal(scen_large.df, scen_large_2.df)


def test_subgroup_injector_avoids_majority_category_and_selects_localized_slice() -> None:
    """SubgroupInjector skips majority categories and targets slice_fraction prevalence."""
    from modelroot_bench.datasets.registry import DatasetSpec
    from modelroot_bench.inject.subgroup import SubgroupInjector
    from modelroot_bench.oracle import oracle_impact

    rng = np.random.default_rng(101)
    n = 1200
    f0 = rng.normal(size=n)
    f1 = rng.normal(size=n)
    y = (f0 + 0.5 * f1 > 0).astype(int)

    # Case A: only majority/coarse split (60% / 40%) -> must fall back to injected user_segment
    df_maj = pd.DataFrame(
        {
            "f0": f0,
            "f1": f1,
            "SEX": pd.Series(rng.choice(["2", "1"], size=n, p=[0.6, 0.4]), dtype=object),
            "target": y,
        }
    )
    ds_maj = DatasetSpec(
        name="sg_maj_stub",
        load=lambda: df_maj.copy(),
        target="target",
        positive="1",
        role="dev",
        categorical_columns=("SEX",),
    )
    scen_maj = SubgroupInjector().apply(df_maj, ds_maj, severity="S2", seed=11)
    assert scen_maj.metadata["sensitive_columns"] == ["user_segment"]
    assert "user_segment" in scen_maj.df.columns
    share_inj = float((scen_maj.df["user_segment"] == "underperforming").mean())
    assert 0.15 <= share_inj <= 0.25

    # Case B: multi-category feature with ~18% localized level -> selects that level cleanly
    edu = rng.choice(["2", "1", "3"], size=n, p=[0.47, 0.35, 0.18])
    df_edu = pd.DataFrame(
        {
            "f0": f0,
            "f1": f1,
            "SEX": pd.Series(rng.choice(["2", "1"], size=n, p=[0.6, 0.4]), dtype=object),
            "EDUCATION": pd.Series(edu, dtype=object),
            "target": y,
        }
    )
    ds_edu = DatasetSpec(
        name="sg_edu_stub",
        load=lambda: df_edu.copy(),
        target="target",
        positive="1",
        role="dev",
        categorical_columns=("SEX", "EDUCATION"),
    )
    scen_edu = SubgroupInjector().apply(df_edu, ds_edu, severity="S2", seed=12)
    assert scen_edu.metadata["sensitive_columns"] == ["EDUCATION"]
    # Complement rows untouched, localized slice ("3") has label flips
    comp_mask = df_edu["EDUCATION"] != "3"
    slice_mask = df_edu["EDUCATION"] == "3"
    assert (scen_edu.df.loc[comp_mask, "target"] == df_edu.loc[comp_mask, "target"]).all()
    flips = int((scen_edu.df.loc[slice_mask, "target"] != df_edu.loc[slice_mask, "target"]).sum())
    assert flips > 50

    imp, no_eff = oracle_impact(
        clean_df=scen_edu.clean_df,
        scenario_df=scen_edu.df,
        target="target",
        scenario_model_spec=scen_edu.model_spec,
        seed=12,
        categorical_columns=ds_edu.categorical_columns,
    )
    assert imp >= 0.02
    assert no_eff is False
