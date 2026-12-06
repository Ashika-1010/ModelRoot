"""Tests for oracle impact estimation (M13)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from modelroot_bench.datasets.registry import DatasetSpec, get_dataset
from modelroot_bench.inject.compose import ComposedInjector
from modelroot_bench.inject.hard_negative_highcard import HardNegativeHighcardInjector
from modelroot_bench.inject.imbalance import ImbalanceInjector
from modelroot_bench.inject.leak_proxy import LeakProxyInjector
from modelroot_bench.inject.overfitting import OverfittingInjector
from modelroot_bench.inject.shift import ShiftInjector
from modelroot_bench.oracle import (
    _infer_col_types,
    _select_aligned_imbalance_eval_indices,
    oracle_impact,
)


def test_oracle_impact_on_clean_versus_clean() -> None:
    ds = get_dataset("synthetic_easy")
    df = ds.load()
    impact, no_effect = oracle_impact(
        clean_df=df,
        scenario_df=df,
        target=ds.target,
        seed=42,
    )
    # Impact between clean and clean should be near zero, hence no_effect=True
    assert abs(impact) < 0.05
    assert no_effect or impact < 0.02


def test_oracle_impact_on_overfitting_case() -> None:
    ds = get_dataset("synthetic_easy")
    df = ds.load()
    inj = OverfittingInjector()
    scen = inj.apply(df, ds, severity="S3", seed=42)

    impact, no_effect = oracle_impact(
        clean_df=scen.clean_df,
        scenario_df=scen.df,
        target=ds.target,
        scenario_model_spec=scen.model_spec,
        seed=42,
    )
    # Severe overfitting with noise features on 150 training samples has impact
    assert isinstance(impact, float)
    assert isinstance(no_effect, bool)


def test_infer_col_types_handles_numeric_strings_missing_and_booleans() -> None:
    df = pd.DataFrame(
        {
            "num_float": [1.0, np.nan, 3.0],
            "num_str_missing": ["10.5", "", None],
            "bool_native": [True, False, True],
            "bool_obj": pd.Series([True, None, False], dtype=object),
            "cat_str": ["a", "b", ""],
            "cat_dtype": pd.Series(pd.Categorical([1, 2, 1])),
            "all_nan_cat_ref": [np.nan, np.nan, np.nan],
            "all_nan_no_ref": [np.nan, np.nan, np.nan],
            "all_missing_obj_ref": pd.Series([None, None, None], dtype=object),
            "all_missing_obj_no_ref": pd.Series([None, None, None], dtype=object),
            "empty_str_only": pd.Series(["", "", ""], dtype=object),
        }
    )
    inferred = _infer_col_types(
        df,
        list(df.columns),
        reference_types={
            "all_nan_cat_ref": "categorical",
            "all_missing_obj_ref": "numeric",
        },
    )
    assert inferred == {
        "num_float": "numeric",
        "num_str_missing": "numeric",
        "bool_native": "categorical",
        "bool_obj": "categorical",
        "cat_str": "categorical",
        "cat_dtype": "categorical",
        "all_nan_cat_ref": "categorical",
        "all_nan_no_ref": "numeric",
        "all_missing_obj_ref": "numeric",
        "all_missing_obj_no_ref": "categorical",
        "empty_str_only": "categorical",
    }


def test_oracle_impact_predictive_categorical_corrupted() -> None:
    rng = np.random.default_rng(7)
    n = 350
    cat_signal = rng.choice(["high", "low"], size=n)
    y_clean = (cat_signal == "high").astype(int)
    clean_df = pd.DataFrame(
        {
            "cat_signal": cat_signal,
            "num_noise": rng.normal(size=n),
            "target": y_clean,
        }
    )
    scen_df = clean_df.copy()
    scen_df["target"] = rng.integers(0, 2, size=n)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        impact, no_effect = oracle_impact(
            clean_df=clean_df,
            scenario_df=scen_df,
            target="target",
            seed=7,
        )

    imputer_skips = [w for w in caught if "Skipping features without any observed values" in str(w)]
    assert imputer_skips == []
    assert impact > 0.25
    assert no_effect is False


def test_oracle_impact_purely_categorical_dataset() -> None:
    rng = np.random.default_rng(11)
    n = 300
    plan = rng.choice(["basic", "pro", "enterprise"], size=n)
    active = rng.choice([True, False], size=n)
    y_clean = ((plan == "enterprise") & active).astype(int)

    clean_df = pd.DataFrame({"plan": plan, "active": active, "target": y_clean})
    scen_df = clean_df.copy()
    scen_df["target"] = rng.integers(0, 2, size=n)

    impact, no_effect = oracle_impact(
        clean_df=clean_df,
        scenario_df=scen_df,
        target="target",
        seed=11,
    )
    assert impact > 0.20
    assert no_effect is False


def test_oracle_impact_numeric_strings_with_missing_values() -> None:
    rng = np.random.default_rng(19)
    n = 320
    x_num = rng.normal(size=n)
    y_clean = (x_num > 0).astype(int)

    x_str = np.where(rng.uniform(size=n) < 0.1, "", np.round(x_num, 4).astype(str))
    clean_df = pd.DataFrame({"score_str": x_str, "target": y_clean})
    scen_df = clean_df.copy()
    scen_df["target"] = rng.integers(0, 2, size=n)

    impact, no_effect = oracle_impact(
        clean_df=clean_df,
        scenario_df=scen_df,
        target="target",
        seed=19,
    )
    assert impact > 0.20
    assert no_effect is False


def test_oracle_impact_high_cardinality_hard_negative() -> None:
    rng = np.random.default_rng(23)
    n = 400
    x1 = rng.normal(size=n)
    y = (x1 > 0.2).astype(int)
    df = pd.DataFrame({"x1": x1, "region": rng.choice(["n", "s"], size=n), "target": y})
    spec = DatasetSpec(
        name="mixed_test",
        load=lambda: df,
        target="target",
        positive="1",
        role="dev",
    )

    scen = HardNegativeHighcardInjector().apply(df, spec, severity="", seed=23)
    assert "token" in scen.df.columns
    assert "token" not in scen.clean_df.columns
    scen_features = [c for c in scen.df.columns if c not in ("target", "split")]
    assert _infer_col_types(scen.df, scen_features)["token"] == "categorical"

    # Match clean and scenario model specs to isolate the high-cardinality token feature
    impact, no_effect = oracle_impact(
        clean_df=scen.clean_df,
        scenario_df=scen.df,
        target="target",
        clean_model_spec=scen.model_spec,
        scenario_model_spec=scen.model_spec,
        seed=23,
    )
    assert abs(impact) < 0.05
    assert no_effect or impact < 0.02


def test_oracle_impact_mismatched_clean_and_scenario_columns() -> None:
    rng = np.random.default_rng(29)
    n = 320
    cat_feat = rng.choice(["a", "b", "c"], size=n)
    y_clean = (cat_feat == "a").astype(int)
    clean_df = pd.DataFrame({"cat_feat": cat_feat, "x_num": rng.normal(size=n), "target": y_clean})

    scen_df = clean_df.copy()
    scen_df["extra_cat"] = rng.choice(["u", "v"], size=n)
    scen_df["target"] = rng.integers(0, 2, size=n)

    impact, no_effect = oracle_impact(
        clean_df=clean_df,
        scenario_df=scen_df,
        target="target",
        seed=29,
    )
    assert impact > 0.25
    assert no_effect is False


def test_oracle_impact_scenario_removes_clean_column() -> None:
    rng = np.random.default_rng(31)
    n = 320
    cat_feat = rng.choice(["a", "b", "c"], size=n)
    x_num = rng.normal(size=n)
    y_clean = (cat_feat == "a").astype(int)
    clean_df = pd.DataFrame({"cat_feat": cat_feat, "x_num": x_num, "target": y_clean})

    # Scenario drops the predictive categorical feature, leaving only noise
    scen_df = clean_df.drop(columns=["cat_feat"])

    impact, no_effect = oracle_impact(
        clean_df=clean_df,
        scenario_df=scen_df,
        target="target",
        seed=31,
    )
    assert impact > 0.25
    assert no_effect is False


def test_oracle_impact_native_bool_and_categorical_combination() -> None:
    rng = np.random.default_rng(41)
    n = 360
    flag = rng.choice([True, False], size=n)
    tier = pd.Categorical(rng.choice(["low", "mid", "high"], size=n))
    x_num = rng.normal(size=n)
    y_clean = ((flag & (tier == "high")) | (x_num > 0.4)).astype(int)

    # Pure bool + numeric only (no object columns)
    bool_only_clean = pd.DataFrame({"flag": flag, "x_num": x_num, "target": y_clean})
    bool_only_scen = bool_only_clean.copy()
    bool_only_scen["target"] = rng.integers(0, 2, size=n)
    impact_b, no_eff_b = oracle_impact(
        clean_df=bool_only_clean,
        scenario_df=bool_only_scen,
        target="target",
        seed=41,
    )
    assert impact_b > 0.15
    assert no_eff_b is False

    # Native bool + pd.Categorical + nullable boolean
    flag_null = pd.Series(
        [True if i % 5 != 0 else pd.NA for i in range(n)],
        dtype="boolean",
    )
    mixed_clean = pd.DataFrame(
        {"flag": flag, "flag_null": flag_null, "tier": tier, "x_num": x_num, "target": y_clean}
    )
    mixed_scen = mixed_clean.copy()
    mixed_scen["target"] = rng.integers(0, 2, size=n)
    impact_m, no_eff_m = oracle_impact(
        clean_df=mixed_clean,
        scenario_df=mixed_scen,
        target="target",
        seed=41,
    )
    assert impact_m > 0.15
    assert no_eff_m is False


def test_oracle_impact_binary_target_contract() -> None:
    rng = np.random.default_rng(43)
    n = 260
    x1 = rng.normal(size=n)
    y_int = (x1 > 0).astype(int)

    clean_df = pd.DataFrame({"x1": x1, "target": y_int.astype(str)})
    scen_df = pd.DataFrame({"x1": x1, "target": rng.integers(0, 2, size=n).astype(str)})
    impact, no_effect = oracle_impact(
        clean_df=clean_df,
        scenario_df=scen_df,
        target="target",
        seed=43,
    )
    assert impact > 0.20
    assert no_effect is False

    # Reject semantic strings without silent coercion
    semantic_df = pd.DataFrame({"x1": x1, "target": np.where(y_int == 1, ">50K", "<=50K")})
    with pytest.raises(ValueError, match="unsupported label"):
        oracle_impact(clean_df=semantic_df, scenario_df=semantic_df, target="target", seed=43)

    # Reject boolean targets
    bool_target_df = pd.DataFrame({"x1": x1, "target": y_int.astype(bool)})
    with pytest.raises(ValueError, match="not boolean dtype"):
        oracle_impact(clean_df=bool_target_df, scenario_df=bool_target_df, target="target", seed=43)


def test_oracle_impact_evaluates_current_df_for_shift_and_transfer_proxy() -> None:
    ds = get_dataset("synthetic_easy")
    df = ds.load()

    shift_scen = ShiftInjector().apply(df, ds, severity="S3", seed=42)
    assert shift_scen.current_df is not None
    impact_shift, no_eff_shift = oracle_impact(
        clean_df=shift_scen.clean_df,
        scenario_df=shift_scen.df,
        target=ds.target,
        clean_model_spec=shift_scen.model_spec,
        scenario_model_spec=shift_scen.model_spec,
        seed=42,
        direction=shift_scen.direction,
        current_df=shift_scen.current_df,
    )
    assert impact_shift >= 0.02
    assert no_eff_shift is False

    proxy_scen = LeakProxyInjector().apply(df, ds, severity="S3t", seed=42)
    assert proxy_scen.current_df is not None
    impact_proxy, no_eff_proxy = oracle_impact(
        clean_df=proxy_scen.clean_df,
        scenario_df=proxy_scen.df,
        target=ds.target,
        clean_model_spec=proxy_scen.model_spec,
        scenario_model_spec=proxy_scen.model_spec,
        seed=42,
        direction=proxy_scen.direction,
        current_df=proxy_scen.current_df,
    )
    assert impact_proxy >= 0.02
    assert no_eff_proxy is False

    # Uncorrupted current_df with inflation direction remains no_effect
    _, no_eff_clean_curr = oracle_impact(
        clean_df=df,
        scenario_df=df,
        target=ds.target,
        seed=42,
        direction="inflation",
        current_df=df.copy(),
    )
    assert no_eff_clean_curr is True


def test_oracle_impact_aligns_imbalance_evaluation_population() -> None:
    ds = get_dataset("synthetic_medium")
    df = ds.load()
    imb_scen = ImbalanceInjector().apply(df, ds, severity="S2", seed=42)

    impact, no_effect = oracle_impact(
        clean_df=imb_scen.clean_df,
        scenario_df=imb_scen.df,
        target=ds.target,
        scenario_model_spec=imb_scen.model_spec,
        seed=42,
        direction=imb_scen.direction,
    )
    assert np.isfinite(impact)
    assert impact > 0.02
    assert no_effect is False


def test_oracle_aligned_imbalance_excludes_label_flipped_and_duplicate_features() -> None:
    rng = np.random.default_rng(71)
    n = 900
    x = rng.normal(size=(n, 4))
    y = (x[:, 0] + 0.5 * x[:, 1] > 0).astype(int)
    feat_cols = ["f0", "f1", "f2", "f3"]
    df = pd.DataFrame(x, columns=feat_cols)
    df["target"] = y
    spec = DatasetSpec(
        name="ln_imb_test",
        load=lambda: df.copy(),
        target="target",
        positive="1",
        role="dev",
    )

    comp = ComposedInjector().apply(
        df,
        spec,
        severity="",
        seed=71,
        params={
            "injections": [
                {"label": "label_noise", "severity": "S3"},
                {"label": "imbalance", "severity": "S2"},
            ]
        },
    )
    tr = comp.df[comp.df["split"] == "train"]
    te = comp.df[comp.df["split"] == "test"]
    eval_idx = _select_aligned_imbalance_eval_indices(
        clean_df=comp.clean_df,
        clean_y=comp.clean_df["target"].to_numpy(dtype=int),
        X_scen_tr=tr[feat_cols],
        y_scen_te=te["target"].to_numpy(dtype=int),
        feature_cols=feat_cols,
        seed=71,
    )
    assert eval_idx is not None
    eval_feat_hashes = set(
        pd.util.hash_pandas_object(comp.clean_df.iloc[eval_idx][feat_cols], index=False).tolist()
    )
    tr_feat_hashes = set(pd.util.hash_pandas_object(tr[feat_cols], index=False).tolist())
    assert eval_feat_hashes.isdisjoint(tr_feat_hashes)

    impact, no_effect = oracle_impact(
        clean_df=comp.clean_df,
        scenario_df=comp.df,
        target="target",
        scenario_model_spec=comp.model_spec,
        seed=71,
        direction=comp.direction,
    )
    assert np.isfinite(impact)
    assert isinstance(no_effect, bool)

    # Duplicate feature vectors with differing targets: any copy seen in training
    # must exclude all matching feature vectors from aligned evaluation.
    dup_df = pd.DataFrame(
        {
            "f0": np.repeat(rng.normal(size=120), 4),
            "f1": np.repeat(rng.normal(size=120), 4),
            "target": np.tile([0, 1, 0, 1], 120),
        }
    )
    dup_spec = DatasetSpec(name="dup_feat", load=lambda: dup_df.copy(), target="target", role="dev")
    dup_imb = ImbalanceInjector().apply(dup_df, dup_spec, severity="S2", seed=72)
    dup_tr = dup_imb.df[dup_imb.df["split"] == "train"]
    dup_te = dup_imb.df[dup_imb.df["split"] == "test"]
    dup_eval_idx = _select_aligned_imbalance_eval_indices(
        clean_df=dup_imb.clean_df,
        clean_y=dup_imb.clean_df["target"].to_numpy(dtype=int),
        X_scen_tr=dup_tr[["f0", "f1"]],
        y_scen_te=dup_te["target"].to_numpy(dtype=int),
        feature_cols=["f0", "f1"],
        seed=72,
    )
    if dup_eval_idx is not None:
        d_eval_h = set(
            pd.util.hash_pandas_object(
                dup_imb.clean_df.iloc[dup_eval_idx][["f0", "f1"]], index=False
            ).tolist()
        )
        d_tr_h = set(pd.util.hash_pandas_object(dup_tr[["f0", "f1"]], index=False).tolist())
        assert d_eval_h.isdisjoint(d_tr_h)

    # Non-RangeIndex + duplicate index DataFrame must evaluate cleanly without errors
    non_range_df = df.copy()
    non_range_df.index = pd.Index([500 + (i // 2) * 10 for i in range(len(df))])
    nr_spec = DatasetSpec(
        name="non_range", load=lambda: non_range_df.copy(), target="target", role="dev"
    )
    nr_scen = ImbalanceInjector().apply(non_range_df, nr_spec, severity="S2", seed=73)
    imp_nr, _ = oracle_impact(
        clean_df=nr_scen.clean_df,
        scenario_df=nr_scen.df,
        target="target",
        scenario_model_spec=nr_scen.model_spec,
        seed=73,
        direction=nr_scen.direction,
    )
    assert np.isfinite(imp_nr)


def test_oracle_impact_mixed_type_object_categorical_columns() -> None:
    rng = np.random.default_rng(79)
    n = 360
    mix_tokens = np.array([1, "two", 3, "four"], dtype=object)
    mix_col = rng.choice(mix_tokens, size=n)
    mix_with_missing = np.array(
        [1, "two", 3, None, np.nan] * (n // 5),
        dtype=object,
    )
    x_num = rng.normal(size=n)
    y_clean = np.array([1 if v in (1, "two") else 0 for v in mix_col], dtype=int)

    clean_df = pd.DataFrame(
        {
            "mix_cat": pd.Series(mix_col, dtype=object),
            "mix_missing": pd.Series(mix_with_missing, dtype=object),
            "ord_str": pd.Series(rng.choice(["alpha", "beta", None], size=n), dtype=object),
            "x_num": x_num,
            "target": y_clean,
        }
    )
    scen_df = clean_df.copy()
    scen_df["target"] = rng.integers(0, 2, size=n)

    impact, no_effect = oracle_impact(
        clean_df=clean_df,
        scenario_df=scen_df,
        target="target",
        seed=79,
    )
    assert impact > 0.25
    assert no_effect is False


def test_oracle_impact_transfer_proxy_and_negative_holdout_inflation() -> None:
    ds = get_dataset("synthetic_easy")
    df = ds.load()

    # 1. Ordinary positive holdout inflation (without current_df)
    px_s3 = LeakProxyInjector().apply(df, ds, severity="S3", seed=81)
    imp_s3, no_eff_s3 = oracle_impact(
        clean_df=px_s3.clean_df,
        scenario_df=px_s3.df,
        target=ds.target,
        clean_model_spec=px_s3.model_spec,
        scenario_model_spec=px_s3.model_spec,
        seed=81,
        direction=px_s3.direction,
    )
    assert imp_s3 >= 0.02
    assert no_eff_s3 is False

    # 2. Negative holdout inflation paired with a transfer drop must NOT become positive inflation
    rng = np.random.default_rng(82)
    n = 400
    x = rng.normal(size=(n, 2))
    y = (x[:, 0] > 0).astype(int)
    clean_base = pd.DataFrame({"x0": x[:, 0], "x1": x[:, 1], "target": y})
    scen_worse = clean_base.copy()
    scen_worse["x0"] = rng.normal(size=n)  # destroy clean signal -> worse holdout than clean
    scen_worse["weak_proxy"] = y + rng.normal(scale=1.1, size=n)
    scen_worse["split"] = ["train"] * 280 + ["test"] * 120
    curr_worse = clean_base.copy()
    curr_worse["x0"] = rng.normal(size=n)
    curr_worse["weak_proxy"] = y + rng.normal(scale=5.0, size=n)

    imp_neg, no_eff_neg = oracle_impact(
        clean_df=clean_base,
        scenario_df=scen_worse,
        target="target",
        seed=82,
        direction="inflation",
        current_df=curr_worse,
    )
    assert imp_neg <= 0.0
    assert no_eff_neg is True

    # 3. Genuine transfer-proxy S3t failure
    px_s3t = LeakProxyInjector().apply(df, ds, severity="S3t", seed=83)
    imp_s3t, no_eff_s3t = oracle_impact(
        clean_df=px_s3t.clean_df,
        scenario_df=px_s3t.df,
        target=ds.target,
        clean_model_spec=px_s3t.model_spec,
        scenario_model_spec=px_s3t.model_spec,
        seed=83,
        direction=px_s3t.direction,
        current_df=px_s3t.current_df,
    )
    assert imp_s3t >= 0.02
    assert no_eff_s3t is False

    # 4. Composed distractor -> leak_proxy(S3t) retains positive inflation semantics
    comp_px = ComposedInjector().apply(
        df,
        ds,
        severity="",
        seed=84,
        params={
            "injections": [
                {"label": "missing", "severity": "S1"},
                {"label": "leak_proxy", "severity": "S3t"},
            ]
        },
    )
    imp_comp, no_eff_comp = oracle_impact(
        clean_df=comp_px.clean_df,
        scenario_df=comp_px.df,
        target=ds.target,
        clean_model_spec=comp_px.model_spec,
        scenario_model_spec=comp_px.model_spec,
        seed=84,
        direction=comp_px.direction,
        current_df=comp_px.current_df,
    )
    assert imp_comp >= 0.02
    assert no_eff_comp is False


def test_oracle_and_core_feature_type_consistency_with_declared_categoricals() -> None:
    from types import SimpleNamespace

    from modelroot.assessment.reference_panel import _get_col_types

    rng = np.random.default_rng(91)
    n = 320

    # 1. Default Credit-like fixture: numeric-string categorical codes + continuous numerics
    sex = rng.choice(["1", "2"], size=n)
    education = rng.choice(["1", "2", "3", "4", "5"], size=n)
    marriage = rng.choice(["0", "1", "2", "3"], size=n)
    limit_bal = rng.normal(60000, 15000, size=n)
    age = rng.integers(22, 68, size=n)
    pay_0 = rng.choice([-2, -1, 0, 1, 2], size=n)
    score_str = np.where(rng.uniform(size=n) < 0.1, "", np.round(rng.normal(size=n), 3).astype(str))
    y_dc = ((sex == "2") & (education == "1") & (limit_bal > 50000)).astype(int)

    dc_df = pd.DataFrame(
        {
            "LIMIT_BAL": limit_bal,
            "SEX": pd.Series(sex, dtype=object),
            "EDUCATION": pd.Series(education, dtype=object),
            "MARRIAGE": pd.Series(marriage, dtype=object),
            "AGE": age,
            "PAY_0": pay_0,
            "score_str": pd.Series(score_str, dtype=object),
            "default_payment_next_month": y_dc,
        }
    )
    dc_feats = [c for c in dc_df.columns if c != "default_payment_next_month"]
    declared_dc_cats = ("SEX", "EDUCATION", "MARRIAGE")

    oracle_dc_types = _infer_col_types(dc_df, dc_feats, categorical_columns=declared_dc_cats)
    core_dc_types = _get_col_types(
        SimpleNamespace(X_train=dc_df[dc_feats]),  # type: ignore[arg-type]
        categorical_columns=declared_dc_cats,
    )
    assert oracle_dc_types == core_dc_types
    assert oracle_dc_types["SEX"] == "categorical"
    assert oracle_dc_types["EDUCATION"] == "categorical"
    assert oracle_dc_types["MARRIAGE"] == "categorical"
    assert oracle_dc_types["LIMIT_BAL"] == "numeric"
    assert oracle_dc_types["AGE"] == "numeric"
    assert oracle_dc_types["PAY_0"] == "numeric"
    assert oracle_dc_types["score_str"] == "numeric"

    # Without categorical_columns, score_str stays numeric (no global string->categorical heuristic)
    oracle_no_meta = _infer_col_types(dc_df, ["LIMIT_BAL", "score_str"])
    assert oracle_no_meta == {"LIMIT_BAL": "numeric", "score_str": "numeric"}

    # Oracle impact runs cleanly on Default Credit dev fixture with declared categoricals
    dc_scen = dc_df.copy()
    dc_scen["default_payment_next_month"] = rng.integers(0, 2, size=n)
    impact_dc, no_eff_dc = oracle_impact(
        clean_df=dc_df,
        scenario_df=dc_scen,
        target="default_payment_next_month",
        seed=91,
        categorical_columns=declared_dc_cats,
    )
    assert impact_dc > 0.10
    assert no_eff_dc is False

    # 2. Adult-like schema check (categorical + numeric + missing values; no held-out fitting)
    adult_fix = pd.DataFrame(
        {
            "age": [39.0, 50.0, 38.0],
            "workclass": pd.Series(["State-gov", np.nan, "Private"], dtype=object),
            "education_num": [13.0, 13.0, 9.0],
            "native_country": pd.Series(["United-States", np.nan, "United-States"], dtype=object),
        }
    )
    adult_feats = list(adult_fix.columns)
    adult_cats = ("workclass", "native_country")
    oracle_adult = _infer_col_types(adult_fix, adult_feats, categorical_columns=adult_cats)
    core_adult = _get_col_types(
        SimpleNamespace(X_train=adult_fix),  # type: ignore[arg-type]
        categorical_columns=adult_cats,
    )
    assert oracle_adult == core_adult
    assert int(adult_fix["workclass"].isna().sum()) == 1

    # 3. Covertype-like schema check (categorical decoded codes + continuous; no held-out fitting)
    cov_fix = pd.DataFrame(
        {
            "Elevation": [2596.0, 2804.0, 2650.0],
            "wilderness_area": pd.Series(["area_1", "area_2", "area_1"], dtype=object),
            "soil_type": pd.Series(["soil_02", "soil_10", "soil_29"], dtype=object),
        }
    )
    cov_feats = list(cov_fix.columns)
    cov_cats = ("wilderness_area", "soil_type")
    assert _infer_col_types(cov_fix, cov_feats, categorical_columns=cov_cats) == {
        "Elevation": "numeric",
        "wilderness_area": "categorical",
        "soil_type": "categorical",
    }

    # 4. Existing synthetic dataset preserves empty categorical_columns and all-numeric types
    syn_spec = get_dataset("synthetic_easy")
    assert syn_spec.categorical_columns == ()
    syn_df = syn_spec.load()
    syn_feats = [c for c in syn_df.columns if c != syn_spec.target]
    assert all(t == "numeric" for t in _infer_col_types(syn_df, syn_feats).values())
