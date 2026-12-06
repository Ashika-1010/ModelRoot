"""Unit and survival tests for M22 ComposedInjector (Stage 2B.1)."""

from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from modelroot.config.thresholds import Thresholds
from modelroot.engine.pipeline import _prepare
from modelroot.hypotheses.base import HypothesisContext
from modelroot.hypotheses.imbalance import ImbalanceHypothesis
from modelroot.hypotheses.leakage import (
    LeakageDuplicateHypothesis,
    LeakageIdentifierHypothesis,
    LeakageTargetProxyHypothesis,
)
from modelroot.hypotheses.overfitting import OverfittingHypothesis
from modelroot.hypotheses.shift import ShiftHypothesis
from modelroot.hypotheses.subgroup import SubgroupHypothesis
from modelroot.schemas.common import SplitMode, Status
from modelroot.schemas.config import AnalysisConfig
from modelroot.utils.seeds import SeedManager

import modelroot_bench.inject as inject_mod
from modelroot_bench.datasets.registry import DatasetSpec
from modelroot_bench.inject import ComposedInjector, get_injector, list_injectors
from modelroot_bench.inject.base import InjectedScenario, Injector
from modelroot_bench.scenario import GroundTruth, InjectedFailure, InjectionSpec


def _make_signal_dataset(
    n: int = 1500,
    seed: int = 1,
    with_segment: bool = False,
) -> tuple[pd.DataFrame, DatasetSpec]:
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=n)
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = (x0 + 0.6 * x1 - 0.3 * x2 + rng.normal(scale=0.8, size=n) > 0).astype(int)
    data: dict[str, Any] = {"f0": x0, "f1": x1, "f2": x2}
    if with_segment:
        data["segment"] = rng.choice(["a", "b"], size=n)
    data["target"] = y
    df = pd.DataFrame(data)
    spec = DatasetSpec(
        name="tiny_compose_signal",
        load=lambda: df.copy(),
        target="target",
        positive="1",
        role="dev",
        description="Tiny offline signal fixture for composition tests",
    )
    return df, spec


def _prepare_ctx(scen: InjectedScenario, seed: int = 42) -> HypothesisContext:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "data.csv"
        scen.df.to_csv(p, index=False)
        cp: str | None = None
        if scen.current_df is not None:
            cp_p = Path(td) / "current.csv"
            scen.current_df.to_csv(cp_p, index=False)
            cp = str(cp_p)
        split_kw: dict[str, Any] = (
            {"mode": SplitMode.split_column, "split_column": "split"}
            if "split" in scen.df.columns
            else {"mode": SplitMode.single_file, "test_size": 0.25}
        )
        cfg = AnalysisConfig(
            data_path=str(p),
            target="target",
            positive_class="1",
            split=split_kw,
            model_spec=scen.model_spec,
            seed=seed,
            budget_s=60,
            current_path=cp,
            metadata=scen.metadata,
        )
        prep = _prepare(cfg)
    return HypothesisContext(
        split=prep.split,
        baseline_run=prep.baseline_run,
        config=cfg,
        col_types=prep.col_types,
        seeds=prep.sm,
        thresholds=Thresholds(),
    )


def _eval_subgroup_oof(ctx: HypothesisContext) -> Status:
    # Omit in-sample train_pred so SubgroupHypothesis uses its 5-fold OOF discovery path.
    oof_brun = SimpleNamespace(
        adapter=ctx.baseline_run.adapter,
        holdout_pred=ctx.baseline_run.holdout_pred,
        train_pred=None,
        oof_predictions=None,
        metrics=ctx.baseline_run.metrics,
    )
    ctx_sg = HypothesisContext(
        split=ctx.split,
        baseline_run=oof_brun,
        config=ctx.config,
        col_types=ctx.col_types,
        seeds=ctx.seeds,
        thresholds=ctx.thresholds,
    )
    sg = SubgroupHypothesis()
    trig = sg.trigger(ctx_sg)
    if not trig.fired:
        return Status.not_triggered
    return sg.evaluate(ctx_sg, trig, [])[0].status


def test_compose_registered_in_registry_and_conforms_to_protocol() -> None:
    names = list_injectors()
    assert "compose" in names
    assert "composed" in names
    comp = get_injector("compose")
    assert isinstance(comp, Injector)
    assert isinstance(comp, ComposedInjector)
    assert isinstance(get_injector("composed"), ComposedInjector)


def test_compose_imbalance_before_overfitting_survival() -> None:
    """Verify imbalance -> overfitting preserves both minority ratio and overfitting gap."""
    df, spec = _make_signal_dataset(n=1500, seed=10)
    original = df.copy()

    scen = get_injector("compose").apply(
        df=df,
        dataset_spec=spec,
        severity="",
        seed=42,
        params={
            "injections": [
                {"label": "imbalance", "severity": "S1"},
                {"label": "overfitting", "severity": "S2"},
            ]
        },
    )

    pd.testing.assert_frame_equal(df, original)
    pd.testing.assert_frame_equal(scen.clean_df, original)
    assert [(f.label, f.severity) for f in scen.ground_truth.injected] == [
        ("imbalance", "S1"),
        ("overfitting", "S2"),
    ]
    assert scen.ground_truth.expected_subtypes == {
        "imbalance:distortion": True,
        "imbalance:harm": True,
    }
    assert scen.ground_truth.impact == 0.0
    assert scen.ground_truth.no_effect is False
    assert scen.direction == "degradation"

    tr = scen.df[scen.df["split"] == "train"]
    ho = scen.df[scen.df["split"] == "test"]
    assert len(tr) == 400
    assert len(ho) >= 200
    assert sum(c.startswith("noise_") for c in scen.df.columns) == 30
    assert scen.model_spec["params"]["min_samples_leaf"] == 1
    assert float(tr["target"].value_counts(normalize=True).min()) <= 0.20

    ctx = _prepare_ctx(scen, seed=42)
    imb_trig = ImbalanceHypothesis().trigger(ctx)
    of_trig = OverfittingHypothesis().trigger(ctx)
    assert imb_trig.fired is True
    assert float(imb_trig.values["minority_share"]) <= Thresholds().minority_share
    assert of_trig.fired is True
    assert float(of_trig.values["gap"]) >= Thresholds().gap


def test_compose_subgroup_before_overfitting_survival() -> None:
    """Verify subgroup -> overfitting preserves both subgroup confirmation and overfitting gap."""
    df, spec = _make_signal_dataset(n=1500, seed=11)

    scen = get_injector("compose").apply(
        df=df,
        dataset_spec=spec,
        severity="",
        seed=42,
        params={
            "injections": [
                {"label": "subgroup", "severity": "S2"},
                {"label": "overfitting", "severity": "S2"},
            ]
        },
    )

    assert [(f.label, f.severity) for f in scen.ground_truth.injected] == [
        ("subgroup", "S2"),
        ("overfitting", "S2"),
    ]
    assert scen.metadata.get("sensitive_columns") == ["user_segment"]
    assert sum(c.startswith("noise_") for c in scen.df.columns) == 30

    ctx = _prepare_ctx(scen, seed=42)
    of_trig = OverfittingHypothesis().trigger(ctx)
    assert of_trig.fired is True
    assert float(of_trig.values["gap"]) >= Thresholds().gap
    assert _eval_subgroup_oof(ctx) == Status.supported


def test_compose_subgroup_before_shift_survival() -> None:
    """Verify subgroup -> shift preserves current_df, schema, subgroup error, and drift."""
    df, spec = _make_signal_dataset(n=1500, seed=12)

    scen = ComposedInjector().apply(
        df=df,
        dataset_spec=spec,
        severity="",
        seed=17,
        params={
            "injections": [
                InjectionSpec(
                    label="subgroup",
                    severity="S2",
                    expected_subtypes={"subgroup": True},
                ),
                InjectionSpec(
                    label="shift",
                    severity="S2",
                    expected_subtypes={"shift": True},
                ),
            ]
        },
    )

    assert [(f.label, f.severity) for f in scen.ground_truth.injected] == [
        ("subgroup", "S2"),
        ("shift", "S2"),
    ]
    assert scen.ground_truth.expected_subtypes == {"subgroup": True, "shift": True}
    assert scen.current_df is not None
    assert "split" not in scen.current_df.columns
    assert set(scen.df.columns) == set(scen.current_df.columns)
    assert scen.metadata.get("sensitive_columns") == ["user_segment"]

    ctx = _prepare_ctx(scen, seed=17)
    sh = ShiftHypothesis()
    assert sh.applicable(ctx).applicable is True
    sh_trig = sh.trigger(ctx)
    assert sh_trig.fired is True
    assert float(sh_trig.values["domain_auc"]) >= Thresholds().drift_auc_min
    assert _eval_subgroup_oof(ctx) == Status.supported


@pytest.mark.parametrize(
    ("first_spec", "expected_check"),
    [
        ({"label": "imbalance", "severity": "S1"}, "imbalance"),
        ({"label": "overfitting", "severity": "S2"}, "overfitting"),
        ({"label": "leakage:target_proxy", "severity": "S2"}, "proxy"),
    ],
)
def test_compose_with_leak_duplicate_survival(
    first_spec: dict[str, Any],
    expected_check: str,
) -> None:
    """Verify supported injectors before leakage:duplicate preserve both effects."""
    df, spec = _make_signal_dataset(n=1500, seed=13)
    scen = get_injector("compose").apply(
        df=df,
        dataset_spec=spec,
        severity="",
        seed=42,
        params={"injections": [first_spec, {"label": "leakage:duplicate", "severity": "S2"}]},
    )

    ctx = _prepare_ctx(scen, seed=42)
    ld_trig = LeakageDuplicateHypothesis().trigger(ctx)
    assert ld_trig.fired is True
    assert float(ld_trig.values["dup_fraction"]) >= 0.08

    if expected_check == "imbalance":
        assert ImbalanceHypothesis().trigger(ctx).fired is True
    elif expected_check == "overfitting":
        assert OverfittingHypothesis().trigger(ctx).fired is True
    else:
        lp_trig = LeakageTargetProxyHypothesis().trigger(ctx)
        assert lp_trig.fired is True


def test_compose_leakage_before_subgroup_survival() -> None:
    """Verify leakage:identifier -> subgroup and leakage:target_proxy -> subgroup survive."""
    df, spec = _make_signal_dataset(n=1500, seed=14)

    # 1. leakage:identifier -> subgroup
    scen_id = get_injector("compose").apply(
        df=df,
        dataset_spec=spec,
        severity="",
        seed=42,
        params={
            "injections": [
                {"label": "leakage:identifier", "severity": "S2"},
                {"label": "subgroup", "severity": "S2"},
            ]
        },
    )
    assert scen_id.direction == "degradation"
    ctx_id = _prepare_ctx(scen_id, seed=42)
    li_trig = LeakageIdentifierHypothesis().trigger(ctx_id)
    assert li_trig.fired is True
    assert int(li_trig.values["s2_count"]) >= 1
    assert _eval_subgroup_oof(ctx_id) == Status.supported

    # 2. leakage:target_proxy -> subgroup
    scen_px = get_injector("compose").apply(
        df=df,
        dataset_spec=spec,
        severity="",
        seed=42,
        params={
            "injections": [
                {"label": "leakage:target_proxy", "severity": "S2"},
                {"label": "subgroup", "severity": "S2"},
            ]
        },
    )
    assert scen_px.direction == "degradation"
    ctx_px = _prepare_ctx(scen_px, seed=42)
    lp_trig = LeakageTargetProxyHypothesis().trigger(ctx_px)
    assert lp_trig.fired is True
    assert _eval_subgroup_oof(ctx_px) == Status.supported


def test_compose_mixed_and_all_inflation_direction_aggregation() -> None:
    """Verify inflation is returned iff every injected failure has direction='inflation'."""
    df, spec = _make_signal_dataset(n=1000, seed=15)

    all_inf = get_injector("compose").apply(
        df=df,
        dataset_spec=spec,
        severity="",
        seed=42,
        params={
            "injections": [
                {"label": "leak_proxy", "severity": "S2"},
                {"label": "leak_duplicate", "severity": "S2"},
            ]
        },
    )
    assert all_inf.direction == "inflation"
    assert all_inf.ground_truth.impact == 0.0
    assert all_inf.ground_truth.no_effect is False

    mixed = get_injector("compose").apply(
        df=df,
        dataset_spec=spec,
        severity="",
        seed=42,
        params={
            "injections": [
                {"label": "leak_proxy", "severity": "S2"},
                {"label": "subgroup", "severity": "S2"},
            ]
        },
    )
    assert mixed.direction == "degradation"
    assert mixed.ground_truth.impact == 0.0
    assert mixed.ground_truth.no_effect is False


@pytest.mark.parametrize(
    "order",
    [
        [{"label": "hard_negative_strong"}, {"label": "hard_negative_highcard"}],
        [{"label": "hard_negative_highcard"}, {"label": "hard_negative_strong"}],
    ],
)
def test_compose_hard_negatives_compatible_in_both_orders(order: list[dict[str, Any]]) -> None:
    """Verify compatible hard-negative injectors compose cleanly in either order."""
    df, spec = _make_signal_dataset(n=800, seed=16)
    scen = get_injector("compose").apply(
        df=df,
        dataset_spec=spec,
        severity="",
        seed=42,
        params={"injections": order},
    )
    assert scen.ground_truth.injected == []
    assert scen.ground_truth.distractors == ["high_cardinality_token"]
    assert scen.ground_truth.expected_subtypes == {
        "leakage:duplicate": False,
        "leakage:identifier": False,
    }
    assert "token" in scen.df.columns
    assert "strong_pred" in scen.df.columns
    assert set(scen.df["split"].unique()) == {"train", "test"}


def test_compose_determinism_with_identical_seeds() -> None:
    df, spec = _make_signal_dataset(n=800, seed=3)
    inj = get_injector("compose")
    params = {
        "injections": [
            {"label": "imbalance", "severity": "S1"},
            {"label": "overfitting", "severity": "S2"},
        ]
    }

    scen1 = inj.apply(df, spec, severity="", seed=123, params=params)
    scen2 = inj.apply(df, spec, severity="", seed=123, params=params)

    pd.testing.assert_frame_equal(scen1.df, scen2.df)
    pd.testing.assert_frame_equal(scen1.clean_df, scen2.clean_df)
    assert scen1.model_spec == scen2.model_spec
    assert scen1.ground_truth == scen2.ground_truth
    assert scen1.metadata == scen2.metadata
    assert scen1.direction == scen2.direction


def test_compose_order_immutability_metadata_distractors_subtypes_and_seeds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify execution order, df/params immutability, clean_df, seeds, and merging."""
    call_log: list[tuple[str, list[str], int]] = []

    class SpyFirstInjector(Injector):
        def apply(
            self,
            df: pd.DataFrame,
            dataset_spec: DatasetSpec,
            severity: str,
            seed: int,
            model_spec: dict[str, Any] | None = None,
            params: dict[str, Any] | None = None,
        ) -> InjectedScenario:
            call_log.append(("first", list(df.columns), seed))
            # Mutate received df and params in-place to verify caller isolation
            if params and isinstance(params.get("nested_param"), dict):
                params["nested_param"]["mutated"] = True
            out = df.copy()
            out["step1_col"] = 1.0
            df["in_place_mutation"] = 999.0
            corrupted_clean = df.iloc[:5].copy()
            return InjectedScenario(
                df=out,
                model_spec={"algorithm": "decision_tree", "params": {"max_depth": 10}},
                ground_truth=GroundTruth(
                    injected=[InjectedFailure(label="overfitting", severity=severity)],
                    distractors=["Label_Noise"],
                    expected_subtypes={"sub_a": True},
                ),
                clean_df=corrupted_clean,
                direction="inflation",
                metadata={
                    "sensitive_columns": ["segment", "age"],
                    "tag": "shared",
                    "nested": {"a": 1, "shared_inner": "ok"},
                },
            )

    class SpySecondInjector(Injector):
        def apply(
            self,
            df: pd.DataFrame,
            dataset_spec: DatasetSpec,
            severity: str,
            seed: int,
            model_spec: dict[str, Any] | None = None,
            params: dict[str, Any] | None = None,
        ) -> InjectedScenario:
            call_log.append(("second", list(df.columns), seed))
            assert "step1_col" in df.columns
            assert "in_place_mutation" not in df.columns
            assert model_spec == {"algorithm": "decision_tree", "params": {"max_depth": 10}}
            out = df.copy()
            out["step2_col"] = 2.0
            return InjectedScenario(
                df=out,
                model_spec=model_spec,
                ground_truth=GroundTruth(
                    injected=[InjectedFailure(label="leakage:identifier", severity=severity)],
                    distractors=["label_noise", "missing"],
                    expected_subtypes={"sub_a": True, "sub_b": True},
                ),
                clean_df=out.copy(),
                direction="inflation",
                metadata={
                    "sensitive_columns": ["age", "region"],
                    "unavailable_at_inference": ["proxy", "proxy"],
                    "tag": "shared",
                    "nested": {"b": 2, "shared_inner": "ok"},
                },
            )

    monkeypatch.setitem(inject_mod._INJECTORS, "spy_first", SpyFirstInjector)
    monkeypatch.setitem(inject_mod._INJECTORS, "spy_second", SpySecondInjector)

    df, spec = _make_signal_dataset(n=100, seed=4, with_segment=True)
    original = df.copy()
    nested_param = {"mutated": False}

    scen = ComposedInjector().apply(
        df=df,
        dataset_spec=spec,
        severity="",
        seed=77,
        params={
            "injections": [
                {
                    "label": "spy_first",
                    "severity": "S1",
                    "params": {"nested_param": nested_param},
                    "expected_subtypes": {"custom_1": True},
                },
                {"label": "spy_second", "severity": "S2", "expected_subtypes": {"custom_2": False}},
            ]
        },
    )

    assert nested_param == {"mutated": False}
    pd.testing.assert_frame_equal(df, original)
    pd.testing.assert_frame_equal(scen.clean_df, original)
    assert [entry[0] for entry in call_log] == ["first", "second"]

    sm = SeedManager(77)
    assert call_log[0][2] == sm.spawn("compose:0:spy_first")
    assert call_log[1][2] == sm.spawn("compose:1:spy_second")
    assert call_log[0][2] != call_log[1][2]
    assert "step2_col" in scen.df.columns

    assert [(f.label, f.severity) for f in scen.ground_truth.injected] == [
        ("overfitting", "S1"),
        ("leakage:identifier", "S2"),
    ]
    assert scen.ground_truth.distractors == ["Label_Noise", "missing"]
    assert scen.ground_truth.expected_subtypes == {
        "sub_a": True,
        "custom_1": True,
        "sub_b": True,
        "custom_2": False,
    }
    assert scen.metadata["sensitive_columns"] == ["segment", "age", "region"]
    assert scen.metadata["unavailable_at_inference"] == ["proxy"]
    assert scen.metadata["tag"] == "shared"
    assert scen.metadata["nested"] == {"a": 1, "shared_inner": "ok", "b": 2}
    assert scen.direction == "inflation"


def test_compose_rejects_conflicting_metadata_types_and_expected_subtypes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _make_spy(
        meta: dict[str, Any],
        gt_subtypes: dict[str, bool],
        label_out: str,
    ) -> type[Injector]:
        class _Spy(Injector):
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
                        injected=[InjectedFailure(label=label_out, severity=severity)],
                        expected_subtypes=gt_subtypes,
                    ),
                    clean_df=df.copy(),
                    metadata=meta,
                )

        return _Spy

    df, spec = _make_signal_dataset(n=100, seed=9)

    monkeypatch.setitem(
        inject_mod._INJECTORS, "c_meta1", _make_spy({"source": "a"}, {}, "overfitting")
    )
    monkeypatch.setitem(
        inject_mod._INJECTORS, "c_meta2", _make_spy({"source": "b"}, {}, "subgroup")
    )
    with pytest.raises(ValueError, match="Conflicting metadata for key 'source'"):
        ComposedInjector().apply(
            df,
            spec,
            severity="",
            seed=0,
            params={"injections": [{"label": "c_meta1"}, {"label": "c_meta2"}]},
        )

    # Type mismatch: list vs string, and bool vs int
    monkeypatch.setitem(
        inject_mod._INJECTORS, "c_type1", _make_spy({"k": ["a"]}, {}, "overfitting")
    )
    monkeypatch.setitem(inject_mod._INJECTORS, "c_type2", _make_spy({"k": "a"}, {}, "subgroup"))
    with pytest.raises(ValueError, match="Conflicting metadata for key 'k'"):
        ComposedInjector().apply(
            df,
            spec,
            severity="",
            seed=0,
            params={"injections": [{"label": "c_type1"}, {"label": "c_type2"}]},
        )

    monkeypatch.setitem(
        inject_mod._INJECTORS, "c_bool", _make_spy({"flag": True}, {}, "overfitting")
    )
    monkeypatch.setitem(inject_mod._INJECTORS, "c_int", _make_spy({"flag": 1}, {}, "subgroup"))
    with pytest.raises(ValueError, match="Conflicting metadata for key 'flag'"):
        ComposedInjector().apply(
            df,
            spec,
            severity="",
            seed=0,
            params={"injections": [{"label": "c_bool"}, {"label": "c_int"}]},
        )

    # Conflicting nested mapping metadata
    monkeypatch.setitem(
        inject_mod._INJECTORS,
        "c_nest1",
        _make_spy({"nested": {"threshold": 0.1}}, {}, "overfitting"),
    )
    monkeypatch.setitem(
        inject_mod._INJECTORS,
        "c_nest2",
        _make_spy({"nested": {"threshold": 0.2}}, {}, "subgroup"),
    )
    with pytest.raises(ValueError, match="Conflicting metadata for key 'nested.threshold'"):
        ComposedInjector().apply(
            df,
            spec,
            severity="",
            seed=0,
            params={"injections": [{"label": "c_nest1"}, {"label": "c_nest2"}]},
        )

    # Conflicting component GroundTruth.expected_subtypes
    monkeypatch.setitem(
        inject_mod._INJECTORS,
        "c_sub1",
        _make_spy({}, {"imbalance:harm": True}, "overfitting"),
    )
    monkeypatch.setitem(
        inject_mod._INJECTORS,
        "c_sub2",
        _make_spy({}, {"imbalance:harm": False}, "subgroup"),
    )
    msg = "Conflicting expected_subtypes value for 'imbalance:harm'"
    with pytest.raises(ValueError, match=msg):
        ComposedInjector().apply(
            df,
            spec,
            severity="",
            seed=0,
            params={"injections": [{"label": "c_sub1"}, {"label": "c_sub2"}]},
        )

    # Conflicting InjectionSpec.expected_subtypes vs component output
    with pytest.raises(ValueError, match=msg):
        ComposedInjector().apply(
            df,
            spec,
            severity="",
            seed=0,
            params={
                "injections": [
                    {"label": "c_sub1", "expected_subtypes": {"imbalance:harm": False}},
                    {"label": "c_meta2"},
                ]
            },
        )


def test_compose_runtime_integrity_checks_for_current_df_and_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify runtime guards for dropped/mismatched current_df and broken splits."""

    class CurrentOwnerSpy(Injector):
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
                ground_truth=GroundTruth(injected=[InjectedFailure(label="shift", severity="S1")]),
                clean_df=df.copy(),
                current_df=df.copy(),
            )

    class AddColDropCurrSpy(Injector):
        def apply(
            self,
            df: pd.DataFrame,
            dataset_spec: DatasetSpec,
            severity: str,
            seed: int,
            model_spec: dict[str, Any] | None = None,
            params: dict[str, Any] | None = None,
        ) -> InjectedScenario:
            out = df.copy()
            out["new_feat"] = 1.0
            return InjectedScenario(
                df=out,
                model_spec=model_spec or {},
                ground_truth=GroundTruth(
                    injected=[InjectedFailure(label="subgroup", severity="S1")]
                ),
                clean_df=df.copy(),
                current_df=None,
            )

    class KeepIncompleteCurrSpy(Injector):
        def apply(
            self,
            df: pd.DataFrame,
            dataset_spec: DatasetSpec,
            severity: str,
            seed: int,
            model_spec: dict[str, Any] | None = None,
            params: dict[str, Any] | None = None,
        ) -> InjectedScenario:
            out = df.copy()
            out["extra_col_missing_in_curr"] = 1.0
            return InjectedScenario(
                df=out,
                model_spec=model_spec or {},
                ground_truth=GroundTruth(
                    injected=[InjectedFailure(label="subgroup", severity="S1")]
                ),
                clean_df=df.copy(),
                current_df=df.copy(),
            )

    class SingleClassSplitSpy(Injector):
        def apply(
            self,
            df: pd.DataFrame,
            dataset_spec: DatasetSpec,
            severity: str,
            seed: int,
            model_spec: dict[str, Any] | None = None,
            params: dict[str, Any] | None = None,
        ) -> InjectedScenario:
            out = df.copy()
            out["split"] = ["train"] * (len(out) // 2) + ["test"] * (len(out) - len(out) // 2)
            out.loc[out["split"] == "train", dataset_spec.target] = 0
            return InjectedScenario(
                df=out,
                model_spec=model_spec or {},
                ground_truth=GroundTruth(
                    injected=[InjectedFailure(label="subgroup", severity="S1")]
                ),
                clean_df=df.copy(),
            )

    monkeypatch.setitem(inject_mod._INJECTORS, "spy_curr_owner", CurrentOwnerSpy)
    monkeypatch.setitem(inject_mod._INJECTORS, "spy_drop_curr", AddColDropCurrSpy)
    monkeypatch.setitem(inject_mod._INJECTORS, "spy_bad_curr", KeepIncompleteCurrSpy)
    monkeypatch.setitem(inject_mod._INJECTORS, "spy_single_cls", SingleClassSplitSpy)

    df, spec = _make_signal_dataset(n=100, seed=18)

    with pytest.raises(ValueError, match="did not preserve earlier current_df"):
        ComposedInjector().apply(
            df,
            spec,
            severity="",
            seed=0,
            params={"injections": [{"label": "spy_curr_owner"}, {"label": "spy_drop_curr"}]},
        )

    with pytest.raises(ValueError, match="current_df is missing feature columns"):
        ComposedInjector().apply(
            df,
            spec,
            severity="",
            seed=0,
            params={"injections": [{"label": "spy_curr_owner"}, {"label": "spy_bad_curr"}]},
        )

    with pytest.raises(ValueError, match="fewer than 2 target classes"):
        ComposedInjector().apply(
            df,
            spec,
            severity="",
            seed=0,
            params={
                "injections": [{"label": "subgroup", "severity": "S1"}, {"label": "spy_single_cls"}]
            },
        )


def test_compose_validation_rejects_malformed_and_incompatible_combinations() -> None:
    df, spec = _make_signal_dataset(n=300, seed=5)
    inj = get_injector("compose")

    # Malformed top-level params
    with pytest.raises(ValueError, match="requires component specs"):
        inj.apply(df, spec, severity="", seed=0, params=None)
    with pytest.raises(ValueError, match="must be a list/sequence"):
        inj.apply(df, spec, severity="", seed=0, params={"injections": "overfitting"})
    with pytest.raises(ValueError, match="Invalid injection specification"):
        inj.apply(df, spec, severity="", seed=0, params={"injections": [123, 456]})

    invalid_cases: list[tuple[str, list[dict[str, Any]]]] = [
        ("at least 2", []),
        ("at least 2", [{"label": "overfitting", "severity": "S1"}]),
        (
            "Nested 'compose'",
            [{"label": "overfitting", "severity": "S1"}, {"label": "compose"}],
        ),
        (
            "Nested 'compose'",
            [{"label": "overfitting", "severity": "S1"}, {"label": "composed"}],
        ),
        (
            "Clean control",
            [{"label": "clean_control"}, {"label": "overfitting", "severity": "S1"}],
        ),
        (
            "Clean control",
            [{"label": "clean"}, {"label": "subgroup", "severity": "S1"}],
        ),
        (
            "hard_negative_separable",
            [{"label": "hard_negative_separable"}, {"label": "hard_negative_highcard"}],
        ),
        (
            "Hard-negative injectors cannot be mixed",
            [{"label": "hard_negative_highcard"}, {"label": "overfitting", "severity": "S1"}],
        ),
        (
            "Duplicate canonical",
            [
                {"label": "leak_proxy", "severity": "S1"},
                {"label": "leakage:target_proxy", "severity": "S2"},
            ],
        ),
        (
            "each own current_df",
            [{"label": "leak_proxy", "severity": "S3t"}, {"label": "shift", "severity": "S2"}],
        ),
        (
            "each own current_df",
            [
                {"label": "leak_proxy", "severity": "S2", "params": {"transfer": True}},
                {"label": "shift", "severity": "S2"},
            ],
        ),
        (
            "cannot run after split-creating",
            [{"label": "overfitting", "severity": "S2"}, {"label": "shift", "severity": "S2"}],
        ),
        (
            "cannot run after split-creating",
            [{"label": "leak_proxy", "severity": "S2"}, {"label": "shift", "severity": "S2"}],
        ),
        (
            "produces current_df",
            [{"label": "shift", "severity": "S2"}, {"label": "subgroup", "severity": "S2"}],
        ),
        (
            "produces current_df",
            [{"label": "leak_proxy", "severity": "S3t"}, {"label": "subgroup", "severity": "S2"}],
        ),
        (
            "cannot run after 'leakage:duplicate'",
            [
                {"label": "leak_duplicate", "severity": "S2"},
                {"label": "overfitting", "severity": "S2"},
            ],
        ),
        (
            "cannot run after 'leakage:duplicate'",
            [
                {"label": "leak_duplicate", "severity": "S2"},
                {"label": "subgroup", "severity": "S2"},
            ],
        ),
        (
            "cannot run after 'overfitting'",
            [{"label": "overfitting", "severity": "S2"}, {"label": "imbalance", "severity": "S1"}],
        ),
        (
            "'subgroup' and 'imbalance' cannot be composed",
            [{"label": "subgroup", "severity": "S2"}, {"label": "imbalance", "severity": "S1"}],
        ),
        (
            "'subgroup' and 'imbalance' cannot be composed",
            [{"label": "imbalance", "severity": "S1"}, {"label": "subgroup", "severity": "S2"}],
        ),
        (
            "'subgroup' and 'imbalance' cannot be composed",
            [
                {"label": "subgroup", "severity": "S2"},
                {"label": "imbalance", "severity": "S1"},
                {"label": "overfitting", "severity": "S2"},
            ],
        ),
        (
            "'subgroup' cannot run after 'overfitting'",
            [{"label": "overfitting", "severity": "S2"}, {"label": "subgroup", "severity": "S2"}],
        ),
        (
            "cannot run after 'leakage:identifier'",
            [
                {"label": "leakage:identifier", "severity": "S2"},
                {"label": "imbalance", "severity": "S1"},
            ],
        ),
        (
            "cannot run after 'leakage:identifier'",
            [
                {"label": "leakage:identifier", "severity": "S2"},
                {"label": "overfitting", "severity": "S2"},
            ],
        ),
        (
            "cannot run with 'overfitting'",
            [
                {"label": "overfitting", "severity": "S2"},
                {"label": "leakage:identifier", "severity": "S2"},
            ],
        ),
        (
            "cannot run with 'imbalance'",
            [
                {"label": "imbalance", "severity": "S1"},
                {"label": "leakage:identifier", "severity": "S2"},
            ],
        ),
        (
            "cannot run after 'subgroup'",
            [
                {"label": "subgroup", "severity": "S2"},
                {"label": "leakage:identifier", "severity": "S2"},
            ],
        ),
        (
            "cannot run after 'leakage:target_proxy'",
            [
                {"label": "leakage:target_proxy", "severity": "S3"},
                {"label": "leakage:identifier", "severity": "S2"},
            ],
        ),
        (
            "cannot be composed with 'overfitting'",
            [
                {"label": "leakage:target_proxy", "severity": "S2"},
                {"label": "overfitting", "severity": "S2"},
            ],
        ),
        (
            "cannot be composed with 'imbalance'",
            [
                {"label": "imbalance", "severity": "S1"},
                {"label": "leakage:target_proxy", "severity": "S3"},
            ],
        ),
        (
            "cannot run after 'subgroup'",
            [
                {"label": "subgroup", "severity": "S2"},
                {"label": "leakage:target_proxy", "severity": "S2"},
            ],
        ),
    ]

    for expected_msg, inj_list in invalid_cases:
        with pytest.raises(ValueError, match=expected_msg):
            inj.apply(df, spec, severity="", seed=0, params={"injections": inj_list})


def test_compose_propagates_component_exceptions(monkeypatch: pytest.MonkeyPatch) -> None:
    class FailingInjector(Injector):
        def apply(
            self,
            df: pd.DataFrame,
            dataset_spec: DatasetSpec,
            severity: str,
            seed: int,
            model_spec: dict[str, Any] | None = None,
            params: dict[str, Any] | None = None,
        ) -> InjectedScenario:
            raise RuntimeError("synthetic component failure")

    monkeypatch.setitem(inject_mod._INJECTORS, "spy_fail", FailingInjector)
    df, spec = _make_signal_dataset(n=200, seed=6)

    with pytest.raises(RuntimeError, match="synthetic component failure"):
        ComposedInjector().apply(
            df,
            spec,
            severity="",
            seed=0,
            params={
                "injections": [
                    {"label": "subgroup", "severity": "S1"},
                    {"label": "spy_fail", "severity": ""},
                ]
            },
        )
