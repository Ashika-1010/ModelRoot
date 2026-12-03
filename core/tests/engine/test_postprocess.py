"""Targeted tests for M21 Engine Post-Processing (Holdout Confounder & Marginal Effects)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from modelroot.config.thresholds import Thresholds
from modelroot.data.split import SplitData
from modelroot.engine.postprocess import (
    HOLDOUT_CONFOUNDER_CAVEAT_PREFIX,
    MARGINAL_EFFECTS_DISCLOSURE_TEXT,
    run_postprocessing,
)
from modelroot.experiments.budget import BudgetTracker
from modelroot.schemas.common import Algorithm, HypothesisType, RulesProfile, SplitMode, Status
from modelroot.schemas.config import AnalysisConfig, Metadata, ModelSpec, SplitConfig
from modelroot.schemas.hypothesis import Decision, EffectResult, HypothesisResult, TriggerResult


def _make_dummy_split(
    train_X: pd.DataFrame,
    train_y: pd.Series,
    ho_X: pd.DataFrame,
    ho_y: pd.Series,
) -> SplitData:
    return SplitData(
        X_train=train_X,
        y_train=train_y,
        X_holdout=ho_X,
        y_holdout=ho_y,
        X_current=None,
        y_current=None,
        orig_index_train=pd.Index(range(len(train_X))),
        orig_index_holdout=pd.Index(range(len(ho_X))),
        split_fingerprint="dummy_fingerprint",
        warnings=[],
    )


def _make_hyp_result(
    hyp_id: str,
    hyp_type: HypothesisType,
    status: Status,
    subtype: str | None = None,
    has_effect: bool = True,
    delta: float = 0.08,
) -> HypothesisResult:
    eff = (
        EffectResult(
            metric="accuracy",
            baseline=0.75,
            intervention=0.75 + delta,
            delta=delta,
            ci_low=delta - 0.02,
            ci_high=delta + 0.02,
            n=200,
        )
        if has_effect
        else None
    )
    return HypothesisResult(
        id=hyp_id,
        type=hyp_type,
        subtype=subtype,
        status=status,
        evidence_strength=0.85,
        trigger=TriggerResult(fired=True, rule_id="T1"),
        decision=Decision(rule_id="D1", rule_text="rule text", rules_profile=RulesProfile.full),
        effect=eff,
        caveats=[],
    )


def _make_config(split_mode: SplitMode = SplitMode.test_file) -> AnalysisConfig:
    if split_mode == SplitMode.test_file:
        split_cfg = SplitConfig(mode=split_mode, test_path=Path("dummy_test.csv"))
    elif split_mode == SplitMode.split_column:
        split_cfg = SplitConfig(mode=split_mode, split_column="split")
    else:
        split_cfg = SplitConfig(mode=split_mode)
    return AnalysisConfig(
        data_path=Path("dummy_train.csv"),
        target="target",
        positive_class="1",
        split=split_cfg,
        model_spec=ModelSpec(algorithm=Algorithm.random_forest, params={}),
        seed=42,
    )


class TestHoldoutConfounderPostprocessing:
    """Tests for holdout distribution shift confounder detection and status downgrade."""

    def test_no_supported_holdout_hypotheses_skips_check(self) -> None:
        # Only rejected or non-holdout hypotheses
        results = [
            _make_hyp_result("h1", HypothesisType.overfitting, Status.rejected),
            _make_hyp_result(
                "h2",
                HypothesisType.imbalance,
                Status.supported,
                subtype="distortion",
                has_effect=False,
            ),
        ]
        rng = np.random.default_rng(42)
        tr_X = pd.DataFrame({"f1": rng.normal(0, 1, 100)})
        tr_y = pd.Series(rng.choice([0, 1], 100))
        ho_X = pd.DataFrame({"f1": rng.normal(5, 1, 100)})  # Severe drift
        ho_y = pd.Series(rng.choice([0, 1], 100))

        split = _make_dummy_split(tr_X, tr_y, ho_X, ho_y)
        cfg = _make_config()
        thresholds = Thresholds()

        post_results = run_postprocessing(results, split, cfg, thresholds)
        assert post_results[0].status == Status.rejected
        assert post_results[1].status == Status.supported  # Distortion preserved

    def test_single_file_random_split_skips_check(self) -> None:
        # In single_file mode, train-holdout drift is not evaluated because partition is random
        results = [
            _make_hyp_result("h1", HypothesisType.overfitting, Status.supported),
        ]
        rng = np.random.default_rng(42)
        tr_X = pd.DataFrame({"f1": rng.normal(0, 1, 100)})
        tr_y = pd.Series(rng.choice([0, 1], 100))
        ho_X = pd.DataFrame({"f1": rng.normal(5, 1, 100)})  # Severe shift
        ho_y = pd.Series(rng.choice([0, 1], 100))

        split = _make_dummy_split(tr_X, tr_y, ho_X, ho_y)
        cfg = _make_config(split_mode=SplitMode.single_file)
        thresholds = Thresholds()

        post_results = run_postprocessing(results, split, cfg, thresholds)
        # Status remains supported because single_file mode skips confounder check
        assert post_results[0].status == Status.supported

    def test_holdout_shift_downgrades_supported_holdout_types(self) -> None:
        # Severe shift between train and holdout
        rng = np.random.default_rng(42)
        tr_X = pd.DataFrame({"num1": rng.normal(0, 1, 150), "num2": rng.normal(0, 1, 150)})
        tr_y = pd.Series(rng.choice([0, 1], 150))
        ho_X = pd.DataFrame({"num1": rng.normal(5, 1, 150), "num2": rng.normal(5, 1, 150)})
        ho_y = pd.Series(rng.choice([0, 1], 150))

        results = [
            _make_hyp_result("h1", HypothesisType.overfitting, Status.supported),
            _make_hyp_result("h4", HypothesisType.subgroup, Status.supported),
            _make_hyp_result(
                "h3b", HypothesisType.leakage, Status.supported, subtype="identifier"
            ),  # Not holdout-based
            _make_hyp_result(
                "FW-1", HypothesisType.overfitting, Status.supported
            ),  # Framework-level
        ]

        split = _make_dummy_split(tr_X, tr_y, ho_X, ho_y)
        cfg = _make_config(split_mode=SplitMode.test_file)
        thresholds = Thresholds()
        warnings: list[str] = []

        post_results = run_postprocessing(results, split, cfg, thresholds, warnings=warnings)

        # H1 and H4 downgraded
        assert post_results[0].status == Status.weakly_supported
        assert any(HOLDOUT_CONFOUNDER_CAVEAT_PREFIX in c for c in post_results[0].caveats)

        assert post_results[1].status == Status.weakly_supported
        assert any(HOLDOUT_CONFOUNDER_CAVEAT_PREFIX in c for c in post_results[1].caveats)

        # H3b identifier leakage is structural/train-based; NOT downgraded
        assert post_results[2].status == Status.supported

        # FW-1 framework result is excluded; NOT downgraded
        assert post_results[3].status == Status.supported

        assert any("Significant train-holdout distribution shift detected" in w for w in warnings)

    def test_holdout_postprocessing_is_idempotent(self) -> None:
        # Running postprocessing twice should not duplicate caveats or re-downgrade
        rng = np.random.default_rng(42)
        tr_X = pd.DataFrame({"num1": rng.normal(0, 1, 150)})
        tr_y = pd.Series(rng.choice([0, 1], 150))
        ho_X = pd.DataFrame({"num1": rng.normal(5, 1, 150)})
        ho_y = pd.Series(rng.choice([0, 1], 150))

        results = [_make_hyp_result("h1", HypothesisType.overfitting, Status.supported)]
        split = _make_dummy_split(tr_X, tr_y, ho_X, ho_y)
        cfg = _make_config(split_mode=SplitMode.test_file)
        thresholds = Thresholds()

        pass1 = run_postprocessing(results, split, cfg, thresholds)
        pass2 = run_postprocessing(pass1, split, cfg, thresholds)

        assert pass2[0].status == Status.weakly_supported
        caveat_count = sum(1 for c in pass2[0].caveats if HOLDOUT_CONFOUNDER_CAVEAT_PREFIX in c)
        assert caveat_count == 1

    def test_budget_exhaustion_safely_skips_check(self) -> None:
        results = [_make_hyp_result("h1", HypothesisType.overfitting, Status.supported)]
        rng = np.random.default_rng(42)
        tr_X = pd.DataFrame({"num1": rng.normal(0, 1, 100)})
        tr_y = pd.Series(rng.choice([0, 1], 100))
        ho_X = pd.DataFrame({"num1": rng.normal(5, 1, 100)})
        ho_y = pd.Series(rng.choice([0, 1], 100))

        split = _make_dummy_split(tr_X, tr_y, ho_X, ho_y)
        cfg = _make_config(split_mode=SplitMode.test_file)
        thresholds = Thresholds()

        # Exhaust budget with a tiny 1ms budget and then sleep to ensure it expires

        budget = BudgetTracker(0.001)
        time.sleep(0.005)  # Ensure the 1ms budget is exceeded
        warnings: list[str] = []

        post_results = run_postprocessing(
            results, split, cfg, thresholds, budget=budget, warnings=warnings
        )
        # Status preserved
        assert post_results[0].status == Status.supported
        assert any("budget exceeded" in w for w in warnings)

    def test_numeric_string_columns_do_not_trigger_false_drift(self) -> None:
        # Regression test: CSV-loaded DataFrames store numbers as strings (object dtype).
        # Unique/high-cardinality numeric strings drawn from the same distribution must be
        # analyzed as numeric (KS + quantile PSI), not disjoint categorical string tokens.
        rng = np.random.default_rng(7)
        n_tr, n_ho = 300, 200
        # Even vs odd integer IDs in same range -> disjoint strings, identical distribution
        tr_ids = (np.arange(n_tr) * 2).astype(str)
        ho_ids = (np.arange(n_ho) * 3).astype(str)
        # High-precision continuous values as strings -> mostly unique tokens
        tr_charges = np.round(rng.uniform(20.0, 120.0, size=n_tr), 3).astype(str)
        ho_charges = np.round(rng.uniform(20.0, 120.0, size=n_ho), 3).astype(str)
        # Genuine categorical feature with same distribution
        tr_cat = rng.choice(["dsl", "fiber", "none"], size=n_tr, p=[0.4, 0.4, 0.2])
        ho_cat = rng.choice(["dsl", "fiber", "none"], size=n_ho, p=[0.4, 0.4, 0.2])

        tr_X = pd.DataFrame({"customer_id": tr_ids, "charges": tr_charges, "svc": tr_cat})
        ho_X = pd.DataFrame({"customer_id": ho_ids, "charges": ho_charges, "svc": ho_cat})
        tr_y = pd.Series(rng.choice([0, 1], size=n_tr))
        ho_y = pd.Series(rng.choice([0, 1], size=n_ho))

        results = [_make_hyp_result("h1", HypothesisType.overfitting, Status.supported)]
        split = _make_dummy_split(tr_X, tr_y, ho_X, ho_y)
        cfg = _make_config(split_mode=SplitMode.test_file)
        thresholds = Thresholds()
        warnings: list[str] = []

        # Passing explicit col_types matching _get_col_types()
        col_types = {"customer_id": "numeric", "charges": "numeric", "svc": "categorical"}
        post_results = run_postprocessing(
            results, split, cfg, thresholds, warnings=warnings, col_types=col_types
        )
        assert post_results[0].status == Status.supported
        assert not any(HOLDOUT_CONFOUNDER_CAVEAT_PREFIX in c for c in post_results[0].caveats)
        assert not any("distribution shift detected" in w for w in warnings)

        # Also verify backward-compatible fallback when col_types is omitted
        warnings_auto: list[str] = []
        post_auto = run_postprocessing(results, split, cfg, thresholds, warnings=warnings_auto)
        assert post_auto[0].status == Status.supported
        assert not any("distribution shift detected" in w for w in warnings_auto)

    def test_categorical_columns_and_declared_ids_handled_deliberately(self) -> None:
        # Categorical numeric-coded strings ("0"/"1") must remain categorical when declared
        # categorical in col_types, and declared metadata.id_columns must be excluded.
        rng = np.random.default_rng(11)
        n_tr, n_ho = 200, 200
        tr_X = pd.DataFrame(
            {
                "row_id": [f"TR_{i}" for i in range(n_tr)],
                "cat_code": rng.choice(["0", "1"], size=n_tr, p=[0.9, 0.1]),
                "num1": rng.normal(0, 1, size=n_tr).astype(str),
            }
        )
        ho_X = pd.DataFrame(
            {
                "row_id": [f"HO_{i}" for i in range(n_ho)],
                "cat_code": rng.choice(["0", "1"], size=n_ho, p=[0.1, 0.9]),  # Shifted categorical
                "num1": rng.normal(0, 1, size=n_ho).astype(str),
            }
        )
        tr_y = pd.Series(rng.choice([0, 1], size=n_tr))
        ho_y = pd.Series(rng.choice([0, 1], size=n_ho))

        results = [_make_hyp_result("h1", HypothesisType.overfitting, Status.supported)]
        split = _make_dummy_split(tr_X, tr_y, ho_X, ho_y)
        cfg = AnalysisConfig(
            data_path=Path("dummy_train.csv"),
            target="target",
            positive_class="1",
            split=SplitConfig(mode=SplitMode.test_file, test_path=Path("dummy_test.csv")),
            model_spec=ModelSpec(algorithm=Algorithm.random_forest, params={}),
            metadata=Metadata(id_columns=["row_id"]),
            seed=42,
        )
        thresholds = Thresholds()
        warnings: list[str] = []

        post_results = run_postprocessing(
            results,
            split,
            cfg,
            thresholds,
            warnings=warnings,
            col_types={"row_id": "categorical", "cat_code": "categorical", "num1": "numeric"},
        )
        assert post_results[0].status == Status.weakly_supported
        # Declared ID column was excluded, so top feature reported is cat_code (not row_id)
        assert any("top feature='cat_code'" in c for c in post_results[0].caveats)


class TestMarginalEffectsDisclosure:
    """Tests for marginal effects disclosure across multiple supported hypotheses."""

    def test_single_supported_hypothesis_no_disclosure(self) -> None:
        results = [
            _make_hyp_result("h1", HypothesisType.overfitting, Status.supported, has_effect=True),
            _make_hyp_result(
                "h2",
                HypothesisType.imbalance,
                Status.supported,
                subtype="distortion",
                has_effect=False,
            ),
        ]
        tr_X = pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0, 5.0] * 20})
        tr_y = pd.Series([0, 1] * 50)
        ho_X = pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0, 5.0] * 20})
        ho_y = pd.Series([0, 1] * 50)

        split = _make_dummy_split(tr_X, tr_y, ho_X, ho_y)
        cfg = _make_config()
        thresholds = Thresholds()
        warnings: list[str] = []

        post_results = run_postprocessing(results, split, cfg, thresholds, warnings=warnings)
        # Distortion does not count as a second independent failure with effect
        assert MARGINAL_EFFECTS_DISCLOSURE_TEXT not in warnings
        assert not any(MARGINAL_EFFECTS_DISCLOSURE_TEXT in c for c in post_results[0].caveats)

    def test_multiple_supported_types_attach_disclosure(self) -> None:
        results = [
            _make_hyp_result("h1", HypothesisType.overfitting, Status.supported, has_effect=True),
            _make_hyp_result(
                "h3b",
                HypothesisType.leakage,
                Status.supported,
                subtype="identifier",
                has_effect=True,
            ),
        ]
        tr_X = pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0, 5.0] * 20})
        tr_y = pd.Series([0, 1] * 50)
        ho_X = pd.DataFrame({"f1": [1.0, 2.0, 3.0, 4.0, 5.0] * 20})
        ho_y = pd.Series([0, 1] * 50)

        split = _make_dummy_split(tr_X, tr_y, ho_X, ho_y)
        cfg = _make_config()
        thresholds = Thresholds()
        warnings: list[str] = []

        post_results = run_postprocessing(results, split, cfg, thresholds, warnings=warnings)

        # Two distinct types (overfitting and leakage) supported with effects
        assert MARGINAL_EFFECTS_DISCLOSURE_TEXT in warnings
        assert any(MARGINAL_EFFECTS_DISCLOSURE_TEXT in c for c in post_results[0].caveats)
        assert any(MARGINAL_EFFECTS_DISCLOSURE_TEXT in c for c in post_results[1].caveats)
