"""Tests for M21 Golden Demo integration."""

from __future__ import annotations

import pytest
from modelroot.engine.postprocess import (
    HOLDOUT_CONFOUNDER_CAVEAT_PREFIX,
    MARGINAL_EFFECTS_DISCLOSURE_TEXT,
)
from modelroot.schemas.common import Status

from modelroot_bench.golden_demo import generate_golden_demo_data, run_golden_demo


def test_generate_golden_demo_data() -> None:
    """Validate shape, columns, and partition integrity of golden demo data."""
    data = generate_golden_demo_data(seed=0)

    assert len(data.df_train) == 1200
    assert len(data.df_holdout) == 800
    assert len(data.df_current) == 600
    assert len(data.df_combined) == 2600

    # Required feature and target columns
    required_cols = {
        "customer_id",
        "tenure",
        "monthly_charges",
        "support_calls",
        "contract",
        "internet_service",
        "region",
        "niche_plan",
        "churn",
    }
    assert required_cols.issubset(set(data.df_train.columns))

    # Low positive rate (imbalance scenario)
    mean_y = data.df_train["churn"].mean()
    assert 0.04 <= mean_y <= 0.25

    # Controlled subgroup counts (~60 train, exactly 18 holdout)
    assert int((data.df_train["niche_plan"] == "niche").sum()) == 60
    assert int((data.df_holdout["niche_plan"] == "niche").sum()) == 18


@pytest.mark.slow
def test_golden_demo_e2e() -> None:
    """Run full golden demo diagnosis and verify all M21 roadmap acceptance criteria."""
    result, runtime_s = run_golden_demo(seed=0)

    assert result.status == "completed"
    assert runtime_s < 120.0

    hyp_map = {h.id: h for h in result.hypotheses}

    # H1 overfitting is supported (no spurious train-holdout confounder downgrade)
    assert "h1-overfitting" in hyp_map
    assert hyp_map["h1-overfitting"].status == Status.supported
    assert hyp_map["h1-overfitting"].effect is not None
    assert not any(
        c.startswith(HOLDOUT_CONFOUNDER_CAVEAT_PREFIX) for c in hyp_map["h1-overfitting"].caveats
    )

    # H2 imbalance distortion is supported due to low base rate
    assert "h2-imbalance-distortion" in hyp_map
    assert hyp_map["h2-imbalance-distortion"].status == Status.supported

    # H3b identifier leakage is supported due to customer_id correlation
    assert "leakage_identifier" in hyp_map
    assert hyp_map["leakage_identifier"].status == Status.supported
    assert hyp_map["leakage_identifier"].effect is not None

    # H5 shift is evaluated and not supported (same generating distribution as train)
    assert "h5-shift" in hyp_map
    assert hyp_map["h5-shift"].status in (Status.not_triggered, Status.rejected)

    # Subgroup H4 reaches holdout validation and returns inconclusive (n=18 < 30)
    assert "h4-subgroup" in hyp_map
    assert hyp_map["h4-subgroup"].status == Status.inconclusive

    # No false holdout confounder warning
    assert not any("distribution shift detected" in w for w in result.warnings)

    # Marginal-effects disclosure triggered naturally for overfitting + identifier leakage
    assert MARGINAL_EFFECTS_DISCLOSURE_TEXT in result.warnings
    assert MARGINAL_EFFECTS_DISCLOSURE_TEXT in hyp_map["h1-overfitting"].caveats
    assert MARGINAL_EFFECTS_DISCLOSURE_TEXT in hyp_map["leakage_identifier"].caveats
    assert MARGINAL_EFFECTS_DISCLOSURE_TEXT not in hyp_map["h2-imbalance-distortion"].caveats
