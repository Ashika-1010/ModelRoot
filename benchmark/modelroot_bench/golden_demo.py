"""M21 Golden Demo dataset generation and scenario runner.

Demonstrates canonical ModelRoot Batch 6 engine integration under compound failure modes:
- Total rows: ~2,600 (1,200 train, 800 holdout, 600 current).
- Class balance: ~8% positive class (triggers H2 imbalance distortion).
- Model: High-capacity DecisionTree (fast and transparent capacity grid evaluation).
- Leakage: Identifier leakage via integer customer_id correlated with target (triggers H3b).
- Subgroup: Controlled subgroup segment with ~60 train rows and 18 holdout rows (< slice_min_n=30),
  which yields inconclusive or not_triggered on holdout due to underpowered sample size.
- Shift: Current data drawn from same generating distribution (H5 not_triggered or rejected).
- Holdout: Identical generating distribution (no holdout confounder downgrade).
- Marginal Effects: Multi-type failure evaluation under compound scenarios.

Target diagnosis outcomes:
- Overfitting: supported
- Imbalance distortion: supported
- Identifier leakage: supported
- Shift: not_triggered or rejected
- Subgroup: inconclusive
"""

from __future__ import annotations

import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from modelroot.engine.pipeline import diagnose
from modelroot.schemas.common import Algorithm, SplitMode
from modelroot.schemas.config import AnalysisConfig, ModelSpec, SplitConfig
from modelroot.schemas.result import AnalysisResult


@dataclass
class GoldenDemoData:
    df_combined: pd.DataFrame
    df_train: pd.DataFrame
    df_holdout: pd.DataFrame
    df_current: pd.DataFrame


def generate_golden_demo_data(seed: int = 0) -> GoldenDemoData:
    """Generate synthetic customer dataset conforming to M21 golden demo specification."""
    rng = np.random.default_rng(seed)

    n_train = 1200
    n_holdout = 800
    n_current = 600
    n_total = n_train + n_holdout + n_current

    # Customer-like features
    tenure = rng.integers(1, 72, size=n_total)
    monthly_charges = np.round(rng.uniform(20.0, 120.0, size=n_total), 1)
    support_calls = rng.integers(0, 10, size=n_total)
    contract = rng.choice(
        ["month-to-month", "one-year", "two-year"], size=n_total, p=[0.55, 0.25, 0.20]
    )
    internet_service = rng.choice(["dsl", "fiber_optic", "no"], size=n_total, p=[0.40, 0.45, 0.15])
    region = rng.choice(
        ["north", "south", "east", "west"], size=n_total, p=[0.25, 0.25, 0.25, 0.25]
    )

    # 8 numeric noise features (discrete values to prevent spurious drift in string CSV mode)
    noise_features = {f"noise_{i:02d}": rng.integers(-10, 11, size=n_total) for i in range(8)}

    # Base logistic propensity targeting ~8% positive rate
    z = (
        -3.2
        + 0.03 * (monthly_charges - 60.0)
        - 0.04 * (tenure - 24.0)
        + 0.25 * (support_calls - 2.0)
        + 0.40 * (contract == "month-to-month").astype(float)
        + 0.30 * (internet_service == "fiber_optic").astype(float)
    )
    p = 1.0 / (1.0 + np.exp(-z))
    y = (rng.uniform(0, 1, size=n_total) < p).astype(int)

    # Subgroup segment (e.g. niche plan): ~5% of training (60 rows) and exactly 18 holdout rows.
    # Categorical representation ensures slice enumeration, and holdout n=18 < slice_min_n (30)
    # forces H4 holdout confirmation to return Status.inconclusive.
    subgroup_flag = np.array(["standard"] * n_total, dtype=object)
    # Assign 60 rows in train (indices 0..1199)
    train_sg_idx = rng.choice(n_train, size=60, replace=False)
    subgroup_flag[train_sg_idx] = "niche"
    # Assign exactly 18 rows in holdout (indices 1200..1999)
    ho_sg_idx = 1200 + rng.choice(n_holdout, size=18, replace=False)
    subgroup_flag[ho_sg_idx] = "niche"
    # Assign ~30 rows in current (indices 2000..2599)
    cur_sg_idx = 2000 + rng.choice(n_current, size=30, replace=False)
    subgroup_flag[cur_sg_idx] = "niche"

    # In train, elevate subgroup positive rate and noise before ID generation
    for idx in train_sg_idx:
        y[idx] = 1 if rng.uniform(0, 1) < 0.85 else 0

    # Identifier leakage: customer_id sorted partially by label (row correlation / predictive ID)
    sort_keys = y * 2000 + rng.integers(0, 3000, size=n_total)
    perm = np.argsort(sort_keys)
    customer_id = np.empty(n_total, dtype=int)
    customer_id[perm] = np.arange(n_total)

    # Split column
    split_col = np.array(["train"] * n_train + ["holdout"] * n_holdout + ["current"] * n_current)

    df_dict: dict[str, Any] = {
        "customer_id": customer_id,
        "tenure": tenure,
        "monthly_charges": monthly_charges,
        "support_calls": support_calls,
        "contract": contract,
        "internet_service": internet_service,
        "region": region,
        "niche_plan": subgroup_flag,
        "split": split_col,
        "churn": y,
    }
    df_dict.update(noise_features)

    df_all = pd.DataFrame(df_dict)

    # Controlled R5-style subgroup ambiguity in training only:
    # Pair 5 negative-label rows with 5 positive-label rows inside the 60 training niche rows
    # using shared feature profiles so even the high-capacity tree cannot achieve zero training
    # errors on this subgroup, enabling training discovery without leaking into holdout.
    feature_cols = [c for c in df_all.columns if c not in ("split", "churn")]
    pos_sg = [int(idx) for idx in train_sg_idx if int(df_all.loc[int(idx), "churn"]) == 1]
    neg_sg = [int(idx) for idx in train_sg_idx if int(df_all.loc[int(idx), "churn"]) == 0]
    for k in range(min(5, len(pos_sg), len(neg_sg))):
        df_all.loc[neg_sg[k], feature_cols] = df_all.loc[pos_sg[k], feature_cols]

    df_train = df_all[df_all["split"] == "train"].drop(columns=["split"]).reset_index(drop=True)
    df_holdout = df_all[df_all["split"] == "holdout"].drop(columns=["split"]).reset_index(drop=True)
    df_current = df_all[df_all["split"] == "current"].drop(columns=["split"]).reset_index(drop=True)

    return GoldenDemoData(
        df_combined=df_all,
        df_train=df_train,
        df_holdout=df_holdout,
        df_current=df_current,
    )


def run_golden_demo(seed: int = 0) -> tuple[AnalysisResult, float]:
    """Run full ModelRoot diagnosis on the golden demo scenario."""
    t0 = time.monotonic()
    demo_data = generate_golden_demo_data(seed=seed)

    with tempfile.TemporaryDirectory() as tmp_dir:
        train_path = Path(tmp_dir) / "train.csv"
        ho_path = Path(tmp_dir) / "holdout.csv"
        cur_path = Path(tmp_dir) / "current.csv"

        demo_data.df_train.to_csv(train_path, index=False)
        demo_data.df_holdout.to_csv(ho_path, index=False)
        demo_data.df_current.to_csv(cur_path, index=False)

        # High-capacity tree model (e.g. DecisionTree with deep trees)
        model_spec = ModelSpec(
            algorithm=Algorithm.decision_tree,
            params={"max_depth": 15, "min_samples_leaf": 1},
        )

        config = AnalysisConfig(
            data_path=train_path,
            split=SplitConfig(mode=SplitMode.test_file, test_path=ho_path),
            current_path=cur_path,
            target="churn",
            positive_class="1",
            model_spec=model_spec,
            seed=seed,
            budget_s=120,
            run_experiments=True,
        )

        result = diagnose(config)

    runtime_s = time.monotonic() - t0
    return result, runtime_s
