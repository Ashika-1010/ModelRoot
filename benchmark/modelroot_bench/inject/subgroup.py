"""H4 Subgroup underperformance failure injector (M18).

Applies subgroup failure injection specified in §5-H4 and §6.3:
- Selects or creates a feature-defined subgroup segment (5%, 15%, 30% by severity).
- Corrupts labels selectively inside the slice to induce localized error degradation.
- Leaves complement performance uncorrupted.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from modelroot_bench.datasets.registry import DatasetSpec
from modelroot_bench.inject.base import InjectedScenario, Injector
from modelroot_bench.scenario import GroundTruth, InjectedFailure

SEVERITY_CONFIG: dict[str, dict[str, float]] = {
    "S1": {"slice_fraction": 0.30, "error_prob": 0.45},
    "S2": {"slice_fraction": 0.20, "error_prob": 0.65},
    "S3": {"slice_fraction": 0.15, "error_prob": 0.85},
}


class SubgroupInjector(Injector):
    """Injects localized underperformance into a specific subgroup slice."""

    def apply(
        self,
        df: pd.DataFrame,
        dataset_spec: DatasetSpec,
        severity: str,
        seed: int,
        model_spec: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> InjectedScenario:
        rng = np.random.default_rng(seed)
        df_out = df.copy()
        clean_df = df.copy()

        cfg = SEVERITY_CONFIG.get(severity, SEVERITY_CONFIG["S2"])
        target_col = dataset_spec.target

        # Select a localized categorical slice matching target prevalence, or inject user_segment.
        # Avoid selecting broad majority categories (e.g., >35-40% share) that fail to form
        # a localized underperforming subgroup.
        target_frac = float(cfg["slice_fraction"])
        min_share = 0.05
        max_share = min(0.40, target_frac + 0.15)
        n_rows = len(df_out)
        min_count = max(10, min(120, int(0.05 * n_rows))) if n_rows >= 400 else 10

        declared_cats = set(dataset_spec.categorical_columns)
        cat_cols = [
            c
            for c in df_out.columns
            if c not in (target_col, "split")
            and (c in declared_cats or df_out[c].dtype in (object, "category"))
            and df_out[c].nunique(dropna=True) >= 2
        ]

        best_candidate: tuple[float, str, Any] | None = None
        for col in cat_cols:
            counts = df_out[col].value_counts(dropna=True)
            for val, cnt_raw in counts.items():
                cnt = int(cnt_raw)
                share = cnt / n_rows if n_rows > 0 else 0.0
                if cnt >= min_count and min_share <= share <= max_share:
                    dist = abs(share - target_frac)
                    if best_candidate is None or dist < best_candidate[0]:
                        best_candidate = (dist, col, val)

        if best_candidate is not None:
            _, seg_col, chosen_val = best_candidate
            mask = (df_out[seg_col] == chosen_val).to_numpy()
        else:
            # Inject a clean localized categorical segment feature
            seg_col = "user_segment"
            n_slice = max(35, int(n_rows * target_frac))
            n_slice = min(n_slice, max(1, n_rows - 1))
            seg_vals = np.array(["control"] * n_rows, dtype=object)
            slice_indices = rng.choice(n_rows, size=n_slice, replace=False)
            seg_vals[slice_indices] = "underperforming"
            df_out[seg_col] = seg_vals
            clean_df[seg_col] = seg_vals
            mask = seg_vals == "underperforming"

        # Corrupt labels inside the subgroup slice
        y = df_out[target_col].to_numpy().copy()
        slice_idx = np.where(mask)[0]

        flip_mask = rng.uniform(0.0, 1.0, size=len(slice_idx)) < cfg["error_prob"]
        to_flip = slice_idx[flip_mask]
        # Binary target flip (0 -> 1, 1 -> 0)
        y[to_flip] = 1 - y[to_flip]
        df_out[target_col] = y

        final_spec = (
            model_spec
            if model_spec is not None
            else {"algorithm": "random_forest", "params": {"n_estimators": 50, "max_depth": 10}}
        )

        gt = GroundTruth(
            injected=[InjectedFailure(label="subgroup", severity=severity)],
            impact=0.08,
            no_effect=False,
        )

        return InjectedScenario(
            df=df_out,
            model_spec=final_spec,
            ground_truth=gt,
            clean_df=clean_df,
            metadata={"sensitive_columns": [seg_col]},
        )
