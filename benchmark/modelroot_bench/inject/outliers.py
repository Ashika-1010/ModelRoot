"""Outlier distractor injector (M22).

Injects extreme numeric outliers into continuous/numeric feature columns while
preserving non-numeric categoricals, boolean flags, target labels, and splits.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from modelroot.utils.seeds import SeedManager

from modelroot_bench.datasets.registry import DatasetSpec
from modelroot_bench.inject.base import InjectedScenario, Injector
from modelroot_bench.scenario import GroundTruth

SEVERITY_CONFIGS: dict[str, dict[str, float]] = {
    "S1": {"row_frac": 0.01, "scale_std": 5.0},
    "S2": {"row_frac": 0.03, "scale_std": 8.0},
    "S3": {"row_frac": 0.05, "scale_std": 12.0},
}


class OutliersInjector(Injector):
    """Injects heavy-tailed numeric feature outliers as a distractor scenario."""

    def apply(
        self,
        df: pd.DataFrame,
        dataset_spec: DatasetSpec,
        severity: str,
        seed: int,
        model_spec: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> InjectedScenario:
        params = params or {}
        inj_seed = SeedManager(seed).spawn("inject:outliers")
        rng = np.random.default_rng(inj_seed)

        cfg = SEVERITY_CONFIGS.get(severity, SEVERITY_CONFIGS["S2"])
        row_frac = float(params.get("row_frac", cfg["row_frac"]))
        scale_std = float(params.get("scale_std", cfg["scale_std"]))
        if not (0.0 <= row_frac <= 0.5):
            raise ValueError(f"row_frac must be in [0.0, 0.5], got {row_frac}.")

        clean_df = df.copy()
        df_out = df.copy()
        target_col = dataset_spec.target

        num_cols = [
            c
            for c in df_out.columns
            if c not in (target_col, "split")
            and pd.api.types.is_numeric_dtype(df_out[c])
            and not pd.api.types.is_bool_dtype(df_out[c])
        ]

        n_rows = len(df_out)
        if num_cols and n_rows > 0 and row_frac > 0.0:
            n_pick = max(1, min(len(num_cols), max(1, (len(num_cols) + 1) // 2)))
            chosen_cols = list(rng.choice(num_cols, size=n_pick, replace=False))
            n_outlier_rows = max(1, min(n_rows, round(n_rows * row_frac)))

            for col in chosen_cols:
                vals = pd.to_numeric(df_out[col], errors="coerce").astype(float)
                col_std = float(vals.std(skipna=True))
                if not np.isfinite(col_std) or col_std == 0.0:
                    col_std = 1.0

                row_idx = rng.choice(n_rows, size=n_outlier_rows, replace=False)
                signs = rng.choice(np.array([-1.0, 1.0]), size=n_outlier_rows)
                magnitudes = rng.uniform(scale_std, scale_std * 1.5, size=n_outlier_rows)
                vals.iloc[row_idx] = vals.iloc[row_idx].fillna(0.0) + signs * magnitudes * col_std
                df_out[col] = vals

        final_spec = (
            model_spec
            if model_spec is not None
            else {"algorithm": "random_forest", "params": {"n_estimators": 50, "max_depth": 8}}
        )

        gt = GroundTruth(
            injected=[],
            distractors=["outliers"],
            impact=0.0,
            no_effect=False,
            expected_subtypes={},
        )

        return InjectedScenario(
            df=df_out,
            model_spec=final_spec,
            ground_truth=gt,
            clean_df=clean_df,
            direction="degradation",
            metadata={},
        )
