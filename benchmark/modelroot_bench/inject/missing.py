"""Missing-value distractor injector (M22).

Injects MCAR missing values (``NaN``) across feature columns while preserving
column compatibility, split assignments, and at least two observed values per
feature column.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from modelroot.utils.seeds import SeedManager

from modelroot_bench.datasets.registry import DatasetSpec
from modelroot_bench.inject.base import InjectedScenario, Injector
from modelroot_bench.scenario import GroundTruth

SEVERITY_MISSING_RATES: dict[str, float] = {
    "S1": 0.05,
    "S2": 0.15,
    "S3": 0.30,
}


class MissingInjector(Injector):
    """Injects random feature missingness as a distractor scenario."""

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
        inj_seed = SeedManager(seed).spawn("inject:missing")
        rng = np.random.default_rng(inj_seed)

        rate = float(params.get("missing_rate", SEVERITY_MISSING_RATES.get(severity, 0.15)))
        if not (0.0 <= rate < 0.9):
            raise ValueError(f"missing_rate must be in [0.0, 0.9), got {rate}.")

        clean_df = df.copy()
        df_out = df.copy()
        target_col = dataset_spec.target
        feature_cols = [c for c in df_out.columns if c not in (target_col, "split")]

        n_rows = len(df_out)
        train_idx = (
            np.where((df_out["split"] == "train").to_numpy())[0]
            if "split" in df_out.columns
            else np.arange(n_rows)
        )

        for col in feature_cols:
            series = df_out[col]
            if pd.api.types.is_bool_dtype(series) or isinstance(
                series.dtype, pd.CategoricalDtype
            ):
                df_out[col] = series.astype(object)
            elif pd.api.types.is_integer_dtype(series):
                df_out[col] = series.astype(float)

            mask = rng.uniform(0.0, 1.0, size=n_rows) < rate

            # Never wipe out every observed value in a column or its train split
            observed_train = train_idx[~pd.isna(df_out[col].iloc[train_idx]).to_numpy()]
            kept_train = [idx for idx in observed_train if not mask[idx]]
            if len(kept_train) < min(2, len(observed_train)):
                for restore_idx in observed_train[: min(2, len(observed_train))]:
                    mask[restore_idx] = False

            df_out.loc[mask, col] = np.nan

        final_spec = (
            model_spec
            if model_spec is not None
            else {"algorithm": "random_forest", "params": {"n_estimators": 50, "max_depth": 8}}
        )

        gt = GroundTruth(
            injected=[],
            distractors=["missing"],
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
