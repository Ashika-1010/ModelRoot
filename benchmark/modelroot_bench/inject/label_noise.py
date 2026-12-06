"""Label-noise distractor injector (M22).

Injects uniform random symmetric label flips across the dataset without
introducing any core ModelRoot failure (H1-H5). Useful for testing false-positive
resistance as a standalone distractor or composed with failure injectors.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from modelroot.utils.seeds import SeedManager

from modelroot_bench.datasets.registry import DatasetSpec
from modelroot_bench.inject.base import InjectedScenario, Injector
from modelroot_bench.scenario import GroundTruth

SEVERITY_FLIP_RATES: dict[str, float] = {
    "S1": 0.05,
    "S2": 0.10,
    "S3": 0.20,
}


class LabelNoiseInjector(Injector):
    """Injects symmetric random binary label noise as a distractor scenario."""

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
        inj_seed = SeedManager(seed).spawn("inject:label_noise")
        rng = np.random.default_rng(inj_seed)

        flip_rate = float(params.get("flip_rate", SEVERITY_FLIP_RATES.get(severity, 0.10)))
        if not (0.0 <= flip_rate < 0.5):
            raise ValueError(f"flip_rate must be in [0.0, 0.5), got {flip_rate}.")

        clean_df = df.copy()
        df_out = df.copy()
        target_col = dataset_spec.target

        y = pd.to_numeric(df_out[target_col], errors="raise").to_numpy(dtype=int, copy=True)
        unique_vals = set(np.unique(y).tolist())
        if not unique_vals.issubset({0, 1}) or len(unique_vals) < 2:
            raise ValueError(
                "LabelNoiseInjector requires binary 0/1 target; "
                f"found classes {sorted(unique_vals)}."
            )

        flip_mask = rng.uniform(0.0, 1.0, size=len(y)) < flip_rate
        y_flipped = y.copy()
        y_flipped[flip_mask] = 1 - y_flipped[flip_mask]

        # Preserve both classes globally and inside train split when present
        if len(np.unique(y_flipped)) == 2 and (
            "split" not in df_out.columns
            or len(np.unique(y_flipped[(df_out["split"] == "train").to_numpy()])) == 2
        ):
            df_out[target_col] = y_flipped
        else:
            df_out[target_col] = y

        final_spec = (
            model_spec
            if model_spec is not None
            else {"algorithm": "random_forest", "params": {"n_estimators": 50, "max_depth": 8}}
        )

        gt = GroundTruth(
            injected=[],
            distractors=["label_noise"],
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
