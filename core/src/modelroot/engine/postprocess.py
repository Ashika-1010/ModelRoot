"""Engine post-processing: holdout confounder detection and marginal-effects disclosure (M21).

Post-processing operates on hypothesis results after all hypothesis evaluations have run
and before finalization (ranking, severity assignment, and validation).

Key responsibilities:
1. Holdout Confounder Detection:
   - Evaluates whether a significant distribution shift exists between train and holdout data.
   - Runs only when at least one supported result belonging to a holdout-based type exists.
   - Skips the check for single_file mode or when split is not split_column/test_file.
   - If significant shift is detected, downgrades applicable supported holdout-based results
     to weakly_supported with evidence and caveats.
   - Idempotent and safely handles budget exhaustion or drift errors.

2. Marginal-Effects Disclosure:
   - Identifies distinct hypothesis types that still have supported results with a non-null effect.
   - Excludes distortion-only imbalance results (since distortion is not an independent failure).
   - If at least two distinct hypothesis types are supported with effects, adds disclosure
     warning/caveat across results and analysis warnings.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from modelroot.assessment.reference_panel import _get_col_types
from modelroot.experiments.budget import BudgetExceeded, BudgetTracker
from modelroot.schemas.common import HypothesisType, SplitMode, Status
from modelroot.schemas.hypothesis import HypothesisResult
from modelroot.stats.drift import compute_drift_report

if TYPE_CHECKING:
    from modelroot.config.thresholds import Thresholds
    from modelroot.data.split import SplitData
    from modelroot.schemas.config import AnalysisConfig

logger = logging.getLogger(__name__)

#: The hypothesis types whose confirmation relies fundamentally on holdout evaluations.
#: Under M21, overfitting (H1), subgroup underperformance (H4), and target-proxy leakage (H3c)
#: are holdout-dependent. Duplicate/identifier leakage and imbalance distortion are checked
#: on training/OOF data or structural properties.
HOLDOUT_BASED_TYPES: frozenset[HypothesisType] = frozenset(
    {
        HypothesisType.overfitting,
        HypothesisType.subgroup,
        HypothesisType.leakage,  # Checked for holdout-based subtype or evaluations
    }
)

HOLDOUT_CONFOUNDER_CAVEAT_PREFIX = (
    "Holdout distribution shift detected (confounder): holdout data differs significantly "
    "from training data, reducing confidence in holdout-based confirmation. "
    "Verdict downgraded from supported to weakly_supported."
)

MARGINAL_EFFECTS_DISCLOSURE_TEXT = (
    "Multiple distinct failure mechanisms confirmed with non-null effects. "
    "Reported effects reflect marginal individual interventions; simultaneous compound "
    "effects may not be strictly additive."
)


_NUMERIC_COL_TYPES: frozenset[str] = frozenset({"numeric", "continuous", "float", "integer", "int"})


def _prepare_drift_dataframes(
    split: SplitData,
    config: AnalysisConfig,
    col_types: dict[str, str] | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalize train and holdout feature frames according to declared/inferred column types."""
    df_train = split.X_train.copy()
    df_holdout = split.X_holdout.copy()

    # Exclude declared identifier columns if present on raw split frames
    metadata = getattr(config, "metadata", None)
    declared_id_cols = (
        set(metadata.id_columns) if metadata is not None and metadata.id_columns else set()
    )
    if declared_id_cols:
        df_train = df_train[[c for c in df_train.columns if c not in declared_id_cols]]
        df_holdout = df_holdout[[c for c in df_holdout.columns if c not in declared_id_cols]]

    if len(df_train.columns) == 0 or len(df_holdout.columns) == 0:
        return df_train, df_holdout

    declared_cats = (
        list(metadata.categorical_columns)
        if metadata is not None and getattr(metadata, "categorical_columns", None)
        else None
    )
    resolved_types = (
        col_types
        if col_types is not None
        else _get_col_types(split, categorical_columns=declared_cats)
    )

    for col in df_train.columns:
        ctype = resolved_types.get(col, "").lower()
        if ctype not in _NUMERIC_COL_TYPES:
            continue

        if not pd.api.types.is_bool_dtype(df_train[col]) and not pd.api.types.is_numeric_dtype(
            df_train[col]
        ):
            df_train[col] = pd.to_numeric(df_train[col].replace("", np.nan), errors="coerce")

        if (
            col in df_holdout.columns
            and not pd.api.types.is_bool_dtype(df_holdout[col])
            and not pd.api.types.is_numeric_dtype(df_holdout[col])
        ):
            df_holdout[col] = pd.to_numeric(df_holdout[col].replace("", np.nan), errors="coerce")

    return df_train, df_holdout


def _is_holdout_based_result(result: HypothesisResult) -> bool:
    """Determine whether a hypothesis result relies on holdout evaluation for confirmation."""
    if result.id.startswith("FW-"):
        return False

    if result.type == HypothesisType.overfitting:
        return True
    if result.type == HypothesisType.subgroup:
        return True
    if result.type == HypothesisType.leakage:
        # H3c target proxy evaluates transfer on holdout/current; duplicate and identifier do not
        return result.subtype == "target_proxy"

    return False


def run_postprocessing(
    hyp_results: list[HypothesisResult],
    split: SplitData,
    config: AnalysisConfig,
    thresholds: Thresholds,
    budget: BudgetTracker | None = None,
    warnings: list[str] | None = None,
    col_types: dict[str, str] | None = None,
) -> list[HypothesisResult]:
    """Execute M21 post-processing: holdout confounder detection and marginal-effects disclosure.

    Args:
        hyp_results: List of hypothesis results evaluated by the engine.
        split: Train/holdout/current data split.
        config: Analysis configuration.
        thresholds: Decision thresholds (drift_auc_min, drift_p_max, drift_psi_min, drift_ks_min).
        budget: Optional budget tracker.
        warnings: Optional list of engine warnings to append to.
        col_types: Optional column type mapping from analysis preparation.

    Returns:
        Post-processed list of hypothesis results.
    """
    if warnings is None:
        warnings = []

    # Make a shallow copy of the list to avoid unexpected external side-effects
    updated_results = list(hyp_results)

    # -------------------------------------------------------------------------
    # 1. Holdout Confounder Detection
    # -------------------------------------------------------------------------
    updated_results = _check_holdout_confounder(
        hyp_results=updated_results,
        split=split,
        config=config,
        thresholds=thresholds,
        budget=budget,
        warnings=warnings,
        col_types=col_types,
    )

    # -------------------------------------------------------------------------
    # 2. Marginal-Effects Disclosure
    # -------------------------------------------------------------------------
    updated_results = _apply_marginal_effects_disclosure(
        hyp_results=updated_results,
        warnings=warnings,
    )

    return updated_results


def _check_holdout_confounder(
    hyp_results: list[HypothesisResult],
    split: SplitData,
    config: AnalysisConfig,
    thresholds: Thresholds,
    budget: BudgetTracker | None,
    warnings: list[str],
    col_types: dict[str, str] | None = None,
) -> list[HypothesisResult]:
    """Check for train-holdout shift and downgrade holdout-based results if detected."""
    # Find supported holdout-based results
    supported_holdout_results = [
        r for r in hyp_results if r.status == Status.supported and _is_holdout_based_result(r)
    ]

    if not supported_holdout_results:
        # No supported holdout-based hypotheses to confound; skip drift analysis
        return hyp_results

    # Skip for single_file mode (random_split) because random partitioning cannot cause
    # systematic population shift by design; any divergence is finite-sample variance.
    if config.split.mode == SplitMode.single_file:
        logger.debug("Skipping holdout confounder check: split_mode is single_file (random_split).")
        return hyp_results

    # Check budget before running drift analysis
    if budget is not None:
        try:
            budget.check()
        except BudgetExceeded as exc:
            warnings.append(f"Holdout confounder check skipped: budget exceeded ({exc}).")
            return hyp_results

    # Prepare typed training and holdout DataFrames for drift checks
    df_train, df_holdout = _prepare_drift_dataframes(
        split=split, config=config, col_types=col_types
    )

    if (
        len(df_train) == 0
        or len(df_holdout) == 0
        or len(df_train.columns) == 0
        or len(df_holdout.columns) == 0
    ):
        return hyp_results

    seed = config.seed
    target_col = config.target

    # Run drift report to compare train vs holdout
    try:
        # Use 20 permutations to balance speed and accuracy during post-processing
        report = compute_drift_report(
            df_ref=df_train,
            df_cur=df_holdout,
            target_column=target_col,
            seed=seed,
            n_permutations=20,
        )
    except BudgetExceeded as exc:
        warnings.append(f"Holdout confounder check halted: budget exceeded ({exc}).")
        return hyp_results
    except Exception as exc:
        warnings.append(
            f"Holdout confounder check failed with error: {type(exc).__name__}: {exc}. "
            "Existing hypothesis statuses preserved."
        )
        return hyp_results

    # Check M20 drift triggering conditions between train and holdout
    domain_fired = (
        report.domain_classifier.auc >= thresholds.drift_auc_min
        and report.domain_classifier.p_value < thresholds.drift_p_max
    )

    feat_fired = False
    for _feat, u in report.univariate.items():
        if u.psi >= thresholds.drift_psi_min:
            feat_fired = True
            break
        if (
            u.feature_type == "numeric"
            and u.statistic_value >= thresholds.drift_ks_min
            and u.p_value < 0.05
        ):
            feat_fired = True
            break
        if u.feature_type == "categorical" and u.p_value < 0.05 and u.psi >= 0.10:
            feat_fired = True
            break

    shift_detected = domain_fired or feat_fired

    if not shift_detected:
        # Record that confounder check was performed and clean
        logger.debug("Holdout confounder check completed: no significant train-holdout drift.")
        return hyp_results

    # Shift detected: downgrade applicable supported holdout-based results
    top_feat = report.top_drifted_features[0] if report.top_drifted_features else "unspecified"
    auc_val = report.domain_classifier.auc
    p_val = report.domain_classifier.p_value

    caveat_text = (
        f"{HOLDOUT_CONFOUNDER_CAVEAT_PREFIX} "
        f"(Train-holdout domain AUC={auc_val:.3f}, p={p_val:.3f}, top feature='{top_feat}')."
    )

    downgraded_results: list[HypothesisResult] = []
    for r in hyp_results:
        if r.status == Status.supported and _is_holdout_based_result(r):
            # Check idempotency: avoid duplicate caveat
            existing_caveats = list(r.caveats)
            if not any(c.startswith(HOLDOUT_CONFOUNDER_CAVEAT_PREFIX) for c in existing_caveats):
                existing_caveats.append(caveat_text)

            # Downgrade to weakly_supported
            # Cap evidence_strength at 0.60 to match weakly_supported conventions
            new_strength = min(r.evidence_strength, 0.60)
            updated_r = r.model_copy(
                update={
                    "status": Status.weakly_supported,
                    "evidence_strength": new_strength,
                    "caveats": existing_caveats,
                }
            )
            downgraded_results.append(updated_r)
        else:
            downgraded_results.append(r)

    warnings.append(
        f"Significant train-holdout distribution shift detected (domain AUC={auc_val:.3f}). "
        "Holdout-based hypothesis confirmations downgraded to weakly_supported."
    )

    return downgraded_results


def _apply_marginal_effects_disclosure(
    hyp_results: list[HypothesisResult],
    warnings: list[str],
) -> list[HypothesisResult]:
    """Inspect supported results and add disclosure if multiple types have effects."""
    # Find distinct hypothesis types that have supported results with non-null effects
    # Distortion-only imbalance results do not count as independent failure types with effects
    qualifying_types: set[HypothesisType] = set()

    for r in hyp_results:
        if r.id.startswith("FW-"):
            continue

        if r.status == Status.supported and r.effect is not None:
            # Exclude distortion-only imbalance results
            if r.type == HypothesisType.imbalance and r.subtype == "distortion":
                continue
            qualifying_types.add(r.type)

    if len(qualifying_types) < 2:
        return hyp_results

    # Multiple distinct failure types supported with effects: attach disclosure
    # 1. Add to analysis warnings if not already present
    if MARGINAL_EFFECTS_DISCLOSURE_TEXT not in warnings:
        warnings.append(MARGINAL_EFFECTS_DISCLOSURE_TEXT)

    # 2. Attach caveat to qualifying hypothesis results (idempotent)
    updated_results: list[HypothesisResult] = []
    for r in hyp_results:
        if r.type in qualifying_types and r.status == Status.supported and r.effect is not None:
            existing_caveats = list(r.caveats)
            if MARGINAL_EFFECTS_DISCLOSURE_TEXT not in existing_caveats:
                existing_caveats.append(MARGINAL_EFFECTS_DISCLOSURE_TEXT)
            updated_r = r.model_copy(update={"caveats": existing_caveats})
            updated_results.append(updated_r)
        else:
            updated_results.append(r)

    return updated_results
