"""Oracle impact estimation (M13).

Measures performance degradation between clean control and an injected scenario
on a held-out oracle evaluation set:
    impact = clean_metric - scenario_metric
If impact < 0.02 => no_effect = True (excluded from recall denominator per §6.2).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from modelroot.assessment.metrics import metric_fn, needs_proba
from modelroot.models.registry import get_model
from modelroot.schemas.config import ModelSpec


def _to_model_spec(spec: ModelSpec | dict[str, Any]) -> ModelSpec:
    if isinstance(spec, ModelSpec):
        return spec
    return ModelSpec.model_validate(spec)


def _coerce_binary_target(series: pd.Series, target: str) -> np.ndarray:
    """Enforce binary 0/1 (or '0'/'1' string) target values without semantic string coercion."""
    if series.isna().any():
        raise ValueError(f"Oracle target column {target!r} contains missing values.")
    if pd.api.types.is_bool_dtype(series):
        raise ValueError(
            f"Oracle target column {target!r} must use integer 0/1 (or '0'/'1' strings), "
            "not boolean dtype."
        )

    if pd.api.types.is_numeric_dtype(series):
        arr = series.to_numpy(dtype=np.float64, copy=False)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Oracle target column {target!r} contains non-finite values.")
        if not np.all((arr == 0.0) | (arr == 1.0)):
            bad = sorted({float(v) for v in arr if v not in (0.0, 1.0)})[:5]
            raise ValueError(
                f"Oracle target column {target!r} must contain only binary 0/1 values; "
                f"found {bad!r}."
            )
        return np.asarray(arr, dtype=int)

    parsed: list[int] = []
    for val in series.tolist():
        if isinstance(val, bool | np.bool_):
            raise ValueError(
                f"Oracle target column {target!r} must use integer 0/1 (or '0'/'1' strings), "
                f"found boolean value {val!r}."
            )
        if (isinstance(val, int | np.integer) and int(val) in (0, 1)) or (
            isinstance(val, float | np.floating) and np.isfinite(val) and float(val) in (0.0, 1.0)
        ):
            parsed.append(int(val))
        elif isinstance(val, str) and val.strip() in ("0", "1"):
            parsed.append(int(val.strip()))
        else:
            raise ValueError(
                f"Oracle target column {target!r} must use binary 0/1 values (or '0'/'1' strings); "
                f"found unsupported label {val!r}."
            )
    return np.asarray(parsed, dtype=int)


def _normalize_feature_frame(df: pd.DataFrame, col_types: Mapping[str, str]) -> pd.DataFrame:
    """Normalize feature dtypes so core preprocessors handle bools, categoricals, and strings."""
    out = df.copy()
    for col, ctype in col_types.items():
        if col not in out.columns:
            continue
        series = out[col]
        if ctype == "categorical":
            has_non_str = bool(series.dropna().map(lambda v: not isinstance(v, str)).any())
            if (
                bool(pd.api.types.is_bool_dtype(series))
                or isinstance(series.dtype, pd.CategoricalDtype)
                or series.dtype != object
                or has_non_str
            ):
                out[col] = pd.Series(
                    [np.nan if pd.isna(v) else str(v) for v in series.tolist()],
                    index=out.index,
                    dtype=object,
                )
        elif ctype == "numeric" and (
            not pd.api.types.is_numeric_dtype(series)
            or isinstance(series.dtype, pd.api.extensions.ExtensionDtype)
        ):
            out[col] = pd.to_numeric(series.replace("", pd.NA), errors="coerce").astype(np.float64)
    return out


def _fit_and_score(
    model_spec: ModelSpec,
    col_types: dict[str, str],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_eval: pd.DataFrame,
    y_eval: np.ndarray,
    metric: str,
    seed: int,
) -> float:
    fn = metric_fn(metric)
    use_proba = needs_proba(metric)

    X_tr_norm = _normalize_feature_frame(X_train, col_types).reset_index(drop=True)
    X_ev_norm = _normalize_feature_frame(X_eval, col_types).reset_index(drop=True)
    y_tr_series = pd.Series(y_train, index=X_tr_norm.index, dtype=int)

    adapter = get_model(model_spec, col_types, seed=seed)
    adapter.fit(X_tr_norm, y_tr_series)

    pred = np.asarray(adapter.predict(X_ev_norm))
    proba = (
        np.asarray(adapter.predict_proba(X_ev_norm))[:, 1]
        if use_proba
        else np.zeros(len(y_eval), dtype=float)
    )
    return float(fn(y_eval, pred, proba))


def _select_aligned_imbalance_eval_indices(
    clean_df: pd.DataFrame,
    clean_y: np.ndarray,
    X_scen_tr: pd.DataFrame,
    y_scen_te: np.ndarray,
    feature_cols: list[str],
    seed: int,
) -> np.ndarray | None:
    """Build a leak-free natural-prevalence evaluation index set for altered test priors.

    Disjointness is enforced strictly on feature-vector hashes (excluding target) so
    rows whose labels were flipped before imbalance injection cannot leak into oracle
    evaluation, and duplicate feature vectors seen in training are excluded completely.
    """
    if len(X_scen_tr) == 0 or len(y_scen_te) == 0:
        return None

    clean_pos_rate = float(np.mean(clean_y))
    scen_te_pos_rate = float(np.mean(y_scen_te))
    if abs(clean_pos_rate - scen_te_pos_rate) < 0.05:
        return None

    scen_tr_feats = X_scen_tr[feature_cols].reset_index(drop=True)
    clean_feats = clean_df[feature_cols].reset_index(drop=True)

    scen_hashes = set(pd.util.hash_pandas_object(scen_tr_feats, index=False).tolist())
    clean_hashes = pd.util.hash_pandas_object(clean_feats, index=False).to_numpy()
    clean_hash_set = set(clean_hashes.tolist())

    in_clean = np.fromiter(
        (h in clean_hash_set for h in scen_hashes),
        dtype=bool,
        count=len(scen_hashes),
    )
    if len(in_clean) == 0 or (int(np.sum(in_clean)) / len(in_clean)) < 0.5:
        return None

    disjoint_mask = ~np.isin(clean_hashes, list(scen_hashes))
    disjoint_idx = np.where(disjoint_mask)[0]
    if len(disjoint_idx) < 50:
        return None

    disjoint_y = clean_y[disjoint_idx]
    dis_0 = disjoint_idx[disjoint_y == 0]
    dis_1 = disjoint_idx[disjoint_y == 1]
    if len(dis_0) < 15 or len(dis_1) < 15:
        return None

    total_0 = int(np.sum(clean_y == 0))
    total_1 = int(np.sum(clean_y == 1))
    # Keep at least 20 samples per class for clean model fitting
    max_eval_0 = min(len(dis_0), max(0, total_0 - 20))
    max_eval_1 = min(len(dis_1), max(0, total_1 - 20))
    if max_eval_0 < 15 or max_eval_1 < 15:
        return None

    target_cap = min(max(200, round(len(clean_df) * 0.25)), len(clean_df) // 2)
    max_by_0 = int(max_eval_0 / max(1e-9, 1.0 - clean_pos_rate))
    max_by_1 = int(max_eval_1 / max(1e-9, clean_pos_rate))
    n_eval = min(target_cap, max_by_0, max_by_1)
    if n_eval < 50:
        return None

    n_eval_1 = min(max_eval_1, max(15, round(n_eval * clean_pos_rate)))
    n_eval_0 = min(max_eval_0, max(15, n_eval - n_eval_1))
    if n_eval_0 + n_eval_1 < 50:
        return None

    rng = np.random.default_rng(seed + 101)
    chosen_0 = rng.choice(dis_0, size=n_eval_0, replace=False)
    chosen_1 = rng.choice(dis_1, size=n_eval_1, replace=False)
    eval_idx = np.concatenate([chosen_0, chosen_1])
    rng.shuffle(eval_idx)
    return eval_idx


def _infer_col_types(
    df: pd.DataFrame,
    feature_cols: list[str],
    reference_types: dict[str, str] | None = None,
    categorical_columns: Sequence[str] | None = None,
) -> dict[str, str]:
    """Infer feature column types as ``"numeric"`` or ``"categorical"``.

    Honors explicitly declared *categorical_columns* first, mirrors
    ``modelroot.assessment.reference_panel._get_col_types`` while treating boolean
    and pandas categorical dtypes as ``"categorical"``, and preserves consistency
    with ``reference_types`` for all-missing or shared columns.
    """
    declared_cats = set(categorical_columns or ())
    col_types: dict[str, str] = {}
    for col in feature_cols:
        if col in declared_cats:
            col_types[col] = "categorical"
            continue
        series = df[col]
        is_bool = bool(pd.api.types.is_bool_dtype(series))
        is_cat_dtype = isinstance(series.dtype, pd.CategoricalDtype)
        is_num_dtype = bool(pd.api.types.is_numeric_dtype(series)) and not is_bool

        if is_cat_dtype or is_bool:
            col_types[col] = "categorical"
            continue

        non_null = series.dropna() if is_num_dtype else series.replace("", pd.NA).dropna()
        if len(non_null) == 0:
            if reference_types is not None and col in reference_types:
                col_types[col] = reference_types[col]
            elif is_num_dtype:
                col_types[col] = "numeric"
            else:
                col_types[col] = "categorical"
            continue

        if reference_types is not None and reference_types.get(col) == "categorical":
            col_types[col] = "numeric" if is_num_dtype else "categorical"
            continue

        if is_num_dtype:
            col_types[col] = "numeric"
            continue

        if non_null.map(lambda v: isinstance(v, bool | np.bool_)).all():
            col_types[col] = "categorical"
            continue

        try:
            pd.to_numeric(non_null)
            col_types[col] = "numeric"
        except (ValueError, TypeError):
            col_types[col] = "categorical"

    return col_types


def impact_from_results(
    clean_score: float,
    scenario_score: float,
    metric: str = "macro_f1",
    threshold: float = 0.02,
    direction: str = "degradation",
) -> tuple[float, bool]:
    """Compute direction-aware performance impact and no_effect flag.

    For 'degradation':
        For higher-is-better metrics, degradation is clean_score - scenario_score.
        For lower-is-better metrics, degradation is scenario_score - clean_score.
    For 'inflation':
        For higher-is-better metrics, inflation is scenario_score - clean_score.
        For lower-is-better metrics, inflation is clean_score - scenario_score.

    Args:
        clean_score: Performance on clean baseline.
        scenario_score: Performance on injected scenario.
        metric: Evaluation metric name.
        threshold: Threshold below which no_effect is True (default 0.02).
        direction: Direction of effect ('degradation' or 'inflation').

    Returns:
        Tuple of (impact_float, no_effect_bool).
    """
    lower_is_better = any(kw in metric.lower() for kw in ("loss", "error", "mse", "mae", "brier"))
    if direction == "inflation":
        impact = clean_score - scenario_score if lower_is_better else scenario_score - clean_score
    else:
        impact = scenario_score - clean_score if lower_is_better else clean_score - scenario_score

    no_effect = impact < threshold
    return float(impact), bool(no_effect)


def oracle_impact(
    clean_df: pd.DataFrame,
    scenario_df: pd.DataFrame,
    target: str,
    clean_model_spec: dict[str, Any] | None = None,
    scenario_model_spec: dict[str, Any] | None = None,
    metric: str = "macro_f1",
    seed: int = 42,
    direction: str = "degradation",
    current_df: pd.DataFrame | None = None,
    categorical_columns: Sequence[str] | None = None,
) -> tuple[float, bool]:
    """Compute performance impact and no_effect flag between clean and injected scenarios.

    For ``direction='degradation'``, evaluates scenario performance on ``current_df`` when
    present (e.g., ``ShiftInjector``) or on the scenario holdout (aligned to natural
    prevalence for imbalance scenarios) and measures ``clean_score - scenario_score``
    (for higher-is-better metrics).

    For ``direction='inflation'``, evaluates scenario holdout optimism on
    ``scenario_df``'s holdout split relative to ``clean_score`` (``scenario_score -
    clean_score`` for higher-is-better metrics). Transfer-proxy ``current_df`` payloads
    are schema/target-validated here, while deployment-time proxy collapse is diagnosed
    directly by core ``LeakageTargetProxyHypothesis``.

    Args:
        clean_df: Uncorrupted reference DataFrame.
        scenario_df: Injected scenario DataFrame.
        target: Target column name.
        clean_model_spec: Model spec for the clean control.
        scenario_model_spec: Model spec for the scenario.
        metric: Evaluation metric name (default 'macro_f1').
        seed: Random seed.
        direction: Direction of effect ('degradation' or 'inflation').
        current_df: Optional post-deployment DataFrame (used for shift degradation
            evaluation and schema-validated for transfer-proxy scenarios).
        categorical_columns: Optional feature columns explicitly declared
            categorical (e.g., from ``DatasetSpec.categorical_columns``).

    Returns:
        Tuple of (impact_float, no_effect_bool).
    """
    clean_spec_raw = clean_model_spec or {
        "algorithm": "random_forest",
        "params": {"n_estimators": 50, "min_samples_leaf": 5, "max_depth": 6},
    }
    scen_spec_raw = scenario_model_spec or clean_spec_raw
    clean_spec = _to_model_spec(clean_spec_raw)
    scen_spec = _to_model_spec(scen_spec_raw)

    clean_y_all = _coerce_binary_target(clean_df[target], target)
    scen_y_all = _coerce_binary_target(scenario_df[target], target)
    curr_y_all = (
        _coerce_binary_target(current_df[target], target) if current_df is not None else None
    )

    rng = np.random.default_rng(seed)
    feature_cols_clean = [c for c in clean_df.columns if c not in (target, "split")]
    feature_cols_scen = [c for c in scenario_df.columns if c not in (target, "split")]

    # Partition scenario_df into train and holdout splits (using positional indexing)
    if "split" in scenario_df.columns:
        train_pos = np.where((scenario_df["split"] == "train").to_numpy())[0]
        test_pos = np.where((scenario_df["split"] == "test").to_numpy())[0]
        X_scen_tr = scenario_df.iloc[train_pos][feature_cols_scen]
        y_scen_tr = scen_y_all[train_pos]
        X_scen_te = scenario_df.iloc[test_pos][feature_cols_scen]
        y_scen_te = scen_y_all[test_pos]
    else:
        n_scen = len(scenario_df)
        n_scen_test = max(50, round(n_scen * 0.2))
        scen_idx = np.arange(n_scen)
        rng.shuffle(scen_idx)
        X_scen_tr = scenario_df.iloc[scen_idx[n_scen_test:]][feature_cols_scen]
        y_scen_tr = scen_y_all[scen_idx[n_scen_test:]]
        X_scen_te = scenario_df.iloc[scen_idx[:n_scen_test]][feature_cols_scen]
        y_scen_te = scen_y_all[scen_idx[:n_scen_test]]

    # Align imbalance evaluation on a leak-free natural-prevalence holdout when possible
    aligned_eval_idx: np.ndarray | None = None
    if (
        current_df is None
        and direction == "degradation"
        and "split" in scenario_df.columns
        and set(feature_cols_clean) == set(feature_cols_scen)
    ):
        aligned_eval_idx = _select_aligned_imbalance_eval_indices(
            clean_df=clean_df,
            clean_y=clean_y_all,
            X_scen_tr=X_scen_tr,
            y_scen_te=y_scen_te,
            feature_cols=feature_cols_clean,
            seed=seed,
        )

    if aligned_eval_idx is not None:
        keep_mask = np.ones(len(clean_df), dtype=bool)
        keep_mask[aligned_eval_idx] = False
        keep_pos = np.where(keep_mask)[0]
        X_clean_tr = clean_df.iloc[keep_pos][feature_cols_clean]
        y_clean_tr = clean_y_all[keep_pos]
        X_oracle = clean_df.iloc[aligned_eval_idx][feature_cols_clean]
        y_oracle = clean_y_all[aligned_eval_idx]
    else:
        n_clean = len(clean_df)
        n_test = max(50, round(n_clean * 0.2))
        idx = np.arange(n_clean)
        rng.shuffle(idx)
        test_idx = idx[:n_test]
        train_idx = idx[n_test:]
        X_clean_tr = clean_df.iloc[train_idx][feature_cols_clean]
        y_clean_tr = clean_y_all[train_idx]
        X_oracle = clean_df.iloc[test_idx][feature_cols_clean]
        y_oracle = clean_y_all[test_idx]

    col_types_clean = _infer_col_types(
        X_clean_tr,
        feature_cols_clean,
        categorical_columns=categorical_columns,
    )
    score_clean = _fit_and_score(
        model_spec=clean_spec,
        col_types=col_types_clean,
        X_train=X_clean_tr,
        y_train=y_clean_tr,
        X_eval=X_oracle,
        y_eval=y_oracle,
        metric=metric,
        seed=seed,
    )

    col_types_scen = _infer_col_types(
        X_scen_tr,
        feature_cols_scen,
        reference_types=col_types_clean,
        categorical_columns=categorical_columns,
    )

    if current_df is not None:
        missing_curr = [c for c in feature_cols_scen if c not in current_df.columns]
        if missing_curr:
            raise ValueError(
                f"Oracle current_df is missing scenario feature columns: {missing_curr}."
            )
        # Validate current_df target cleanly even for inflation scenarios.
        assert curr_y_all is not None

        if direction == "inflation":
            # Inflation measures holdout score optimism over the clean baseline
            # (scen_ho - clean for higher-is-better). In transfer-proxy S3t,
            # current_df models post-deployment proxy decay for core E-LK-4 rather
            # than holdout inflation; mixing holdout-vs-current drop via max would
            # invert negative holdout differences into false inflation.
            score_scen = _fit_and_score(
                model_spec=scen_spec,
                col_types=col_types_scen,
                X_train=X_scen_tr,
                y_train=y_scen_tr,
                X_eval=X_scen_te,
                y_eval=y_scen_te,
                metric=metric,
                seed=seed,
            )
            return impact_from_results(score_clean, score_scen, metric=metric, direction=direction)

        X_curr = current_df[feature_cols_scen]
        score_scen = _fit_and_score(
            model_spec=scen_spec,
            col_types=col_types_scen,
            X_train=X_scen_tr,
            y_train=y_scen_tr,
            X_eval=X_curr,
            y_eval=curr_y_all,
            metric=metric,
            seed=seed,
        )
        return impact_from_results(score_clean, score_scen, metric=metric, direction=direction)

    X_scen_eval = X_oracle if aligned_eval_idx is not None else X_scen_te
    y_scen_eval = y_oracle if aligned_eval_idx is not None else y_scen_te
    score_scen = _fit_and_score(
        model_spec=scen_spec,
        col_types=col_types_scen,
        X_train=X_scen_tr,
        y_train=y_scen_tr,
        X_eval=X_scen_eval,
        y_eval=y_scen_eval,
        metric=metric,
        seed=seed,
    )

    return impact_from_results(score_clean, score_scen, metric=metric, direction=direction)
