"""Composed multi-failure injector (M22).

Chains multiple failure (and distractor) injectors in declared order while:
- Preserving the original uncorrupted ``clean_df``
- Deriving independent deterministic component seeds via :class:`SeedManager`
- Merging ground-truth failure labels, distractors, expected subtypes, and metadata
- Failing fast with clear ``ValueError`` messages on unsupported combinations or orderings

Note on mixed directions:
    If a composition combines both ``"inflation"`` (e.g., leakage) and ``"degradation"``
    (e.g., overfitting or imbalance) components, ``direction`` defaults to
    ``"degradation"`` while leaving ``impact=0.0`` and ``no_effect=False`` for downstream
    oracle computation. Interpreting opposing effects in oracle impact remains an
    unresolved scoring/oracle design nuance outside this module.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd
from modelroot.utils.seeds import SeedManager

from modelroot_bench.datasets.registry import DatasetSpec
from modelroot_bench.inject.base import InjectedScenario, Injector
from modelroot_bench.scenario import GroundTruth, InjectedFailure, InjectionSpec

_CANONICAL_ALIASES: dict[str, str] = {
    "clean": "clean_control",
    "clean_control": "clean_control",
    "compose": "compose",
    "composed": "compose",
    "leak_duplicate": "leakage:duplicate",
    "leakage:duplicate": "leakage:duplicate",
    "leak_identifier": "leakage:identifier",
    "leakage:identifier": "leakage:identifier",
    "leak_proxy": "leakage:target_proxy",
    "leakage:target_proxy": "leakage:target_proxy",
}

_DISTRACTOR_LABELS: frozenset[str] = frozenset({"label_noise", "missing", "outliers"})

_SPLIT_CREATING_LABELS: frozenset[str] = frozenset(
    {
        "overfitting",
        "imbalance",
        "leakage:duplicate",
        "leakage:identifier",
        "leakage:target_proxy",
        "hard_negative_highcard",
        "hard_negative_separable",
        "hard_negative_strong",
    }
)


def _canonical_label(label: str) -> str:
    norm = label.strip().lower()
    return _CANONICAL_ALIASES.get(norm, norm)


def _is_hard_negative(canon: str) -> bool:
    return canon.startswith("hard_negative")


def _owns_current_df(canon: str, spec: InjectionSpec) -> bool:
    if canon == "shift":
        return True
    if canon == "leakage:target_proxy":
        return spec.severity == "S3t" or bool(spec.params.get("transfer", False))
    return False


def _coerce_injection_specs(
    raw_items: Sequence[InjectionSpec | Mapping[str, Any]],
) -> list[InjectionSpec]:
    specs: list[InjectionSpec] = []
    for item in raw_items:
        if isinstance(item, InjectionSpec):
            specs.append(item)
        elif isinstance(item, Mapping):
            specs.append(InjectionSpec.model_validate(dict(item)))
        else:
            raise ValueError(
                f"Invalid injection specification of type {type(item).__name__!r}; "
                "expected InjectionSpec or dict."
            )
    return specs


def _validate_composition(specs: list[InjectionSpec]) -> None:
    """Validate component list and ordering against existing injector invariants."""
    if len(specs) < 2:
        raise ValueError(f"ComposedInjector requires at least 2 injections; got {len(specs)}.")

    canon_labels = [_canonical_label(s.label) for s in specs]

    for spec, canon in zip(specs, canon_labels, strict=True):
        if canon == "compose":
            raise ValueError("Nested 'compose' injectors are not supported.")
        if canon == "clean_control":
            raise ValueError(
                f"Clean control injector {spec.label!r} cannot be used inside ComposedInjector."
            )
        if canon == "hard_negative_separable":
            raise ValueError(
                "hard_negative_separable regenerates a synthetic dataset from scratch and "
                "cannot be composed with other injectors."
            )

    # Hard-negative controls cannot be mixed with failure injectors
    has_hard_neg = any(_is_hard_negative(c) for c in canon_labels)
    has_failure = any(
        (not _is_hard_negative(c)) and (c not in _DISTRACTOR_LABELS) for c in canon_labels
    )
    if has_hard_neg and has_failure:
        raise ValueError(
            "Hard-negative injectors cannot be mixed with failure injectors in a composition."
        )

    # Duplicate canonical component labels are invalid
    seen_labels: set[str] = set()
    for canon in canon_labels:
        if canon in seen_labels:
            raise ValueError(
                f"Duplicate canonical component label {canon!r} is not supported in composition."
            )
        seen_labels.add(canon)

    # Validate current_df ownership and ordering
    current_owners = [
        (idx, specs[idx], canon_labels[idx])
        for idx in range(len(specs))
        if _owns_current_df(canon_labels[idx], specs[idx])
    ]
    if len(current_owners) > 1:
        names = [
            f"{s.label}({s.severity})" if s.severity else s.label for _, s, _ in current_owners
        ]
        raise ValueError(
            "Cannot compose multiple injectors that each own current_df: " + ", ".join(names)
        )

    if len(current_owners) == 1:
        owner_idx, owner_spec, owner_canon = current_owners[0]
        if owner_idx != len(specs) - 1:
            raise ValueError(
                f"Injector {owner_spec.label!r} produces current_df, which later existing "
                "injectors cannot safely thread without dropping or mismatching schemas; "
                "place it last in the composition."
            )
        if owner_canon == "shift":
            prior_splitters = [
                specs[i].label
                for i in range(owner_idx)
                if canon_labels[i] in _SPLIT_CREATING_LABELS
            ]
            if prior_splitters:
                raise ValueError(
                    "'shift' cannot run after split-creating injector(s) "
                    f"{prior_splitters} because stale 'split' columns leak across "
                    "df_ref/current_df and shuffle train/test rows."
                )

    # Validate split/row-order preservation after leakage:duplicate
    if "leakage:duplicate" in canon_labels:
        dup_idx = canon_labels.index("leakage:duplicate")
        for j in range(dup_idx + 1, len(specs)):
            later_canon = canon_labels[j]
            if later_canon in _SPLIT_CREATING_LABELS or later_canon == "shift":
                raise ValueError(
                    f"Injector {specs[j].label!r} cannot run after 'leakage:duplicate' because "
                    "re-splitting or shuffling destroys train-holdout duplicate pairs."
                )
            if later_canon in ("missing", "outliers", "subgroup"):
                raise ValueError(
                    f"Injector {specs[j].label!r} cannot run after 'leakage:duplicate' because "
                    "per-row perturbations or generated features break exact duplicate row hashes."
                )

    # Validate overfitting + imbalance ordering
    if "overfitting" in canon_labels and "imbalance" in canon_labels:
        of_idx = canon_labels.index("overfitting")
        imb_idx = canon_labels.index("imbalance")
        if imb_idx > of_idx:
            raise ValueError(
                "'imbalance' cannot run after 'overfitting' because ImbalanceInjector "
                "overwrites OverfittingInjector's severity sample-size split; place "
                "'imbalance' before 'overfitting'."
            )

    # Subgroup + imbalance destroy each other in either order
    if "imbalance" in canon_labels and "subgroup" in canon_labels:
        raise ValueError(
            "'subgroup' and 'imbalance' cannot be composed in either order: "
            "subgroup->imbalance drowns out the slice error gap via minority subsampling, and "
            "imbalance->subgroup raises training minority prevalence above 0.20."
        )

    # Overfitting -> subgroup hides user_segment past enumerate_slices(max_features=20)
    if "overfitting" in canon_labels and "subgroup" in canon_labels:
        of_idx = canon_labels.index("overfitting")
        sg_idx = canon_labels.index("subgroup")
        if sg_idx > of_idx:
            raise ValueError(
                "'subgroup' cannot run after 'overfitting' because OverfittingInjector adds "
                "up to 30 noise features ahead of 'user_segment', pushing it past "
                "enumerate_slices(max_features=20); place 'subgroup' before 'overfitting'."
            )

    # leakage:identifier compatibility and ordering
    if "leakage:identifier" in canon_labels:
        id_idx = canon_labels.index("leakage:identifier")
        for j in range(id_idx + 1, len(specs)):
            later_canon = canon_labels[j]
            if later_canon in _SPLIT_CREATING_LABELS or later_canon == "shift":
                raise ValueError(
                    f"Injector {specs[j].label!r} cannot run after 'leakage:identifier' because "
                    "re-splitting or shuffling breaks row-order correlation required by LK-B-T1."
                )
        for prior_idx in range(id_idx):
            prior_canon = canon_labels[prior_idx]
            if prior_canon in ("imbalance", "overfitting"):
                raise ValueError(
                    f"'leakage:identifier' cannot run with {specs[prior_idx].label!r}: "
                    "'row_id' leaks the target into holdout, collapsing overfitting gap and "
                    "preventing imbalance distortion/recall triggers."
                )
            if prior_canon == "subgroup":
                raise ValueError(
                    "'leakage:identifier' cannot run after 'subgroup' because 'row_id' is "
                    "sorted on already-flipped labels, hiding subgroup slice errors; place "
                    "'leakage:identifier' before 'subgroup'."
                )
            if prior_canon == "leakage:target_proxy":
                raise ValueError(
                    "'leakage:identifier' cannot run after 'leakage:target_proxy' because "
                    "the target proxy starves 'row_id' permutation importance."
                )

    # leakage:target_proxy compatibility and ordering
    if "leakage:target_proxy" in canon_labels:
        px_idx = canon_labels.index("leakage:target_proxy")
        for other_idx, other_canon in enumerate(canon_labels):
            if other_canon in ("imbalance", "overfitting"):
                raise ValueError(
                    f"'leakage:target_proxy' cannot be composed with {specs[other_idx].label!r}: "
                    "target proxy leaks labels on holdout, collapsing overfitting gap and "
                    "suppressing imbalance triggers."
                )
        for prior_idx in range(px_idx):
            if canon_labels[prior_idx] == "subgroup":
                raise ValueError(
                    "'leakage:target_proxy' cannot run after 'subgroup' because 'proxy' is "
                    "derived from already-flipped labels, hiding subgroup slice errors; place "
                    "'leakage:target_proxy' before 'subgroup'."
                )


def _merge_lists(existing: list[Any], incoming: list[Any]) -> list[Any]:
    merged = list(existing)
    for item in incoming:
        if item not in merged:
            merged.append(copy.deepcopy(item))
    return merged


def _merge_metadata(
    target: dict[str, Any],
    incoming: Mapping[str, Any],
    prefix: str = "",
) -> None:
    """Recursively merge component metadata into *target*, rejecting conflicts."""
    for key, val in incoming.items():
        key_path = f"{prefix}.{key}" if prefix else str(key)
        if key not in target:
            if isinstance(val, Mapping):
                nested: dict[str, Any] = {}
                _merge_metadata(nested, val, prefix=key_path)
                target[key] = nested
            elif isinstance(val, list):
                target[key] = _merge_lists([], val)
            else:
                target[key] = copy.deepcopy(val)
            continue

        existing = target[key]
        if isinstance(existing, list) and isinstance(val, list):
            target[key] = _merge_lists(existing, val)
        elif isinstance(existing, dict) and isinstance(val, Mapping):
            _merge_metadata(existing, val, prefix=key_path)
        elif (
            not isinstance(existing, list | dict)
            and not isinstance(val, list | Mapping)
            and not (isinstance(existing, bool) ^ isinstance(val, bool))
            and existing == val
        ):
            continue
        else:
            raise ValueError(f"Conflicting metadata for key {key_path!r}: {existing!r} vs {val!r}.")


def _merge_expected_subtypes(
    target: dict[str, bool],
    incoming: Mapping[str, bool],
) -> None:
    """Merge expected_subtypes maps, rejecting conflicting expectations."""
    for key, val in incoming.items():
        if key not in target:
            target[key] = val
        elif target[key] != val:
            raise ValueError(
                f"Conflicting expected_subtypes value for {key!r}: {target[key]!r} vs {val!r}."
            )


class ComposedInjector(Injector):
    """Composes an ordered sequence of failure/distractor injectors cleanly."""

    def __init__(
        self,
        injections: Sequence[InjectionSpec | Mapping[str, Any]] | None = None,
    ) -> None:
        self._injections: list[InjectionSpec] | None = (
            _coerce_injection_specs(injections) if injections is not None else None
        )

    def apply(
        self,
        df: pd.DataFrame,
        dataset_spec: DatasetSpec,
        severity: str,
        seed: int,
        model_spec: dict[str, Any] | None = None,
        params: dict[str, Any] | None = None,
    ) -> InjectedScenario:
        """Apply composed component injections in declared order."""
        from modelroot_bench.inject import get_injector

        params = params or {}
        if "injections" in params:
            raw_list = params["injections"]
            if not isinstance(raw_list, Sequence) or isinstance(raw_list, str | bytes):
                raise ValueError("params['injections'] must be a list/sequence of injection specs.")
            specs = _coerce_injection_specs(raw_list)
        elif self._injections is not None:
            specs = list(self._injections)
        else:
            raise ValueError(
                "ComposedInjector requires component specs via params={'injections': [...]}."
            )

        _validate_composition(specs)

        initial_clean_df = df.copy()
        cur_df = df.copy()
        cur_model_spec = copy.deepcopy(model_spec) if model_spec is not None else None
        cur_current_df: pd.DataFrame | None = None

        seed_mgr = SeedManager(seed)

        merged_injected: list[InjectedFailure] = []
        seen_injected_labels: set[str] = set()

        merged_distractors: list[str] = []
        seen_distractors: set[str] = set()

        merged_expected_subtypes: dict[str, bool] = {}
        merged_metadata: dict[str, Any] = {}
        directions: list[str] = []

        for idx, spec in enumerate(specs):
            injector = get_injector(spec.label)
            comp_seed = seed_mgr.spawn(f"compose:{idx}:{spec.label}")

            res = injector.apply(
                df=cur_df.copy(),
                dataset_spec=dataset_spec,
                severity=spec.severity,
                seed=comp_seed,
                model_spec=cur_model_spec,
                params=copy.deepcopy(dict(spec.params)),
            )

            # Reject unexpected loss of an earlier current_df if a non-final injector created one
            if cur_current_df is not None and res.current_df is None:
                raise ValueError(f"Component {spec.label!r} did not preserve earlier current_df.")

            cur_df = res.df
            cur_model_spec = copy.deepcopy(res.model_spec)
            cur_current_df = res.current_df

            for failure in res.ground_truth.injected:
                canon_f = _canonical_label(failure.label)
                if canon_f not in seen_injected_labels:
                    seen_injected_labels.add(canon_f)
                    merged_injected.append(failure.model_copy())

            for dist in res.ground_truth.distractors:
                dist_key = dist.strip().lower()
                if dist_key not in seen_distractors:
                    seen_distractors.add(dist_key)
                    merged_distractors.append(dist)

            _merge_expected_subtypes(merged_expected_subtypes, res.ground_truth.expected_subtypes)
            if spec.expected_subtypes:
                _merge_expected_subtypes(merged_expected_subtypes, spec.expected_subtypes)

            _merge_metadata(merged_metadata, res.metadata)

            if res.ground_truth.injected:
                directions.append(res.direction)

        # Verify split, current_df schema, and binary target integrity after composition
        if "split" in cur_df.columns:
            split_vals = set(cur_df["split"].unique())
            if not {"train", "test"}.issubset(split_vals):
                raise ValueError(
                    f"Composed scenario produced incomplete split values: {sorted(split_vals)}."
                )
            train_targets = cur_df.loc[cur_df["split"] == "train", dataset_spec.target].nunique()
            if train_targets < 2:
                raise ValueError(
                    "Composed scenario left fewer than 2 target classes in training split."
                )

        if cur_current_df is not None:
            feat_cols = {c for c in cur_df.columns if c not in (dataset_spec.target, "split")}
            missing_curr = sorted(feat_cols - set(cur_current_df.columns))
            if missing_curr:
                raise ValueError(
                    "Composed scenario current_df is missing feature columns from df: "
                    f"{missing_curr}."
                )

        final_direction = (
            "inflation"
            if directions and all(d == "inflation" for d in directions)
            else "degradation"
        )

        gt = GroundTruth(
            injected=merged_injected,
            distractors=merged_distractors,
            impact=0.0,
            no_effect=False,
            expected_subtypes=merged_expected_subtypes,
        )

        return InjectedScenario(
            df=cur_df,
            model_spec=cur_model_spec or {},
            ground_truth=gt,
            clean_df=initial_clean_df,
            current_df=cur_current_df,
            direction=final_direction,
            metadata=merged_metadata,
        )
