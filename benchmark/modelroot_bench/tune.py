"""Dev-only coordinate-wise threshold tuning for M24."""

from __future__ import annotations

import concurrent.futures
import contextlib
import copy
import importlib
import json
import os
import tempfile
import time
import warnings
from collections import Counter, deque
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from modelroot.config.thresholds import Thresholds
from modelroot.engine.pipeline import diagnose
from modelroot.hypotheses.base import Hypothesis
from modelroot.hypotheses.imbalance import ImbalanceHypothesis
from modelroot.hypotheses.leakage import (
    LeakageDuplicateHypothesis,
    LeakageIdentifierHypothesis,
    LeakageTargetProxyHypothesis,
)
from modelroot.hypotheses.overfitting import OverfittingHypothesis
from modelroot.hypotheses.shift import ShiftHypothesis
from modelroot.hypotheses.subgroup import SubgroupHypothesis
from modelroot.schemas.config import AnalysisConfig, SplitMode
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from modelroot_bench.datasets.real import get_datasets_config_path, verify_assignment_policy
from modelroot_bench.datasets.registry import get_dataset
from modelroot_bench.freeze import SEED_SETS
from modelroot_bench.grid import build_grid, load_grid_config
from modelroot_bench.inject import get_injector
from modelroot_bench.inject.base import InjectedScenario
from modelroot_bench.inject.compose import _merge_expected_subtypes
from modelroot_bench.io import _is_truncated_trailing_json
from modelroot_bench.manifest import _canonical_sha256
from modelroot_bench.oracle import oracle_impact
from modelroot_bench.runner import (
    _init_worker_process,
    _terminate_pool,
    _WinWorkerJob,
    _with_categorical_metadata,
    run_scenario,
)
from modelroot_bench.scenario import (
    BenchmarkRecord,
    GroundTruth,
    ScenarioResult,
    ScenarioSpec,
)
from modelroot_bench.scoring import (
    _aggregate_statuses,
    _canonicalize_label,
    _evaluate_detection_sample,
    _is_detected,
    score,
)

HYPOTHESIS_CLASS_MAP: dict[str, type[Hypothesis]] = {
    "overfitting": OverfittingHypothesis,
    "imbalance": ImbalanceHypothesis,
    "leakage:duplicate": LeakageDuplicateHypothesis,
    "leakage:identifier": LeakageIdentifierHypothesis,
    "leakage:target_proxy": LeakageTargetProxyHypothesis,
    "subgroup": SubgroupHypothesis,
    "shift": ShiftHypothesis,
}

NEGATIVE_SCENARIO_CLASSES: frozenset[str] = frozenset(
    {"clean_control", "distractor", "hard_negative"}
)


class TuningError(RuntimeError):
    """Base error raised for invalid M24 tuning inputs or execution failures."""


class TuningInfeasible(TuningError):
    """Raised when no candidate threshold satisfies the strict <=5% per-label FPR constraint."""


class TuningConfirmationRequired(TuningError):
    """Raised when estimated tuning runtime exceeds threshold and ``--yes`` was not passed."""


class TuningCandidateResult(BaseModel):
    """Record of one coordinate-wise threshold candidate evaluation."""

    model_config = ConfigDict(extra="forbid")

    stage: str
    param: str
    alias: str
    value: float
    candidate_thresholds: dict[str, Any]
    hypotheses: list[str]
    feasible: bool
    macro_strict_f1: float | None = None
    macro_lenient_f1: float | None = None
    max_strict_unadjusted_fpr: float = 0.0
    per_label_strict_fpr: dict[str, float] = Field(default_factory=dict)
    per_label_strict_f1: dict[str, float | None] = Field(default_factory=dict)
    per_label_lenient_f1: dict[str, float | None] = Field(default_factory=dict)
    n_changed_params: int = 0
    relative_change: float = 0.0
    runtime_s: float = 0.0


class TuningStageSummary(BaseModel):
    """Summary of one coordinate-wise tuning stage."""

    model_config = ConfigDict(extra="forbid")

    stage: str
    param: str
    alias: str
    scope: str
    hypotheses: list[str]
    selected_value: float | None = None
    feasible: bool = False
    candidates: list[TuningCandidateResult] = Field(default_factory=list)


class TuningDryRunSummary(BaseModel):
    """Dry-run evaluation count and 5-scenario probe runtime estimate."""

    model_config = ConfigDict(extra="forbid")

    grid_name: str
    n_tuning_scenarios: int
    dev_seed: int
    dev_datasets: list[str]
    workers: int = 2
    evaluation_count: int
    probe_count: int
    probe_runtime_s: float
    probe_prep_runtime_s: float = 0.0
    probe_eval_runtime_s: float = 0.0
    probe_scenario_ids: list[str] = Field(default_factory=list)
    serial_estimated_runtime_s: float = 0.0
    estimated_runtime_s: float
    confirm_threshold_s: float
    requires_yes: bool


class _TuningCheckpointEntry(BaseModel):
    """Crash-safe per-scenario checkpoint record stored in ``tuning_checkpoint.jsonl``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    run_signature: str
    stage: str
    param: str
    value: float
    thresholds_hash: str
    scenario_id: str
    record: BenchmarkRecord


@dataclass(frozen=True)
class _PreparedCleanControl:
    data_path: Path
    has_split_col: bool
    model_spec: dict[str, Any]
    metadata: dict[str, Any] | None


@dataclass(frozen=True)
class _PreparedTuningScenario:
    spec: ScenarioSpec
    target: str
    positive_class: str
    algo: str
    injected_model_spec: dict[str, Any]
    ground_truth: GroundTruth
    diagnose_metadata: dict[str, Any]
    data_path: Path
    has_split_col: bool
    current_path: Path | None
    clean_control: _PreparedCleanControl


class TuningReport(BaseModel):
    """Structured output saved as ``tuning_report.json``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    grid_name: str
    dev_seed: int
    dev_datasets: list[str]
    n_tuning_scenarios: int
    evaluation_count: int
    max_strict_unadjusted_fpr: float
    feasible: bool
    best_thresholds: dict[str, Any]
    default_thresholds: dict[str, Any]
    stages: list[TuningStageSummary] = Field(default_factory=list)
    report_hash: str = ""


def load_tuning_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load ``benchmark/configs/tuning.json`` or an explicit tuning config file."""
    cfg_path = (
        Path(path)
        if path is not None
        else Path(__file__).resolve().parent.parent.parent / "benchmark" / "configs" / "tuning.json"
    )
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Tuning configuration not found: {cfg_path}")
    raw: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
    return raw


def _all_heldout_seeds() -> set[int]:
    out: set[int] = set()
    for seeds in SEED_SETS.values():
        out.update(seeds)
    return out


def validate_and_select_dev_tuning_specs(
    specs: Sequence[ScenarioSpec],
    *,
    datasets_config_path: Path | None = None,
) -> tuple[list[ScenarioSpec], int, list[str]]:
    """Reject any held-out scenarios/datasets and subset to the first development seed."""
    if not specs:
        raise ValueError("Tuning grid contains zero scenarios.")

    ds_cfg_path = datasets_config_path or get_datasets_config_path()
    raw_ds_cfg = json.loads(ds_cfg_path.read_text(encoding="utf-8"))
    verify_assignment_policy(raw_ds_cfg, config_path=ds_cfg_path)
    ds_roles = {
        str(k): str(v.get("role", ""))
        for k, v in dict(raw_ds_cfg.get("datasets") or {}).items()
        if isinstance(v, dict)
    }

    heldout_seed_set = _all_heldout_seeds()
    for spec in specs:
        if spec.role != "dev":
            raise ValueError(
                f"Tuning refuses held-out or non-dev scenario {spec.id!r} (role={spec.role!r})."
            )
        if spec.dataset in ds_roles and ds_roles[spec.dataset] != "dev":
            raise ValueError(
                f"Tuning refuses dataset {spec.dataset!r} assigned role={ds_roles[spec.dataset]!r}."
            )
        if spec.seed in heldout_seed_set:
            raise ValueError(
                f"Tuning scenario {spec.id!r} uses seed {spec.seed} reserved for held-out sets."
            )

    first_dev_seed = specs[0].seed
    selected = [s.model_copy(deep=True) for s in specs if s.seed == first_dev_seed]
    dev_datasets = sorted({s.dataset for s in selected})
    return selected, first_dev_seed, dev_datasets


def _atomic_write_text(text: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=out_path.parent,
            prefix=f".{out_path.name}.tmp.",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _spec_algo(spec: ScenarioSpec) -> str:
    ms = spec.model_spec
    if isinstance(ms, dict):
        return str(ms.get("algorithm", "random_forest"))
    return str(ms.algorithm.value)


def _select_representative_probe_specs(
    specs: Sequence[ScenarioSpec],
    probe_count: int,
) -> list[ScenarioSpec]:
    """Deterministically pick *probe_count* diverse specs across datasets, models, and types."""
    if probe_count <= 0 or not specs:
        return []
    if len(specs) <= probe_count:
        return list(specs)

    remaining: list[tuple[int, ScenarioSpec]] = list(enumerate(specs))
    chosen: list[ScenarioSpec] = []
    ds_counts: Counter[str] = Counter()
    algo_counts: Counter[str] = Counter()
    cls_counts: Counter[str] = Counter()
    inj_counts: Counter[str] = Counter()

    for _ in range(probe_count):
        best_pos = 0
        best_score: tuple[int, int, int, int, int, int, int, int] | None = None
        for pos, (orig_idx, sp) in enumerate(remaining):
            algo = _spec_algo(sp)
            inj_lbl = sp.injections[0].label if sp.injections else "clean_control"
            score_key = (
                1 if ds_counts[sp.dataset] == 0 else 0,
                1 if algo_counts[algo] == 0 else 0,
                1 if cls_counts[sp.scenario_class] == 0 else 0,
                1 if inj_counts[inj_lbl] == 0 else 0,
                -ds_counts[sp.dataset],
                -algo_counts[algo],
                -cls_counts[sp.scenario_class],
                -orig_idx,
            )
            if best_score is None or score_key > best_score:
                best_score = score_key
                best_pos = pos
        _, picked = remaining.pop(best_pos)
        chosen.append(picked)
        ds_counts[picked.dataset] += 1
        algo_counts[_spec_algo(picked)] += 1
        cls_counts[picked.scenario_class] += 1
        inj_counts[picked.injections[0].label if picked.injections else "clean_control"] += 1

    return chosen


def _prepare_tuning_scenarios(
    specs: Sequence[ScenarioSpec],
    work_dir: Path,
    existing: dict[str, _PreparedTuningScenario] | None = None,
) -> dict[str, _PreparedTuningScenario]:
    """Load datasets, apply injections, compute oracle impact, and write CSVs once."""
    work_dir.mkdir(parents=True, exist_ok=True)
    prepared: dict[str, _PreparedTuningScenario] = dict(existing or {})
    dataset_cache: dict[str, tuple[Any, Any]] = {}
    clean_cache: dict[tuple[str, str, int], _PreparedCleanControl] = {}
    for prev in prepared.values():
        key = (prev.spec.dataset, prev.algo, prev.spec.seed)
        clean_cache.setdefault(key, prev.clean_control)

    for idx, spec in enumerate(specs):
        if spec.id in prepared:
            continue
        if spec.dataset not in dataset_cache:
            ds_spec = get_dataset(spec.dataset)
            dataset_cache[spec.dataset] = (ds_spec, ds_spec.load())
        dataset_spec, base_df = dataset_cache[spec.dataset]

        model_spec: dict[str, Any] = (
            copy.deepcopy(spec.model_spec)
            if isinstance(spec.model_spec, dict)
            else spec.model_spec.model_dump()
        )
        algo = str(model_spec.get("algorithm", "random_forest"))

        if not spec.injections or spec.scenario_class == "clean_control":
            injector = get_injector("clean_control")
            injected_scen: InjectedScenario = injector.apply(
                df=base_df,
                dataset_spec=dataset_spec,
                severity="",
                seed=spec.seed,
                model_spec=copy.deepcopy(model_spec),
            )
        elif len(spec.injections) == 1:
            primary_inj = spec.injections[0]
            injector = get_injector(primary_inj.label)
            injected_scen = injector.apply(
                df=base_df,
                dataset_spec=dataset_spec,
                severity=primary_inj.severity,
                seed=spec.seed,
                model_spec=copy.deepcopy(model_spec),
                params=copy.deepcopy(dict(primary_inj.params)),
            )
            if primary_inj.expected_subtypes:
                merged_subtypes = dict(injected_scen.ground_truth.expected_subtypes)
                _merge_expected_subtypes(merged_subtypes, primary_inj.expected_subtypes)
                injected_scen.ground_truth.expected_subtypes = merged_subtypes
        else:
            injector = get_injector("compose")
            component_specs = [inj.model_copy(deep=True) for inj in spec.injections]
            injected_scen = injector.apply(
                df=base_df,
                dataset_spec=dataset_spec,
                severity="",
                seed=spec.seed,
                model_spec=copy.deepcopy(model_spec),
                params={"injections": component_specs},
            )

        if spec.expected_subtypes:
            merged_scen = dict(injected_scen.ground_truth.expected_subtypes)
            _merge_expected_subtypes(merged_scen, spec.expected_subtypes)
            injected_scen.ground_truth.expected_subtypes = merged_scen

        oracle_kwargs: dict[str, Any] = {}
        if dataset_spec.categorical_columns:
            oracle_kwargs["categorical_columns"] = dataset_spec.categorical_columns
        impact, no_effect = oracle_impact(
            clean_df=injected_scen.clean_df,
            scenario_df=injected_scen.df,
            target=dataset_spec.target,
            clean_model_spec=model_spec,
            scenario_model_spec=injected_scen.model_spec,
            seed=spec.seed,
            direction=injected_scen.direction,
            current_df=injected_scen.current_df,
            **oracle_kwargs,
        )
        injected_scen.ground_truth.impact = impact
        injected_scen.ground_truth.no_effect = no_effect

        diagnose_metadata = _with_categorical_metadata(
            injected_scen.metadata,
            dataset_spec.categorical_columns,
        )

        scen_csv = work_dir / f"scen_{len(prepared)}_{idx}.csv"
        injected_scen.df.to_csv(scen_csv, index=False)
        curr_csv: Path | None = None
        if injected_scen.current_df is not None:
            curr_csv = work_dir / f"curr_{len(prepared)}_{idx}.csv"
            injected_scen.current_df.to_csv(curr_csv, index=False)
        has_split_col = "split" in injected_scen.df.columns

        clean_key = (spec.dataset, algo, spec.seed)
        if spec.scenario_class == "clean_control":
            clean_ctrl = _PreparedCleanControl(
                data_path=scen_csv,
                has_split_col=has_split_col,
                model_spec=copy.deepcopy(injected_scen.model_spec),
                metadata=copy.deepcopy(diagnose_metadata) or None,
            )
            clean_cache.setdefault(clean_key, clean_ctrl)
        elif clean_key not in clean_cache:
            clean_injector = get_injector("clean_control")
            clean_scen = clean_injector.apply(
                df=base_df,
                dataset_spec=dataset_spec,
                severity="",
                seed=spec.seed,
                model_spec=copy.deepcopy(model_spec),
            )
            clean_meta = _with_categorical_metadata(
                clean_scen.metadata,
                dataset_spec.categorical_columns,
            )
            clean_csv = (
                work_dir / f"clean_{len(clean_cache)}_{spec.dataset}_{algo}_s{spec.seed}.csv"
            )
            clean_scen.df.to_csv(clean_csv, index=False)
            clean_cache[clean_key] = _PreparedCleanControl(
                data_path=clean_csv,
                has_split_col="split" in clean_scen.df.columns,
                model_spec=copy.deepcopy(clean_scen.model_spec),
                metadata=clean_meta or None,
            )

        prepared[spec.id] = _PreparedTuningScenario(
            spec=spec,
            target=dataset_spec.target,
            positive_class=dataset_spec.positive,
            algo=algo,
            injected_model_spec=copy.deepcopy(injected_scen.model_spec),
            ground_truth=injected_scen.ground_truth.model_copy(deep=True),
            diagnose_metadata=copy.deepcopy(diagnose_metadata),
            data_path=scen_csv,
            has_split_col=has_split_col,
            current_path=curr_csv,
            clean_control=clean_cache[clean_key],
        )

    return prepared


def _diagnose_from_csv_paths(
    *,
    data_path: Path,
    has_split_col: bool,
    target: str,
    positive_class: str,
    model_spec: dict[str, Any],
    seed: int,
    thresholds: Thresholds,
    hyp_cls: type[Hypothesis],
    current_path: Path | None = None,
    metadata: dict[str, Any] | None = None,
    budget_s: int = 120,
) -> Any:
    split_kwargs: dict[str, Any] = (
        {"mode": SplitMode.split_column, "split_column": "split"}
        if has_split_col
        else {"mode": SplitMode.single_file, "test_size": 0.2}
    )
    config = AnalysisConfig(
        data_path=data_path,
        target=target,
        positive_class=positive_class,
        split=split_kwargs,
        model_spec=model_spec,
        seed=seed,
        budget_s=budget_s,
        current_path=current_path,
        metadata=metadata or {},
    )
    return diagnose(config, hypotheses=[hyp_cls], thresholds=thresholds)


def _isolated_scenario_runner(
    spec: ScenarioSpec,
    thresholds: Thresholds,
    hypothesis_labels: Sequence[str],
    candidate_control_cache: dict[tuple[str, str, int, str], dict[str, str]],
    *,
    prepared: dict[str, _PreparedTuningScenario] | None = None,
) -> BenchmarkRecord:
    """Execute one scenario under *thresholds* evaluating each hypothesis isolated."""
    if prepared is None or spec.id not in prepared:
        with tempfile.TemporaryDirectory(prefix="modelroot_tune_single_") as single_dir:
            single_prep = _prepare_tuning_scenarios([spec], Path(single_dir))
            return _isolated_scenario_runner(
                spec,
                thresholds,
                hypothesis_labels,
                candidate_control_cache,
                prepared=single_prep,
            )

    prep = prepared[spec.id]
    merged_statuses: dict[str, str] = {}
    merged_effects: dict[str, float] = {}
    merged_control_statuses: dict[str, str] = {}
    merged_ranking: list[str] = []
    last_hash = ""
    t0 = time.monotonic()

    for h_label in hypothesis_labels:
        if h_label not in HYPOTHESIS_CLASS_MAP:
            raise ValueError(f"Unknown tuning hypothesis label: {h_label!r}")
        hyp_cls = HYPOTHESIS_CLASS_MAP[h_label]

        analysis = _diagnose_from_csv_paths(
            data_path=prep.data_path,
            has_split_col=prep.has_split_col,
            target=prep.target,
            positive_class=prep.positive_class,
            model_spec=prep.injected_model_spec,
            seed=spec.seed,
            thresholds=thresholds,
            hyp_cls=hyp_cls,
            current_path=prep.current_path,
            metadata=prep.diagnose_metadata,
        )
        last_hash = str(getattr(analysis, "reproducibility_hash", ""))

        def _precomputed_main(_cfg: Any, _res: Any = analysis) -> Any:
            return _res

        sub_res = run_scenario(spec, _precomputed_main)
        merged_statuses.update(sub_res.statuses)
        merged_effects.update(sub_res.effects)
        for lbl in sub_res.ranking:
            if lbl not in merged_ranking:
                merged_ranking.append(lbl)

        cache_key = (spec.dataset, prep.algo, spec.seed, h_label)
        if spec.scenario_class == "clean_control":
            merged_control_statuses.update(sub_res.statuses)
            candidate_control_cache[cache_key] = dict(sub_res.statuses)
        else:
            ctrl_st = candidate_control_cache.get(cache_key)
            if ctrl_st is None:
                clean_analysis = _diagnose_from_csv_paths(
                    data_path=prep.clean_control.data_path,
                    has_split_col=prep.clean_control.has_split_col,
                    target=prep.target,
                    positive_class=prep.positive_class,
                    model_spec=prep.clean_control.model_spec,
                    seed=spec.seed,
                    thresholds=thresholds,
                    hyp_cls=hyp_cls,
                    metadata=prep.clean_control.metadata,
                )
                ctrl_spec = spec.model_copy(
                    update={"id": f"ctrl_{spec.id}", "scenario_class": "clean_control"}
                )

                def _precomputed_ctrl(_cfg: Any, _res: Any = clean_analysis) -> Any:
                    return _res

                clean_sub = run_scenario(ctrl_spec, _precomputed_ctrl)
                ctrl_st = dict(clean_sub.statuses)
                candidate_control_cache[cache_key] = ctrl_st
            merged_control_statuses.update(ctrl_st)

    runtime = time.monotonic() - t0
    top1 = next(
        (
            lbl
            for lbl in merged_ranking
            if merged_statuses.get(lbl) in ("supported", "weakly_supported")
        ),
        None,
    )
    return BenchmarkRecord(
        spec=spec,
        ground_truth=prep.ground_truth.model_copy(deep=True),
        result=ScenarioResult(
            scenario_id=spec.id,
            statuses=merged_statuses,
            top1=top1,
            runtime_s=runtime,
            analysis_hash=last_hash,
            control_statuses=merged_control_statuses,
            effects=merged_effects,
            ranking=merged_ranking,
            status="completed",
        ),
    )


def _load_tuning_checkpoint(
    checkpoint_path: Path,
    *,
    run_signature: str,
) -> dict[tuple[str, str, float, str, str], BenchmarkRecord]:
    """Load crash-safe tuning checkpoint entries, recovering any truncated trailing write."""
    if not checkpoint_path.exists():
        return {}
    raw_text = checkpoint_path.read_text(encoding="utf-8")
    raw_lines = raw_text.splitlines()
    non_empty = [idx for idx, ln in enumerate(raw_lines) if ln.strip()]
    if not non_empty:
        return {}
    last_idx = non_empty[-1]
    entries: list[_TuningCheckpointEntry] = []
    discarded_trailing = False
    for idx in non_empty:
        line_str = raw_lines[idx].strip()
        is_last = idx == last_idx
        try:
            data: Any = json.loads(line_str)
        except json.JSONDecodeError as exc:
            if is_last and _is_truncated_trailing_json(raw_text, line_str, exc):
                warnings.warn(
                    f"Discarding incomplete trailing tuning checkpoint line {idx + 1} "
                    f"in {checkpoint_path}: {exc}",
                    stacklevel=2,
                )
                discarded_trailing = True
                continue
            raise TuningError(
                f"Corrupted tuning checkpoint line {idx + 1} in {checkpoint_path}: {exc}"
            ) from exc
        try:
            entry = _TuningCheckpointEntry.model_validate(data)
        except ValidationError as exc:
            raise TuningError(
                f"Invalid tuning checkpoint entry on line {idx + 1} of {checkpoint_path}: {exc}"
            ) from exc
        if entry.run_signature != run_signature:
            raise TuningError(
                f"Existing tuning checkpoint {checkpoint_path} does not match the current "
                "grid/tuning configuration (use a fresh --out directory)."
            )
        entries.append(entry)

    if discarded_trailing or not raw_text.endswith(("\n", "\r")):
        _atomic_write_text("".join(e.model_dump_json() + "\n" for e in entries), checkpoint_path)

    loaded: dict[tuple[str, str, float, str, str], BenchmarkRecord] = {}
    for entry in entries:
        key = (
            entry.stage,
            entry.param,
            round(entry.value, 12),
            entry.thresholds_hash,
            entry.scenario_id,
        )
        loaded[key] = entry.record
    return loaded


def _append_tuning_checkpoint(entry: _TuningCheckpointEntry, checkpoint_path: Path) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    line = entry.model_dump_json() + "\n"
    with checkpoint_path.open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def score_tuning_candidate(
    records: Sequence[BenchmarkRecord],
    *,
    stage_hypotheses: Sequence[str],
    candidate_thresholds: Thresholds,
    default_thresholds: Thresholds,
    stage_name: str,
    param_name: str,
    alias: str,
    value: float,
    max_strict_fpr: float = 0.05,
    runtime_s: float = 0.0,
) -> TuningCandidateResult:
    """Compute strict macro F1, lenient macro F1, per-label strict FPR, and tie-break keys."""
    rec_list = list(records)
    active_targets = {_canonicalize_label(h) for h in stage_hypotheses}

    strict_per_target, _ = _evaluate_detection_sample(rec_list, active_targets, strict=True)
    lenient_per_target, _ = _evaluate_detection_sample(rec_list, active_targets, strict=False)

    per_label_strict_f1 = {lbl: m.f1 for lbl, m in sorted(strict_per_target.items())}
    per_label_lenient_f1 = {lbl: m.f1 for lbl, m in sorted(lenient_per_target.items())}

    defined_strict_f1 = [v for v in per_label_strict_f1.values() if v is not None]
    macro_strict_f1 = (
        float(sum(defined_strict_f1) / len(defined_strict_f1)) if defined_strict_f1 else None
    )
    defined_lenient_f1 = [v for v in per_label_lenient_f1.values() if v is not None]
    macro_lenient_f1 = (
        float(sum(defined_lenient_f1) / len(defined_lenient_f1)) if defined_lenient_f1 else None
    )

    # Strict, unadjusted per-label FPR over clean controls, distractors, and hard negatives
    neg_records = [r for r in rec_list if r.spec.scenario_class in NEGATIVE_SCENARIO_CLASSES]
    per_label_strict_fpr: dict[str, float] = {}
    for lbl in sorted(active_targets):
        if not neg_records:
            per_label_strict_fpr[lbl] = 0.0
            continue
        fp_count = 0
        for rec in neg_records:
            res = rec.result or ScenarioResult(scenario_id=rec.spec.id)
            agg = _aggregate_statuses(res.statuses)
            if _is_detected(agg.get(lbl, "not_triggered"), strict=True):
                fp_count += 1
        per_label_strict_fpr[lbl] = fp_count / len(neg_records)

    max_fpr = max(per_label_strict_fpr.values(), default=0.0)
    feasible = bool(max_fpr <= max_strict_fpr + 1e-12)

    cand_dump = candidate_thresholds.model_dump(mode="json")
    def_dump = default_thresholds.model_dump(mode="json")
    changed = 0
    rel_change = 0.0
    for k, dv in def_dump.items():
        cv = cand_dump.get(k)
        if (
            isinstance(dv, int | float)
            and isinstance(cv, int | float)
            and abs(float(cv) - float(dv)) > 1e-12
        ):
            changed += 1
            rel_change += abs(float(cv) - float(dv)) / max(abs(float(dv)), 1e-12)

    # Note: score() parity call available for full diagnostics if needed; unused directly here.
    _ = score

    return TuningCandidateResult(
        stage=stage_name,
        param=param_name,
        alias=alias,
        value=float(value),
        candidate_thresholds=cand_dump,
        hypotheses=list(stage_hypotheses),
        feasible=feasible,
        macro_strict_f1=macro_strict_f1,
        macro_lenient_f1=macro_lenient_f1,
        max_strict_unadjusted_fpr=float(max_fpr),
        per_label_strict_fpr=per_label_strict_fpr,
        per_label_strict_f1=per_label_strict_f1,
        per_label_lenient_f1=per_label_lenient_f1,
        n_changed_params=changed,
        relative_change=float(rel_change),
        runtime_s=float(runtime_s),
    )


def select_best_candidate(candidates: Sequence[TuningCandidateResult]) -> TuningCandidateResult:
    """Select best feasible candidate maximizing strict F1, then min changes, then min rel delta."""
    feasible = [c for c in candidates if c.feasible]
    if not feasible:
        raise TuningInfeasible(
            "No feasible threshold candidate satisfies strict unadjusted FPR <= 5% for every label."
        )

    def _sort_key(c: TuningCandidateResult) -> tuple[float, int, float, float, float]:
        f1_val = float(c.macro_strict_f1) if c.macro_strict_f1 is not None else 0.0
        return (
            -round(f1_val, 12),
            c.n_changed_params,
            round(c.relative_change, 12),
            round(c.max_strict_unadjusted_fpr, 12),
            c.value,
        )

    return min(feasible, key=_sort_key)


def _format_tuning_markdown(report: TuningReport) -> str:
    lines = [
        "# ModelRoot M24 Dev-Only Coordinate-Wise Threshold Tuning Report",
        "",
        f"- **Grid:** `{report.grid_name}`",
        f"- **Development datasets:** {', '.join(f'`{d}`' for d in report.dev_datasets)}",
        f"- **Development seed:** `{report.dev_seed}`",
        f"- **Scenarios evaluated per candidate:** `{report.n_tuning_scenarios}`",
        f"- **Total isolated hypothesis evaluations:** `{report.evaluation_count}`",
        f"- **Feasible strict FPR ceiling:** "
        f"`<= {report.max_strict_unadjusted_fpr:.2%}` (per label)",
        f"- **Feasible solution found:** `{'YES' if report.feasible else 'NO'}`",
        "",
        "## Selected Thresholds vs. Defaults",
        "",
        "| Parameter | Default | Selected |",
        "|---|---:|---:|",
    ]
    for param in ("delta_min", "gap", "minority_share", "sf_auc", "slice_gap", "drift_auc_min"):
        lines.append(
            f"| `{param}` | {report.default_thresholds.get(param)} "
            f"| {report.best_thresholds.get(param)} |"
        )
    lines.append("")
    lines.append("## Coordinate-Wise Stage Results")
    lines.append("")
    for stage in report.stages:
        lines.append(
            f"### Stage `{stage.stage}` (`{stage.param}`, "
            f"hypotheses: {', '.join(stage.hypotheses)})"
        )
        lines.append("")
        lines.append(
            "| Value | Feasible | Strict Macro F1 | Lenient Macro F1 "
            "| Max Strict Unadj. FPR | Changed Params | Rel Change |"
        )
        lines.append("|---:|:---:|---:|---:|---:|---:|---:|")
        for cand in stage.candidates:
            sf1 = f"{cand.macro_strict_f1:.4f}" if cand.macro_strict_f1 is not None else "N/A"
            lf1 = f"{cand.macro_lenient_f1:.4f}" if cand.macro_lenient_f1 is not None else "N/A"
            sel_mark = (
                " *"
                if stage.selected_value is not None
                and abs(cand.value - stage.selected_value) < 1e-12
                else ""
            )
            lines.append(
                f"| {cand.value}{sel_mark} | {'Yes' if cand.feasible else 'No'} | "
                f"{sf1} | {lf1} | {cand.max_strict_unadjusted_fpr:.4f} | "
                f"{cand.n_changed_params} | {cand.relative_change:.4f} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _write_tuning_outputs(
    out_dir: Path,
    candidates: Sequence[TuningCandidateResult],
    report: TuningReport,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cand_text = "".join(c.model_dump_json() + "\n" for c in candidates)
    _atomic_write_text(cand_text, out_dir / "candidates.jsonl")
    _atomic_write_text(report.model_dump_json(indent=2) + "\n", out_dir / "tuning_report.json")
    _atomic_write_text(_format_tuning_markdown(report), out_dir / "tuning_report.md")


ScenarioEvalFn = Callable[
    [ScenarioSpec, Thresholds, Sequence[str], dict[tuple[str, str, int, str], dict[str, str]]],
    BenchmarkRecord,
]


_THREAD_ENV_VARS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def _init_tune_worker_process() -> None:
    """Pin numerical BLAS/OpenMP threads to 1 and configure parent-death handling."""
    for var in _THREAD_ENV_VARS:
        os.environ[var] = "1"
    with contextlib.suppress(Exception):
        tp = importlib.import_module("threadpoolctl")
        tp.threadpool_limits(limits=1)
    _init_worker_process()


def _tune_worker_noop() -> bool:
    """Trivial picklable warmup task before starting timeout clocks."""
    return True


def _validate_completed_record(rec: BenchmarkRecord, context_id: str) -> BenchmarkRecord:
    """Reject missing, errored, or incomplete records so failures never score as negative."""
    if rec.result is None:
        raise TuningError(f"Tuning scenario {context_id!r} produced no ScenarioResult.")
    if rec.result.status != "completed":
        err = rec.result.error or rec.result.status
        raise TuningError(
            f"Tuning scenario {context_id!r} failed with status={rec.result.status!r}: {err}"
        )
    return rec


def _is_picklable_eval_fn(fn: Any) -> bool:
    qual = getattr(fn, "__qualname__", "<locals>")
    mod = getattr(fn, "__module__", "")
    return bool(mod) and "<locals>" not in str(qual)


def _tune_scenario_worker(
    spec_payload: dict[str, Any],
    prep: _PreparedTuningScenario | None,
    thresholds_payload: dict[str, Any],
    hypotheses: tuple[str, ...],
    clean_cache_snapshot: dict[tuple[str, str, int, str], dict[str, str]],
    worker_eval_fn: ScenarioEvalFn | None = None,
) -> dict[str, Any]:
    """Top-level picklable worker executing one isolated scenario evaluation."""
    thresholds = Thresholds.model_validate(thresholds_payload)
    local_cache: dict[tuple[str, str, int, str], dict[str, str]] = {
        k: dict(v) for k, v in clean_cache_snapshot.items()
    }
    spec = prep.spec if prep is not None else ScenarioSpec.model_validate(spec_payload)
    if worker_eval_fn is not None:
        rec = worker_eval_fn(spec, thresholds, list(hypotheses), local_cache)
    else:
        assert prep is not None
        rec = _isolated_scenario_runner(
            spec,
            thresholds,
            list(hypotheses),
            local_cache,
            prepared={prep.spec.id: prep},
        )
    _validate_completed_record(rec, spec.id)
    return rec.model_dump(mode="json")


class _TuningPoolManager:
    """Persistent Windows-safe ProcessPoolExecutor lifecycle for coordinate tuning."""

    def __init__(self, workers: int) -> None:
        self.workers = workers
        self.pool: ProcessPoolExecutor | None = None
        self.win_job = _WinWorkerJob()

    def ensure_pool(self) -> ProcessPoolExecutor:
        if self.pool is not None:
            return self.pool
        prev_env = {var: os.environ.get(var) for var in _THREAD_ENV_VARS}
        try:
            for var in _THREAD_ENV_VARS:
                os.environ[var] = "1"
            pool = ProcessPoolExecutor(
                max_workers=self.workers,
                initializer=_init_tune_worker_process,
            )
            warmup = [pool.submit(_tune_worker_noop) for _ in range(self.workers)]
            for wf in warmup:
                wf.result(timeout=60.0)
            self.win_job.assign_pool(pool)
            self.pool = pool
            return pool
        finally:
            for var, orig in prev_env.items():
                if orig is None:
                    os.environ.pop(var, None)
                else:
                    os.environ[var] = orig

    def reset_on_error(self) -> None:
        if self.pool is not None:
            _terminate_pool(self.pool)
            self.pool = None

    def close(self, *, aborting: bool = False) -> None:
        try:
            if self.pool is not None:
                if aborting:
                    _terminate_pool(self.pool)
                else:
                    self.pool.shutdown(wait=True)
                self.pool = None
        finally:
            self.win_job.close()


def _run_pool_batch(
    pool_mgr: _TuningPoolManager,
    specs: Sequence[ScenarioSpec],
    *,
    prepared_scenarios: dict[str, _PreparedTuningScenario],
    thresholds_payload: dict[str, Any],
    hypotheses: tuple[str, ...],
    clean_cache_snapshot: dict[tuple[str, str, int, str], dict[str, str]],
    worker_eval_fn: ScenarioEvalFn | None,
    timeout_s: float | None,
    on_completed: Callable[[ScenarioSpec, BenchmarkRecord], None],
) -> None:
    """Execute scenarios via a bounded sliding worker window with per-scenario timeouts."""
    if not specs:
        return
    pool = pool_mgr.ensure_pool()
    queue: deque[ScenarioSpec] = deque(specs)
    max_in_flight = max(1, min(pool_mgr.workers, len(queue)))
    in_flight: dict[concurrent.futures.Future[dict[str, Any]], tuple[ScenarioSpec, float]] = {}

    def _fill_window() -> None:
        submitted = False
        while queue and len(in_flight) < max_in_flight:
            spec = queue.popleft()
            prep = prepared_scenarios.get(spec.id) if worker_eval_fn is None else None
            fut = pool.submit(
                _tune_scenario_worker,
                spec.model_dump(mode="json"),
                prep,
                thresholds_payload,
                hypotheses,
                clean_cache_snapshot,
                worker_eval_fn,
            )
            in_flight[fut] = (spec, time.monotonic())
            submitted = True
        if submitted:
            pool_mgr.win_job.assign_pool(pool)

    _fill_window()

    try:
        while in_flight:
            wait_timeout: float | None = None
            if timeout_s is not None:
                now = time.monotonic()
                remaining = [
                    max(0.0, timeout_s - (now - start_t)) for _, start_t in in_flight.values()
                ]
                wait_timeout = max(0.01, min(0.1, min(remaining)))

            done, _ = concurrent.futures.wait(
                list(in_flight.keys()),
                timeout=wait_timeout,
                return_when=concurrent.futures.FIRST_COMPLETED,
            )

            for fut in done:
                spec, _ = in_flight.pop(fut)
                try:
                    payload = fut.result()
                    rec = BenchmarkRecord.model_validate(payload)
                    _validate_completed_record(rec, spec.id)
                except BrokenProcessPool as exc:
                    raise TuningError(
                        f"Tuning worker process pool terminated unexpectedly on {spec.id!r}: {exc}"
                    ) from exc
                except TuningError:
                    raise
                except Exception as exc:
                    raise TuningError(
                        f"Tuning worker failed on scenario {spec.id!r}: {type(exc).__name__}: {exc}"
                    ) from exc
                on_completed(spec, rec)

            if timeout_s is not None and in_flight:
                now = time.monotonic()
                for _fut, (spec, start_t) in list(in_flight.items()):
                    if (now - start_t) >= timeout_s:
                        raise TuningError(
                            f"Tuning scenario {spec.id!r} timed out after {timeout_s:.1f}s."
                        )

            _fill_window()
    except BaseException:
        for pending_fut in in_flight:
            pending_fut.cancel()
        pool_mgr.reset_on_error()
        raise


def run_tuning(
    *,
    grid: str | Path,
    out_dir: str | Path,
    tuning_config_path: str | Path | None = None,
    dry_run: bool = False,
    yes: bool = False,
    workers: int = 2,
    timeout_s: float | None = 600.0,
    datasets_config_path: Path | None = None,
    scenario_eval_fn: ScenarioEvalFn | None = None,
) -> TuningReport | TuningDryRunSummary:
    """Execute dev-only coordinate-wise threshold tuning or dry-run runtime probe.

    Raises:
        ValueError: If the grid contains any non-dev scenario/dataset, reserved held-out seed,
            or invalid worker/timeout configuration.
        TuningConfirmationRequired: If estimated runtime exceeds threshold without ``yes=True``.
        TuningInfeasible: If no feasible candidate exists (still writes reports before raising).
        TuningError: If a worker crashes, times out, fails, or produces a non-completed record.
    """
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if timeout_s is not None and timeout_s <= 0.0:
        raise ValueError(f"timeout_s must be > 0 when provided, got {timeout_s}")

    tuning_cfg = load_tuning_config(tuning_config_path)
    stages_cfg: list[dict[str, Any]] = list(tuning_cfg.get("stages") or [])
    if not stages_cfg:
        raise ValueError("Tuning configuration must define non-empty 'stages'.")

    grid_cfg = load_grid_config(grid)
    all_specs = build_grid(grid_cfg)
    tuning_specs, dev_seed, dev_datasets = validate_and_select_dev_tuning_specs(
        all_specs, datasets_config_path=datasets_config_path
    )

    n_scenarios = len(tuning_specs)
    evaluation_count = sum(
        len(stage["values"]) * len(stage["hypotheses"]) * n_scenarios for stage in stages_cfg
    )
    probe_count = min(int(tuning_cfg.get("dry_run_probe_count", 5)), n_scenarios)
    confirm_threshold_s = float(tuning_cfg.get("confirm_runtime_threshold_s", 300.0))
    max_strict_fpr = float(tuning_cfg.get("max_strict_unadjusted_fpr", 0.05))
    grid_name = str(grid_cfg.get("name") or Path(grid).stem)
    run_signature = _canonical_sha256(
        {
            "tuning_cfg": tuning_cfg,
            "dev_seed": dev_seed,
            "scenario_ids": [s.id for s in tuning_specs],
        }
    )

    use_pool = workers > 1 and (scenario_eval_fn is None or _is_picklable_eval_fn(scenario_eval_fn))
    effective_workers = min(workers, max(1, n_scenarios)) if use_pool else 1

    out_path = Path(out_dir)
    with tempfile.TemporaryDirectory(prefix="modelroot_tune_") as tmp_work:
        work_dir = Path(tmp_work)
        prepared_scenarios: dict[str, _PreparedTuningScenario] = {}

        if dry_run or not yes:
            probe_specs = _select_representative_probe_specs(tuning_specs, probe_count)
            stage0_hyps = [str(h) for h in stages_cfg[0]["hypotheses"]]
            probe_cache: dict[tuple[str, str, int, str], dict[str, str]] = {}

            if scenario_eval_fn is None:
                t_prep0 = time.monotonic()
                prepared_scenarios = _prepare_tuning_scenarios(probe_specs, work_dir)
                probe_prep_s = time.monotonic() - t_prep0

                t_eval0 = time.monotonic()
                for idx, sp in enumerate(probe_specs):
                    probe_hyp = [stage0_hyps[idx % len(stage0_hyps)]]
                    rec = _isolated_scenario_runner(
                        sp,
                        Thresholds(),
                        probe_hyp,
                        probe_cache,
                        prepared=prepared_scenarios,
                    )
                    _validate_completed_record(rec, sp.id)
                probe_eval_s = max(1e-6, time.monotonic() - t_eval0)
                probe_runtime_s = max(1e-6, probe_prep_s + probe_eval_s)
                prep_est_s = (probe_prep_s / max(1, probe_count)) * n_scenarios
                serial_eval_est_s = (probe_eval_s / max(1, probe_count)) * evaluation_count
                serial_est_s = prep_est_s + serial_eval_est_s
                est_runtime_s = prep_est_s + (serial_eval_est_s / max(1, effective_workers))
            else:
                probe_prep_s = 0.0
                t_eval0 = time.monotonic()
                for idx, sp in enumerate(probe_specs):
                    probe_hyp = [stage0_hyps[idx % len(stage0_hyps)]]
                    rec = scenario_eval_fn(sp, Thresholds(), probe_hyp, probe_cache)
                    _validate_completed_record(rec, sp.id)
                probe_eval_s = max(1e-6, time.monotonic() - t_eval0)
                probe_runtime_s = probe_eval_s
                serial_est_s = (probe_runtime_s / max(1, probe_count)) * evaluation_count
                est_runtime_s = serial_est_s / max(1, effective_workers)

            summary = TuningDryRunSummary(
                grid_name=grid_name,
                n_tuning_scenarios=n_scenarios,
                dev_seed=dev_seed,
                dev_datasets=dev_datasets,
                workers=workers,
                evaluation_count=evaluation_count,
                probe_count=probe_count,
                probe_runtime_s=probe_runtime_s,
                probe_prep_runtime_s=probe_prep_s,
                probe_eval_runtime_s=probe_eval_s,
                probe_scenario_ids=[sp.id for sp in probe_specs],
                serial_estimated_runtime_s=serial_est_s,
                estimated_runtime_s=est_runtime_s,
                confirm_threshold_s=confirm_threshold_s,
                requires_yes=est_runtime_s > confirm_threshold_s,
            )
            if dry_run:
                return summary
            if est_runtime_s > confirm_threshold_s:
                raise TuningConfirmationRequired(
                    f"Estimated tuning runtime {est_runtime_s:.1f}s exceeds confirmation "
                    f"threshold {confirm_threshold_s:.1f}s ({evaluation_count} evaluations, "
                    f"workers={workers}). Re-run with --yes to proceed."
                )

        checkpoint_path = out_path / "tuning_checkpoint.jsonl"
        checkpoint_records = _load_tuning_checkpoint(checkpoint_path, run_signature=run_signature)

        default_thresholds = Thresholds()
        current_params: dict[str, Any] = default_thresholds.model_dump(mode="json")
        all_candidates: list[TuningCandidateResult] = []
        stage_summaries: list[TuningStageSummary] = []
        overall_feasible = True

        pool_mgr = _TuningPoolManager(workers=effective_workers) if use_pool else None
        aborting = False
        try:
            for stage_cfg in stages_cfg:
                stage_name = str(stage_cfg["name"])
                param_name = str(stage_cfg["param"])
                alias = str(stage_cfg.get("alias", param_name))
                scope = str(stage_cfg.get("scope", "trigger"))
                values = [float(v) for v in stage_cfg["values"]]
                hypotheses = [str(h) for h in stage_cfg["hypotheses"]]

                stage_cands: list[TuningCandidateResult] = []
                for val in values:
                    cand_dict = dict(current_params)
                    cand_dict[param_name] = val
                    cand_thresholds = Thresholds.model_validate(cand_dict)
                    th_hash = _canonical_sha256(cand_dict)

                    # Fresh per-candidate control cache: never reuse diagnostics across candidates
                    cand_control_cache: dict[tuple[str, str, int, str], dict[str, str]] = {}
                    records_by_id: dict[str, BenchmarkRecord] = {}
                    for spec in tuning_specs:
                        ckpt_key = (stage_name, param_name, round(val, 12), th_hash, spec.id)
                        if ckpt_key in checkpoint_records:
                            cached_rec = _validate_completed_record(
                                checkpoint_records[ckpt_key], spec.id
                            )
                            records_by_id[spec.id] = cached_rec
                            if (
                                spec.scenario_class == "clean_control"
                                and cached_rec.result is not None
                            ):
                                rec_algo = _spec_algo(spec)
                                for h_lbl in hypotheses:
                                    ck = (spec.dataset, rec_algo, spec.seed, h_lbl)
                                    cand_control_cache[ck] = dict(cached_rec.result.statuses)

                    missing_specs = [s for s in tuning_specs if s.id not in records_by_id]
                    if missing_specs and scenario_eval_fn is None:
                        prepared_scenarios = _prepare_tuning_scenarios(
                            missing_specs, work_dir, existing=prepared_scenarios
                        )

                    t0 = time.monotonic()
                    if pool_mgr is not None and missing_specs:
                        th_payload = cand_thresholds.model_dump(mode="json")
                        hyp_tuple = tuple(hypotheses)
                        pending_controls = [
                            s for s in missing_specs if s.scenario_class == "clean_control"
                        ]
                        pending_others = [
                            s for s in missing_specs if s.scenario_class != "clean_control"
                        ]

                        def _record_control(
                            sp: ScenarioSpec,
                            rec: BenchmarkRecord,
                            *,
                            _st: str = stage_name,
                            _pr: str = param_name,
                            _vl: float = val,
                            _th: str = th_hash,
                            _hyps: list[str] = hypotheses,
                            _ctrl: dict[tuple[str, str, int, str], dict[str, str]] = (
                                cand_control_cache
                            ),
                            _by_id: dict[str, BenchmarkRecord] = records_by_id,
                        ) -> None:
                            _validate_completed_record(rec, sp.id)
                            entry = _TuningCheckpointEntry(
                                run_signature=run_signature,
                                stage=_st,
                                param=_pr,
                                value=float(_vl),
                                thresholds_hash=_th,
                                scenario_id=sp.id,
                                record=rec,
                            )
                            _append_tuning_checkpoint(entry, checkpoint_path)
                            checkpoint_records[(_st, _pr, round(_vl, 12), _th, sp.id)] = rec
                            _by_id[sp.id] = rec
                            assert rec.result is not None
                            rec_algo = _spec_algo(sp)
                            for h_lbl in _hyps:
                                ck = (sp.dataset, rec_algo, sp.seed, h_lbl)
                                _ctrl[ck] = dict(rec.result.statuses)

                        def _record_other(
                            sp: ScenarioSpec,
                            rec: BenchmarkRecord,
                            *,
                            _st: str = stage_name,
                            _pr: str = param_name,
                            _vl: float = val,
                            _th: str = th_hash,
                            _by_id: dict[str, BenchmarkRecord] = records_by_id,
                        ) -> None:
                            _validate_completed_record(rec, sp.id)
                            entry = _TuningCheckpointEntry(
                                run_signature=run_signature,
                                stage=_st,
                                param=_pr,
                                value=float(_vl),
                                thresholds_hash=_th,
                                scenario_id=sp.id,
                                record=rec,
                            )
                            _append_tuning_checkpoint(entry, checkpoint_path)
                            checkpoint_records[(_st, _pr, round(_vl, 12), _th, sp.id)] = rec
                            _by_id[sp.id] = rec

                        # Phase 1: clean controls populate cand_control_cache deterministically
                        if pending_controls:
                            _run_pool_batch(
                                pool_mgr,
                                pending_controls,
                                prepared_scenarios=prepared_scenarios,
                                thresholds_payload=th_payload,
                                hypotheses=hyp_tuple,
                                clean_cache_snapshot={},
                                worker_eval_fn=scenario_eval_fn,
                                timeout_s=timeout_s,
                                on_completed=_record_control,
                            )

                        # Phase 2: remaining scenarios read frozen control cache snapshot
                        if pending_others:
                            cache_snapshot = {k: dict(v) for k, v in cand_control_cache.items()}
                            _run_pool_batch(
                                pool_mgr,
                                pending_others,
                                prepared_scenarios=prepared_scenarios,
                                thresholds_payload=th_payload,
                                hypotheses=hyp_tuple,
                                clean_cache_snapshot=cache_snapshot,
                                worker_eval_fn=scenario_eval_fn,
                                timeout_s=timeout_s,
                                on_completed=_record_other,
                            )
                    else:
                        for spec in missing_specs:
                            if scenario_eval_fn is not None:
                                rec = scenario_eval_fn(
                                    spec, cand_thresholds, hypotheses, cand_control_cache
                                )
                            else:
                                rec = _isolated_scenario_runner(
                                    spec,
                                    cand_thresholds,
                                    hypotheses,
                                    cand_control_cache,
                                    prepared=prepared_scenarios,
                                )
                            _validate_completed_record(rec, spec.id)
                            ckpt_entry = _TuningCheckpointEntry(
                                run_signature=run_signature,
                                stage=stage_name,
                                param=param_name,
                                value=float(val),
                                thresholds_hash=th_hash,
                                scenario_id=spec.id,
                                record=rec,
                            )
                            _append_tuning_checkpoint(ckpt_entry, checkpoint_path)
                            checkpoint_records[
                                (stage_name, param_name, round(val, 12), th_hash, spec.id)
                            ] = rec
                            records_by_id[spec.id] = rec

                    cand_dt = time.monotonic() - t0
                    cand_records = [records_by_id[s.id] for s in tuning_specs]

                    cand_res = score_tuning_candidate(
                        cand_records,
                        stage_hypotheses=hypotheses,
                        candidate_thresholds=cand_thresholds,
                        default_thresholds=default_thresholds,
                        stage_name=stage_name,
                        param_name=param_name,
                        alias=alias,
                        value=val,
                        max_strict_fpr=max_strict_fpr,
                        runtime_s=cand_dt,
                    )
                    stage_cands.append(cand_res)
                    all_candidates.append(cand_res)

                try:
                    winner = select_best_candidate(stage_cands)
                    current_params[param_name] = winner.value
                    stage_summaries.append(
                        TuningStageSummary(
                            stage=stage_name,
                            param=param_name,
                            alias=alias,
                            scope=scope,
                            hypotheses=hypotheses,
                            selected_value=winner.value,
                            feasible=True,
                            candidates=stage_cands,
                        )
                    )
                except TuningInfeasible:
                    overall_feasible = False
                    stage_summaries.append(
                        TuningStageSummary(
                            stage=stage_name,
                            param=param_name,
                            alias=alias,
                            scope=scope,
                            hypotheses=hypotheses,
                            selected_value=None,
                            feasible=False,
                            candidates=stage_cands,
                        )
                    )
                    break
        except BaseException:
            aborting = True
            raise
        finally:
            if pool_mgr is not None:
                pool_mgr.close(aborting=aborting)

        best_thresholds = Thresholds.model_validate(current_params).model_dump(mode="json")
        draft = TuningReport(
            grid_name=grid_name,
            dev_seed=dev_seed,
            dev_datasets=dev_datasets,
            n_tuning_scenarios=n_scenarios,
            evaluation_count=sum(
                len(s.hypotheses) * n_scenarios for s in stage_summaries for _ in s.candidates
            )
            if stage_summaries
            else evaluation_count,
            max_strict_unadjusted_fpr=max_strict_fpr,
            feasible=overall_feasible,
            best_thresholds=best_thresholds,
            default_thresholds=default_thresholds.model_dump(mode="json"),
            stages=stage_summaries,
            report_hash="",
        )
        report = draft.model_copy(
            update={
                "report_hash": _canonical_sha256(
                    draft.model_dump(mode="json", exclude={"report_hash"})
                )
            }
        )

        _write_tuning_outputs(out_path, all_candidates, report)

        if not overall_feasible:
            raise TuningInfeasible(
                f"Tuning infeasible: no candidate achieved strict unadjusted FPR <= "
                f"{max_strict_fpr:.2%} across negative controls. Report written to {out_path}."
            )
        return report
