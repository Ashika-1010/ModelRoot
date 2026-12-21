"""Benchmark scenario runner and ModelRoot diagnosis pipeline executor (M12/M13).

Integrates dataset loading, failure injection, oracle impact calculation,
clean-control baseline execution, and the actual ModelRoot ``diagnose()`` pipeline.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import copy
import ctypes
import math
import multiprocessing as mp
import os
import signal
import sys
import tempfile
import time
import warnings
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import pandas as pd
from modelroot.config.thresholds import Thresholds
from modelroot.engine.pipeline import diagnose
from modelroot.hypotheses.base import Hypothesis
from modelroot.schemas.config import AnalysisConfig, SplitMode

from modelroot_bench.datasets.registry import get_dataset
from modelroot_bench.guard import HeldoutGuardError
from modelroot_bench.inject import get_injector
from modelroot_bench.inject.base import InjectedScenario
from modelroot_bench.inject.compose import _merge_expected_subtypes
from modelroot_bench.io import (
    append_jsonl_record,
    load_resumable_records,
    rewrite_jsonl_atomic,
)
from modelroot_bench.oracle import oracle_impact
from modelroot_bench.scenario import (
    BenchmarkRecord,
    GroundTruth,
    InjectedFailure,
    ScenarioResult,
    ScenarioSpec,
)


def run_scenario(
    spec: ScenarioSpec,
    build_fn: Callable[[ScenarioSpec], Any],
) -> ScenarioResult:
    """Execute a single benchmark scenario using an injected builder or executor.

    Args:
        spec: Specification of the scenario to run.
        build_fn: Callable that accepts *spec* and executes or builds the scenario,
            returning either a :class:`ScenarioResult`, an :class:`AnalysisResult`,
            or a dictionary of execution outputs.

    Returns:
        A validated :class:`ScenarioResult`.
    """
    t0 = time.monotonic()
    raw = build_fn(spec)
    runtime = time.monotonic() - t0

    if isinstance(raw, ScenarioResult):
        if raw.runtime_s <= 0.0:
            return raw.model_copy(update={"runtime_s": runtime})
        return raw

    if isinstance(raw, dict) and "statuses" in raw:
        return ScenarioResult(
            scenario_id=spec.id,
            statuses=dict(raw.get("statuses", {})),
            top1=raw.get("top1"),
            runtime_s=float(raw.get("runtime_s", runtime)),
            analysis_hash=str(raw.get("analysis_hash", "")),
            control_statuses=dict(raw.get("control_statuses", {})),
            effects=dict(raw.get("effects", {})),
            ranking=list(raw.get("ranking", [])),
        )

    if hasattr(raw, "hypotheses") and hasattr(raw, "reproducibility_hash"):
        statuses: dict[str, str] = {}
        effects: dict[str, float] = {}
        ranking: list[str] = []
        top1: str | None = None

        for h in raw.hypotheses:
            h_type = getattr(getattr(h, "type", None), "value", str(getattr(h, "type", "")))
            subtype = getattr(h, "subtype", None)
            if subtype:
                label = str(subtype) if ":" in str(subtype) else f"{h_type}:{subtype}"
            else:
                label = h_type
            status_val = getattr(getattr(h, "status", None), "value", str(getattr(h, "status", "")))
            statuses[label] = status_val
            ranking.append(label)

            if getattr(h, "effect", None) is not None:
                effects[label] = float(getattr(h.effect, "delta", 0.0))

            if top1 is None and status_val in ("supported", "weakly_supported"):
                top1 = label

        return ScenarioResult(
            scenario_id=spec.id,
            statuses=statuses,
            top1=top1,
            runtime_s=runtime,
            analysis_hash=str(raw.reproducibility_hash),
            effects=effects,
            ranking=ranking,
        )

    raise ValueError(f"Unrecognized output from build_fn: {type(raw)}")


def _with_categorical_metadata(
    base_metadata: dict[str, Any] | None,
    categorical_columns: tuple[str, ...],
) -> dict[str, Any]:
    """Attach declared dataset categorical columns to pipeline metadata without mutating input."""
    merged = copy.deepcopy(base_metadata) if base_metadata else {}
    if not categorical_columns:
        return merged
    existing = list(merged.get("categorical_columns") or [])
    for col in categorical_columns:
        if col not in existing:
            existing.append(col)
    merged["categorical_columns"] = existing
    return merged


_HELDOUT_DATASET_NAMES: frozenset[str] = frozenset({"adult_income", "covertype_1v2"})


def _assert_heldout_allowed(spec: ScenarioSpec, heldout_authorized: bool) -> None:
    is_heldout = spec.role == "heldout" or spec.dataset in _HELDOUT_DATASET_NAMES
    if is_heldout and not heldout_authorized:
        raise HeldoutGuardError(
            f"Refusing unguarded held-out execution for scenario {spec.id!r} "
            f"(dataset={spec.dataset!r}, role={spec.role!r}). "
            "Use guarded `run --grid heldout --frozen FILE --confirm-final`."
        )


def _save_analysis_result(analysis: Any, out_path: Path) -> None:
    if not hasattr(analysis, "model_dump_json"):
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=out_path.parent,
            prefix=f".{out_path.name}.tmp.",
            suffix=".json",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            f.write(analysis.model_dump_json(indent=2) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _run_diagnose_pipeline(
    df: Any,
    target: str,
    positive_class: str,
    model_spec: dict[str, Any],
    seed: int,
    budget_s: int = 120,
    current_df: pd.DataFrame | None = None,
    metadata: dict[str, Any] | None = None,
    *,
    thresholds: Thresholds | None = None,
    hypotheses: list[type[Hypothesis]] | None = None,
) -> Any:
    """Helper to run the actual ModelRoot diagnose pipeline on a DataFrame."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        csv_path = Path(tmp_dir) / "scenario.csv"
        df.to_csv(csv_path, index=False)

        current_path_str: str | None = None
        if current_df is not None:
            curr_path = Path(tmp_dir) / "current.csv"
            current_df.to_csv(curr_path, index=False)
            current_path_str = str(curr_path)

        if "split" in df.columns:
            split_kwargs = {"mode": SplitMode.split_column, "split_column": "split"}
        else:
            split_kwargs = {"mode": SplitMode.single_file, "test_size": 0.2}

        config = AnalysisConfig(
            data_path=str(csv_path),
            target=target,
            positive_class=positive_class,
            split=split_kwargs,
            model_spec=model_spec,
            seed=seed,
            budget_s=budget_s,
            current_path=current_path_str,
            metadata=metadata or {},
        )

        return diagnose(config, hypotheses=hypotheses, thresholds=thresholds)


def execute_scenario(
    spec: ScenarioSpec,
    control_cache: dict[tuple[str, str, int], dict[str, str]] | None = None,
    *,
    thresholds: Thresholds | None = None,
    hypotheses: list[type[Hypothesis]] | None = None,
    analyses_dir: str | Path | None = None,
    _heldout_authorized: bool = False,
) -> BenchmarkRecord:
    """Execute a scenario end-to-end through the ModelRoot diagnosis pipeline.

    Applies failure injection, measures oracle impact, executes matching clean control,
    runs the full ModelRoot pipeline, and bundles the result into a :class:`BenchmarkRecord`.

    Args:
        spec: Scenario specification.
        control_cache: Optional cache mapping (dataset, model_algo, seed) to clean-control statuses.
        thresholds: Optional frozen or candidate :class:`Thresholds` override.
        hypotheses: Optional explicit hypothesis classes passed to ``diagnose()``.
        analyses_dir: Optional directory where full ``AnalysisResult`` JSON files are saved.
        _heldout_authorized: Internal flag set only by the M24 held-out guard.

    Returns:
        Completed :class:`BenchmarkRecord`.
    """
    _assert_heldout_allowed(spec, _heldout_authorized)

    if control_cache is None:
        control_cache = {}

    dataset_spec = get_dataset(spec.dataset)
    base_df = dataset_spec.load()

    # Determine injector
    model_spec: dict[str, Any] = (
        copy.deepcopy(spec.model_spec)
        if isinstance(spec.model_spec, dict)
        else spec.model_spec.model_dump()
    )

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
        merged_scenario_subtypes = dict(injected_scen.ground_truth.expected_subtypes)
        _merge_expected_subtypes(merged_scenario_subtypes, spec.expected_subtypes)
        injected_scen.ground_truth.expected_subtypes = merged_scenario_subtypes

    # Oracle impact calculation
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

    # Run clean control for adjusted FP if not already a clean control
    algo = str(model_spec.get("algorithm", "random_forest"))
    cache_key = (spec.dataset, algo, spec.seed)

    diagnose_kw: dict[str, Any] = {}
    if thresholds is not None:
        diagnose_kw["thresholds"] = thresholds
    if hypotheses is not None:
        diagnose_kw["hypotheses"] = hypotheses

    if spec.scenario_class == "clean_control":
        # The scenario itself is a clean control
        t0 = time.monotonic()
        analysis = _run_diagnose_pipeline(
            df=injected_scen.df,
            target=dataset_spec.target,
            positive_class=dataset_spec.positive,
            model_spec=injected_scen.model_spec,
            seed=spec.seed,
            current_df=injected_scen.current_df,
            metadata=diagnose_metadata,
            **diagnose_kw,
        )
        runtime = time.monotonic() - t0
        if analyses_dir is not None:
            _save_analysis_result(analysis, Path(analyses_dir) / f"{spec.id}.json")
        res = run_scenario(spec, lambda _: analysis).model_copy(update={"runtime_s": runtime})
        control_cache[cache_key] = dict(res.statuses)
        res = res.model_copy(update={"control_statuses": dict(res.statuses)})
        return BenchmarkRecord(
            spec=spec,
            ground_truth=injected_scen.ground_truth,
            result=res,
        )

    # For non-clean scenarios, check control cache or run clean control
    control_statuses = control_cache.get(cache_key)
    if control_statuses is None:
        clean_injector = get_injector("clean_control")
        clean_scen = clean_injector.apply(
            df=base_df,
            dataset_spec=dataset_spec,
            severity="",
            seed=spec.seed,
            model_spec=model_spec,
        )
        clean_metadata = _with_categorical_metadata(
            clean_scen.metadata,
            dataset_spec.categorical_columns,
        )
        clean_analysis = _run_diagnose_pipeline(
            df=clean_scen.df,
            target=dataset_spec.target,
            positive_class=dataset_spec.positive,
            model_spec=clean_scen.model_spec,
            seed=spec.seed,
            metadata=clean_metadata or None,
            **diagnose_kw,
        )
        dummy_spec = spec.model_copy(
            update={"id": f"ctrl_{spec.id}", "scenario_class": "clean_control"}
        )
        clean_res = run_scenario(dummy_spec, lambda _: clean_analysis)
        control_statuses = dict(clean_res.statuses)
        control_cache[cache_key] = control_statuses

    # Run actual scenario
    t0 = time.monotonic()
    analysis = _run_diagnose_pipeline(
        df=injected_scen.df,
        target=dataset_spec.target,
        positive_class=dataset_spec.positive,
        model_spec=injected_scen.model_spec,
        seed=spec.seed,
        current_df=injected_scen.current_df,
        metadata=diagnose_metadata,
        **diagnose_kw,
    )
    runtime = time.monotonic() - t0
    if analyses_dir is not None:
        _save_analysis_result(analysis, Path(analyses_dir) / f"{spec.id}.json")
    res = run_scenario(spec, lambda _: analysis).model_copy(
        update={"runtime_s": runtime, "control_statuses": control_statuses}
    )

    return BenchmarkRecord(
        spec=spec,
        ground_truth=injected_scen.ground_truth,
        result=res,
    )


_WORKER_CONTROL_CACHE: dict[tuple[str, str, int], dict[str, str]] = {}
_WORKER_START_QUEUE: Any = None


@dataclass
class _InFlightTask:
    task_id: int
    spec: ScenarioSpec
    submitted_at: float
    started_at: float | None = None
    exec_elapsed_s: float | None = None
    worker_pid: int | None = None


def _worker_noop(_worker_fn: Callable[[ScenarioSpec], BenchmarkRecord] | None = None) -> bool:
    """Trivial picklable task used to warm worker imports before timeout clocks start."""
    return True


def _model_algo(spec: ScenarioSpec) -> str:
    ms = spec.model_spec
    if isinstance(ms, dict):
        return str(ms.get("algorithm", "random_forest"))
    return str(ms.algorithm)


def _make_error_record(spec: ScenarioSpec, error_msg: str, runtime_s: float) -> BenchmarkRecord:
    """Create a valid BenchmarkRecord with status='error' for failed/timed-out scenarios."""
    distractor_labels = {"label_noise", "missing", "outliers"}
    injected = [
        InjectedFailure(label=inj.label, severity=inj.severity)
        for inj in spec.injections
        if inj.label.strip().lower() not in distractor_labels
        and not inj.label.strip().lower().startswith("hard_negative")
    ]
    distractors = [
        inj.label for inj in spec.injections if inj.label.strip().lower() in distractor_labels
    ]
    gt = GroundTruth(
        injected=injected,
        distractors=distractors,
        impact=0.0,
        no_effect=True,
        expected_subtypes=dict(spec.expected_subtypes),
    )
    res = ScenarioResult(
        scenario_id=spec.id,
        statuses={},
        top1=None,
        runtime_s=max(0.0, float(runtime_s)),
        analysis_hash="",
        control_statuses={},
        effects={},
        ranking=[],
        status="error",
        error=error_msg,
    )
    return BenchmarkRecord(spec=spec, ground_truth=gt, result=res)


def _execute_scenario_worker(
    spec_payload: dict[str, Any],
    seed_control_cache: dict[tuple[str, str, int], dict[str, str]] | None = None,
    worker_fn: Callable[[ScenarioSpec], BenchmarkRecord] | None = None,
    thresholds_payload: dict[str, Any] | None = None,
    analyses_dir_str: str | None = None,
    heldout_authorized: bool = False,
    task_id: int | None = None,
) -> dict[str, Any]:
    """Top-level picklable worker entry point for ProcessPoolExecutor."""
    exec_t0 = time.monotonic()
    if task_id is not None and _WORKER_START_QUEUE is not None:
        with contextlib.suppress(OSError, ValueError):
            _WORKER_START_QUEUE.put(("start", task_id, os.getpid(), exec_t0))

    spec = ScenarioSpec.model_validate(spec_payload)
    if seed_control_cache:
        for k, v in seed_control_cache.items():
            _WORKER_CONTROL_CACHE.setdefault(k, dict(v))
    if worker_fn is not None:
        rec = worker_fn(spec)
    else:
        thresholds = Thresholds.model_validate(thresholds_payload) if thresholds_payload else None
        rec = execute_scenario(
            spec,
            control_cache=_WORKER_CONTROL_CACHE,
            thresholds=thresholds,
            analyses_dir=analyses_dir_str,
            _heldout_authorized=heldout_authorized,
        )
    payload = rec.model_dump(mode="json")
    exec_elapsed = time.monotonic() - exec_t0
    if task_id is not None and _WORKER_START_QUEUE is not None:
        with contextlib.suppress(OSError, ValueError):
            _WORKER_START_QUEUE.put(("finish", task_id, exec_elapsed))
    return payload


class _IoCounters(ctypes.Structure):
    _fields_: ClassVar[list[tuple[str, Any]]] = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JobBasicLimitInfo(ctypes.Structure):
    _fields_: ClassVar[list[tuple[str, Any]]] = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _JobExtendedLimitInfo(ctypes.Structure):
    _fields_: ClassVar[list[tuple[str, Any]]] = [
        ("BasicLimitInformation", _JobBasicLimitInfo),
        ("IoInfo", _IoCounters),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


class _WinWorkerJob:
    """Windows Job Object with KILL_ON_JOB_CLOSE so workers die if parent is hard-killed."""

    def __init__(self) -> None:
        self._kernel32: Any = None
        self._handle: int | None = None
        self.assigned_pids: set[int] = set()
        self.unavailable_reason: str | None = None
        if sys.platform != "win32":
            self.unavailable_reason = "not win32"
            return
        win_dll = getattr(ctypes, "WinDLL", None)
        if win_dll is None:
            self.unavailable_reason = "ctypes.WinDLL unavailable"
            warnings.warn(
                "Windows Job Object worker cleanup unavailable (ctypes.WinDLL missing).",
                RuntimeWarning,
                stacklevel=2,
            )
            return
        try:
            k32 = win_dll("kernel32", use_last_error=True)
            k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
            k32.CreateJobObjectW.restype = wintypes.HANDLE
            k32.SetInformationJobObject.argtypes = [
                wintypes.HANDLE,
                ctypes.c_int,
                wintypes.LPVOID,
                wintypes.DWORD,
            ]
            k32.SetInformationJobObject.restype = wintypes.BOOL
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            k32.AssignProcessToJobObject.restype = wintypes.BOOL
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle.restype = wintypes.BOOL

            job = k32.CreateJobObjectW(None, None)
            if not job:
                err = ctypes.get_last_error()
                self.unavailable_reason = f"CreateJobObjectW failed (winerr={err})"
                warnings.warn(
                    f"Windows Job Object setup failed ({self.unavailable_reason}); "
                    "hard-killing the parent process may leave worker processes running.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return
            info = _JobExtendedLimitInfo()
            info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
            if not ok:
                err = ctypes.get_last_error()
                k32.CloseHandle(job)
                self.unavailable_reason = f"SetInformationJobObject failed (winerr={err})"
                warnings.warn(
                    f"Windows Job Object configuration failed ({self.unavailable_reason}); "
                    "hard-killing the parent process may leave worker processes running.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                return
            self._kernel32 = k32
            self._handle = int(job)
        except OSError as exc:
            self._handle = None
            self.unavailable_reason = f"Job Object setup error: {exc}"
            warnings.warn(
                f"Windows Job Object setup failed ({self.unavailable_reason}); "
                "hard-killing the parent process may leave worker processes running.",
                RuntimeWarning,
                stacklevel=2,
            )

    @property
    def active(self) -> bool:
        return self._handle is not None and self._kernel32 is not None

    def assign_pool(self, pool: ProcessPoolExecutor) -> None:
        if sys.platform != "win32" or self._handle is None or self._kernel32 is None:
            return
        procs = getattr(pool, "_processes", None)
        if not isinstance(procs, dict):
            return
        for proc in list(procs.values()):
            pid = getattr(proc, "pid", None)
            if not isinstance(pid, int) or pid <= 0 or pid in self.assigned_pids:
                continue
            proc_h: int | None = None
            try:
                # PROCESS_SET_QUOTA (0x0100) | PROCESS_TERMINATE (0x0001)
                proc_h = self._kernel32.OpenProcess(0x0101, False, pid)
                if not proc_h:
                    err = ctypes.get_last_error()
                    if err != 87:  # ERROR_INVALID_PARAMETER (process already exited)
                        warnings.warn(
                            f"OpenProcess failed for worker PID {pid} (winerr={err}); "
                            "worker is not protected by kill-on-job-close.",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                    continue
                ok = self._kernel32.AssignProcessToJobObject(self._handle, proc_h)
                if not ok:
                    err = ctypes.get_last_error()
                    warnings.warn(
                        f"AssignProcessToJobObject failed for worker PID {pid} (winerr={err}); "
                        "worker is not protected by kill-on-job-close.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    continue
                self.assigned_pids.add(pid)
            except OSError as exc:
                warnings.warn(
                    f"Job Object assignment error for worker PID {pid}: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
            finally:
                if proc_h:
                    with contextlib.suppress(OSError):
                        self._kernel32.CloseHandle(proc_h)

    def untrack_pool(self, pool: ProcessPoolExecutor) -> None:
        procs = getattr(pool, "_processes", None)
        if not isinstance(procs, dict):
            return
        for proc in list(procs.values()):
            pid = getattr(proc, "pid", None)
            if isinstance(pid, int):
                self.assigned_pids.discard(pid)

    def close(self) -> None:
        if self._handle is not None and self._kernel32 is not None:
            with contextlib.suppress(OSError):
                self._kernel32.CloseHandle(self._handle)
            self._handle = None
        self.assigned_pids.clear()


def _init_worker_process(start_queue: Any = None) -> None:
    """Configure worker start-signal queue and child parent-death termination on Linux."""
    global _WORKER_START_QUEUE
    _WORKER_START_QUEUE = start_queue
    if sys.platform.startswith("linux"):
        try:
            cdll = getattr(ctypes, "CDLL", None)
            if cdll is not None:
                libc = cdll(None)
                prctl = getattr(libc, "prctl", None)
                if prctl is not None:
                    # PR_SET_PDEATHSIG = 1
                    prctl(1, signal.SIGKILL)
        except (OSError, AttributeError):
            pass


def _terminate_pool(pool: ProcessPoolExecutor) -> None:
    """Terminate any running worker processes and shut down an executor without hanging."""
    try:
        procs = getattr(pool, "_processes", None)
        if isinstance(procs, dict):
            proc_list = list(procs.values())
            for proc in proc_list:
                with contextlib.suppress(OSError, ValueError):
                    if proc.is_alive():
                        proc.terminate()
            for proc in proc_list:
                with contextlib.suppress(OSError, ValueError):
                    proc.join(timeout=1.0)
                    if proc.is_alive():
                        proc.kill()
                        proc.join(timeout=1.0)
    finally:
        with contextlib.suppress(OSError, ValueError, RuntimeError):
            pool.shutdown(wait=False, cancel_futures=True)


def _close_start_queue(start_queue: Any) -> None:
    if start_queue is not None:
        with contextlib.suppress(OSError, ValueError, AttributeError):
            start_queue.close()


def _drain_start_queue(
    start_queue: Any,
    task_by_id: dict[int, _InFlightTask],
) -> None:
    """Drain non-blocking worker start/finish timestamps into in-flight task records."""
    if start_queue is None:
        return
    while True:
        try:
            if start_queue.empty():
                break
            event = start_queue.get()
        except (OSError, ValueError, EOFError):
            break
        if not isinstance(event, tuple) or len(event) < 3:
            continue
        kind, task_id = event[0], event[1]
        if not isinstance(task_id, int) or isinstance(task_id, bool):
            continue
        task = task_by_id.get(task_id)
        if task is None:
            continue
        if kind == "start":
            if len(event) < 4:
                continue
            worker_pid, start_ts = event[2], event[3]
            if (
                not isinstance(worker_pid, int)
                or isinstance(worker_pid, bool)
                or worker_pid <= 0
                or not isinstance(start_ts, int | float)
                or isinstance(start_ts, bool)
            ):
                continue
            start_ts_f = float(start_ts)
            if not math.isfinite(start_ts_f) or start_ts_f < 0.0:
                continue
            if task.started_at is None:
                task.started_at = start_ts_f
                task.worker_pid = worker_pid
        elif kind == "finish":
            elapsed_val = event[2]
            if not isinstance(elapsed_val, int | float) or isinstance(elapsed_val, bool):
                continue
            elapsed_f = float(elapsed_val)
            if not math.isfinite(elapsed_f) or elapsed_f < 0.0:
                continue
            task.exec_elapsed_s = elapsed_f


def _run_pool_phases(
    phases: Sequence[Sequence[ScenarioSpec]],
    *,
    workers: int,
    timeout_s: float | None,
    shared_control_cache: dict[tuple[str, str, int], dict[str, str]],
    worker_fn: Callable[[ScenarioSpec], BenchmarkRecord] | None,
    on_record: Callable[[BenchmarkRecord], None],
    thresholds: Thresholds | None = None,
    analyses_dir: str | Path | None = None,
    heldout_authorized: bool = False,
) -> None:
    """Execute ordered scenario phases using ProcessPoolExecutor with hard timeouts."""
    non_empty_phases = [deque(p) for p in phases if p]
    if not non_empty_phases:
        return

    thresholds_payload = thresholds.model_dump(mode="json") if thresholds is not None else None
    analyses_dir_str = str(analyses_dir) if analyses_dir is not None else None
    dispatch_grace_s = max(30.0, timeout_s * 4.0) if timeout_s is not None else None

    pool: ProcessPoolExecutor | None = None
    start_queue: Any = None
    pool_workers = 0
    pool_tainted = False
    taint_reason = "scenario timeout"
    unwinding_error = False
    win_job = _WinWorkerJob()
    next_task_id = 0

    def _dispose_pool(*, terminate: bool) -> None:
        nonlocal pool, start_queue
        if pool is not None:
            win_job.untrack_pool(pool)
            if terminate:
                _terminate_pool(pool)
            else:
                pool.shutdown(wait=True)
            pool = None
        _close_start_queue(start_queue)
        start_queue = None

    def _ensure_pool(remaining_count: int) -> ProcessPoolExecutor:
        nonlocal pool, start_queue, pool_workers, pool_tainted, taint_reason
        if pool is not None and not pool_tainted:
            return pool
        if pool is not None:
            _dispose_pool(terminate=True)
        pool_workers = max(1, min(workers, remaining_count))
        mp_ctx = mp.get_context()
        start_queue = mp_ctx.SimpleQueue()
        pool = ProcessPoolExecutor(
            max_workers=pool_workers,
            mp_context=mp_ctx,
            initializer=_init_worker_process,
            initargs=(start_queue,),
        )
        pool_tainted = False
        taint_reason = "scenario timeout"
        warmup_futs = [pool.submit(_worker_noop, worker_fn) for _ in range(pool_workers)]
        for wf in warmup_futs:
            wf.result(timeout=60.0)
        win_job.assign_pool(pool)
        return pool

    try:
        for phase_idx, queue in enumerate(non_empty_phases):
            remaining_after = sum(len(q) for q in non_empty_phases[phase_idx:])
            while queue:
                active_pool = _ensure_pool(max(len(queue), remaining_after))
                in_flight: dict[concurrent.futures.Future[dict[str, Any]], _InFlightTask] = {}
                task_by_id: dict[int, _InFlightTask] = {}
                cache_snapshot = dict(shared_control_cache)

                def _submit_next(
                    _active_pool: ProcessPoolExecutor = active_pool,
                    _queue: deque[ScenarioSpec] = queue,
                    _cache_snapshot: dict[tuple[str, str, int], dict[str, str]] = cache_snapshot,
                    _in_flight: dict[
                        concurrent.futures.Future[dict[str, Any]], _InFlightTask
                    ] = in_flight,
                    _task_by_id: dict[int, _InFlightTask] = task_by_id,
                ) -> None:
                    nonlocal next_task_id
                    spec = _queue.popleft()
                    next_task_id += 1
                    tid = next_task_id
                    fut = _active_pool.submit(
                        _execute_scenario_worker,
                        spec.model_dump(mode="json"),
                        _cache_snapshot,
                        worker_fn,
                        thresholds_payload,
                        analyses_dir_str,
                        heldout_authorized,
                        tid,
                    )
                    task = _InFlightTask(
                        task_id=tid,
                        spec=spec,
                        submitted_at=time.monotonic(),
                    )
                    _in_flight[fut] = task
                    _task_by_id[tid] = task

                while queue and not pool_tainted and len(in_flight) < pool_workers:
                    _submit_next()
                win_job.assign_pool(active_pool)

                while in_flight:
                    now = time.monotonic()
                    _drain_start_queue(start_queue, task_by_id)

                    wait_timeout: float | None = None
                    if timeout_s is not None:
                        assert dispatch_grace_s is not None
                        remaining: list[float] = []
                        for task in in_flight.values():
                            if task.started_at is not None:
                                remaining.append(max(0.0, timeout_s - (now - task.started_at)))
                            else:
                                rem_disp = max(0.0, dispatch_grace_s - (now - task.submitted_at))
                                remaining.append(min(0.02, rem_disp))
                        wait_timeout = max(0.005, min(0.05, min(remaining)))

                    done, _ = concurrent.futures.wait(
                        list(in_flight.keys()),
                        timeout=wait_timeout,
                        return_when=concurrent.futures.FIRST_COMPLETED,
                    )

                    now = time.monotonic()
                    _drain_start_queue(start_queue, task_by_id)

                    # 1. Check expired/over-budget tasks BEFORE accepting completed futures.
                    expired_futs: list[concurrent.futures.Future[dict[str, Any]]] = []
                    if timeout_s is not None:
                        assert dispatch_grace_s is not None
                        for fut, task in list(in_flight.items()):
                            if task.started_at is not None:
                                wall_expired = (now - task.started_at) >= timeout_s
                            else:
                                wall_expired = (now - task.submitted_at) >= dispatch_grace_s
                            exec_expired = (
                                fut in done
                                and task.exec_elapsed_s is not None
                                and task.exec_elapsed_s >= timeout_s
                            )
                            if wall_expired or exec_expired:
                                expired_futs.append(fut)

                    for fut in expired_futs:
                        task = in_flight.pop(fut)
                        task_by_id.pop(task.task_id, None)
                        done.discard(fut)
                        fut.cancel()
                        pool_tainted = True
                        taint_reason = "scenario timeout"
                        elapsed = (
                            (now - task.started_at)
                            if task.started_at is not None
                            else (now - task.submitted_at)
                        )
                        if task.exec_elapsed_s is not None:
                            elapsed = max(elapsed, task.exec_elapsed_s)
                        on_record(
                            _make_error_record(
                                task.spec,
                                f"Scenario timed out after {timeout_s:.1f}s",
                                runtime_s=elapsed,
                            )
                        )

                    # 2. Process remaining non-expired completed futures.
                    for fut in done:
                        if fut not in in_flight:
                            continue
                        task = in_flight.pop(fut)
                        task_by_id.pop(task.task_id, None)
                        if task.exec_elapsed_s is not None:
                            dt = task.exec_elapsed_s
                        elif task.started_at is not None:
                            dt = now - task.started_at
                        else:
                            dt = now - task.submitted_at
                        try:
                            rec_payload = fut.result()
                            rec = BenchmarkRecord.model_validate(rec_payload)
                        except BrokenProcessPool as exc:
                            pool_tainted = True
                            taint_reason = "worker pool failure"
                            rec = _make_error_record(
                                task.spec,
                                f"Worker process pool broken: {exc}",
                                runtime_s=dt,
                            )
                        except Exception as exc:
                            rec = _make_error_record(
                                task.spec,
                                f"{type(exc).__name__}: {exc}",
                                runtime_s=dt,
                            )
                        on_record(rec)

                    # 3. Terminate tainted pool immediately without waiting for other tasks.
                    if pool_tainted:
                        aborted_tasks = list(in_flight.values())
                        for rem_fut in list(in_flight.keys()):
                            rem_fut.cancel()
                        in_flight.clear()
                        task_by_id.clear()
                        _dispose_pool(terminate=True)
                        abort_now = time.monotonic()
                        for aborted in aborted_tasks:
                            aborted_dt = (
                                (abort_now - aborted.started_at)
                                if aborted.started_at is not None
                                else (abort_now - aborted.submitted_at)
                            )
                            on_record(
                                _make_error_record(
                                    aborted.spec,
                                    f"Worker pool terminated during {taint_reason} cleanup",
                                    runtime_s=aborted_dt,
                                )
                            )
                        break

                    while queue and not pool_tainted and len(in_flight) < pool_workers:
                        _submit_next()
                    if not pool_tainted:
                        win_job.assign_pool(active_pool)

                if pool_tainted and pool is not None:
                    _dispose_pool(terminate=True)
    except BaseException:
        unwinding_error = True
        raise
    finally:
        if pool is not None or start_queue is not None:
            _dispose_pool(terminate=(pool_tainted or unwinding_error))
        win_job.close()


def execute_grid(
    specs: Sequence[ScenarioSpec],
    out_path: str | Path | None = None,
    *,
    workers: int = 1,
    timeout_s: float | None = None,
    resume: bool = True,
    progress_callback: Callable[[int, int, BenchmarkRecord], None] | None = None,
    worker_fn: Callable[[ScenarioSpec], BenchmarkRecord] | None = None,
    thresholds: Thresholds | None = None,
    analyses_dir: str | Path | None = None,
    _heldout_authorized: bool = False,
) -> list[BenchmarkRecord]:
    """Execute a sequence of benchmark scenarios with parallelism, timeouts, and JSONL resume.

    Args:
        specs: Ordered scenario specifications to run.
        out_path: Optional JSONL output file for streaming persistence and resume.
        workers: Number of worker processes (``1`` without timeout runs serially in-process).
        timeout_s: Optional per-scenario wall-clock timeout in seconds; timed-out scenarios
            are recorded with ``result.status == 'error'`` instead of crashing the batch.
        resume: If ``True`` and ``out_path`` exists, skips already-completed scenario IDs,
            recovers from truncated trailing lines, and deduplicates repeated IDs.
        progress_callback: Optional callback invoked as ``(completed_total, grid_total, record)``
            whenever a scenario finishes or errors.
        worker_fn: Optional picklable top-level callable ``(ScenarioSpec) -> BenchmarkRecord``
            for dependency injection in tests.
        thresholds: Optional frozen or candidate :class:`Thresholds` override.
        analyses_dir: Optional directory for persisting ``AnalysisResult`` JSON artifacts.
        _heldout_authorized: Internal flag set only by the M24 held-out guard.

    Returns:
        Completed/error :class:`BenchmarkRecord` list ordered to match unique *specs*.
    """
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if timeout_s is not None and timeout_s <= 0.0:
        raise ValueError(f"timeout_s must be > 0 when provided, got {timeout_s}")

    # Enforce M24 held-out guard before creating outputs or running any scenario
    for s in specs:
        _assert_heldout_allowed(s, _heldout_authorized)

    # Deduplicate input scenario specs by ID preserving first occurrence
    unique_specs: list[ScenarioSpec] = []
    seen_ids: set[str] = set()
    for s in specs:
        if s.id not in seen_ids:
            seen_ids.add(s.id)
            unique_specs.append(s)

    records_by_id: dict[str, BenchmarkRecord] = {}
    out_file = Path(out_path) if out_path is not None else None
    if out_file is not None:
        if resume and out_file.exists():
            completed_records, _ = load_resumable_records(out_file)
            rewrite_jsonl_atomic(completed_records, out_file)
            for rec in completed_records:
                if rec.spec.id in seen_ids:
                    records_by_id[rec.spec.id] = rec
        else:
            rewrite_jsonl_atomic([], out_file)

    shared_control_cache: dict[tuple[str, str, int], dict[str, str]] = {}
    for rec in records_by_id.values():
        if (
            rec.spec.scenario_class == "clean_control"
            and rec.result is not None
            and rec.result.status == "completed"
        ):
            key = (rec.spec.dataset, _model_algo(rec.spec), rec.spec.seed)
            shared_control_cache[key] = dict(rec.result.statuses)

    pending_specs = [s for s in unique_specs if s.id not in records_by_id]
    total_count = len(unique_specs)

    def _on_record(rec: BenchmarkRecord) -> None:
        records_by_id[rec.spec.id] = rec
        if (
            rec.spec.scenario_class == "clean_control"
            and rec.result is not None
            and rec.result.status == "completed"
        ):
            key = (rec.spec.dataset, _model_algo(rec.spec), rec.spec.seed)
            shared_control_cache[key] = dict(rec.result.statuses)
        if out_file is not None:
            append_jsonl_record(rec, out_file)
        if progress_callback is not None:
            progress_callback(len(records_by_id), total_count, rec)

    if pending_specs:
        if workers == 1 and timeout_s is None:
            for spec in pending_specs:
                t0 = time.monotonic()
                try:
                    if worker_fn is not None:
                        rec = worker_fn(spec)
                    else:
                        rec = execute_scenario(
                            spec,
                            control_cache=shared_control_cache,
                            thresholds=thresholds,
                            analyses_dir=analyses_dir,
                            _heldout_authorized=_heldout_authorized,
                        )
                except Exception as exc:
                    rec = _make_error_record(
                        spec,
                        f"{type(exc).__name__}: {exc}",
                        runtime_s=time.monotonic() - t0,
                    )
                _on_record(rec)
        else:
            pending_controls = [s for s in pending_specs if s.scenario_class == "clean_control"]
            pending_others = [s for s in pending_specs if s.scenario_class != "clean_control"]

            _run_pool_phases(
                [pending_controls, pending_others],
                workers=workers,
                timeout_s=timeout_s,
                shared_control_cache=shared_control_cache,
                worker_fn=worker_fn,
                on_record=_on_record,
                thresholds=thresholds,
                analyses_dir=analyses_dir,
                heldout_authorized=_heldout_authorized,
            )

    return [records_by_id[s.id] for s in unique_specs if s.id in records_by_id]
