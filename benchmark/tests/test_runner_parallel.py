"""Tests for M23 parallel, resumable, timeout-safe runner and manifest generation."""

from __future__ import annotations

import concurrent.futures
import contextlib
import ctypes
import os
import pathlib
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from ctypes import wintypes
from typing import Any, ClassVar

import pytest

from modelroot_bench.grid import build_grid, load_grid_config
from modelroot_bench.io import read_benchmark_records
from modelroot_bench.manifest import (
    build_manifest,
    compute_manifest_hash,
    read_manifest,
    write_manifest,
)
from modelroot_bench.runner import execute_grid
from modelroot_bench.scenario import (
    BenchmarkRecord,
    GroundTruth,
    ScenarioResult,
    ScenarioSpec,
)
from modelroot_bench.scoring import score


def _make_test_specs(n: int = 6) -> list[ScenarioSpec]:
    return [
        ScenarioSpec(
            id=f"scen_{i:02d}",
            dataset="synthetic_easy",
            model_spec={"algorithm": "decision_tree", "params": {"max_depth": 4}},
            scenario_class="clean_control" if i == 0 else "single_failure",
            injections=[],
            seed=100 + i,
            role="dev",
        )
        for i in range(n)
    ]


def _picklable_fast_or_slow_worker(spec: ScenarioSpec) -> BenchmarkRecord:
    """Top-level picklable worker that sleeps on designated IDs and finishes fast otherwise."""
    if "slow" in spec.id:
        time.sleep(60.0)
    if "boom" in spec.id:
        raise RuntimeError(f"simulated worker crash for {spec.id}")
    time.sleep(0.02)
    return BenchmarkRecord(
        spec=spec,
        ground_truth=GroundTruth(injected=[], impact=0.05, no_effect=False),
        result=ScenarioResult(
            scenario_id=spec.id,
            statuses={"overfitting": "supported"},
            top1="overfitting",
            runtime_s=0.02,
            analysis_hash=f"hash_{spec.id}",
            control_statuses={"overfitting": "not_triggered"},
            effects={"overfitting": 0.05},
            ranking=["overfitting"],
            status="completed",
        ),
    )


def _picklable_deterministic_worker(spec: ScenarioSpec) -> BenchmarkRecord:
    """Top-level deterministic worker for fast kill-and-resume and duplicate-ID tests."""
    time.sleep(0.15)
    return BenchmarkRecord(
        spec=spec,
        ground_truth=GroundTruth(injected=[], impact=0.04, no_effect=False),
        result=ScenarioResult(
            scenario_id=spec.id,
            statuses={"overfitting": "weakly_supported", "imbalance": "not_triggered"},
            top1="overfitting",
            runtime_s=0.15,
            analysis_hash=f"det_{spec.id}_{spec.seed}",
            control_statuses={"overfitting": "not_triggered", "imbalance": "not_triggered"},
            effects={"overfitting": 0.04},
            ranking=["overfitting", "imbalance"],
            status="completed",
        ),
    )


def _picklable_timed_worker(spec: ScenarioSpec) -> BenchmarkRecord:
    """Top-level worker whose execution sleep is driven by ``model_spec['params']['sleep_s']``."""
    params = (
        spec.model_spec.get("params", {})
        if isinstance(spec.model_spec, dict)
        else spec.model_spec.params
    )
    sleep_s = float(params.get("sleep_s", 0.02))
    time.sleep(sleep_s)
    return BenchmarkRecord(
        spec=spec,
        ground_truth=GroundTruth(injected=[], impact=0.05, no_effect=False),
        result=ScenarioResult(
            scenario_id=spec.id,
            statuses={"overfitting": "supported"},
            top1="overfitting",
            runtime_s=sleep_s,
            analysis_hash=f"timed_{spec.id}_{spec.seed}",
            control_statuses={"overfitting": "not_triggered"},
            effects={"overfitting": 0.05},
            ranking=["overfitting"],
            status="completed",
        ),
    )


def test_manifest_versions_hashes_and_stability(tmp_path: pathlib.Path) -> None:
    specs = _make_test_specs(4)
    records = execute_grid(specs, workers=1, worker_fn=_picklable_deterministic_worker)

    m1 = build_manifest(
        grid_name="mini_test",
        specs=specs,
        records=records,
        workers=4,
        timeout_s=60,
    )
    m2 = build_manifest(
        grid_name="mini_test",
        specs=specs,
        records=list(reversed(records)),
        workers=4,
        timeout_s=60,
    )

    assert m1.schema_version == "1.0"
    assert m1.n_scenarios == 4
    assert m1.n_completed == 4
    assert m1.n_errors == 0
    assert m1.manifest_hash
    # Order-independent across records and deterministic across calls
    assert m1.manifest_hash == m2.manifest_hash
    assert m1.results_sha256 == m2.results_sha256
    assert m1.grid_sha256 == m2.grid_sha256
    assert m1.thresholds_sha256 == m2.thresholds_sha256
    assert compute_manifest_hash(m1) == m1.manifest_hash

    for req_key in ("modelroot", "modelroot_bench", "rule_set", "core_schema", "python"):
        assert req_key in m1.versions
        assert m1.versions[req_key]

    manifest_path = tmp_path / "run.manifest.json"
    write_manifest(m1, manifest_path)
    loaded = read_manifest(manifest_path)
    assert loaded.manifest_hash == m1.manifest_hash
    assert loaded.model_dump() == m1.model_dump()


def test_write_manifest_atomic_and_cleans_temp_on_failure(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    specs = _make_test_specs(2)
    m_orig = build_manifest(grid_name="atomic_orig", specs=specs, workers=1, timeout_s=60)
    m_new = build_manifest(grid_name="atomic_new", specs=specs, workers=2, timeout_s=60)
    manifest_path = tmp_path / "manifest.json"

    write_manifest(m_orig, manifest_path)
    assert list(tmp_path.iterdir()) == [manifest_path]

    def _failing_replace(_src: object, _dst: object) -> None:
        raise OSError("simulated atomic replace failure")

    monkeypatch.setattr(os, "replace", _failing_replace)
    with pytest.raises(OSError, match="simulated atomic replace failure"):
        write_manifest(m_new, manifest_path)

    # Temp file must be cleaned up and original manifest must remain intact
    assert list(tmp_path.iterdir()) == [manifest_path]
    assert read_manifest(manifest_path).grid_name == "atomic_orig"


def test_terminate_pool_ignores_exited_and_failing_workers_and_cleans_remaining() -> None:
    """_terminate_pool handles exited/failing workers without skipping remaining workers."""
    from types import SimpleNamespace

    from modelroot_bench.runner import _terminate_pool

    calls: list[str] = []

    class _FakeProc:
        def __init__(self, name: str, mode: str) -> None:
            self.name = name
            self.mode = mode

        def is_alive(self) -> bool:
            calls.append(f"{self.name}:is_alive")
            if self.mode == "closed_on_alive":
                raise ValueError("process object is closed")
            if self.mode == "already_exited":
                return False
            if self.mode == "race_on_terminate":
                return True
            return self.mode == "still_alive_after_join"

        def terminate(self) -> None:
            calls.append(f"{self.name}:terminate")
            if self.mode == "race_on_terminate":
                raise ProcessLookupError("worker exited before terminate")

        def join(self, timeout: float | None = None) -> None:
            calls.append(f"{self.name}:join({timeout})")
            if self.mode == "race_on_terminate":
                raise OSError("handle closed during join")

        def kill(self) -> None:
            calls.append(f"{self.name}:kill")

    fake_procs = {
        1: _FakeProc("exited", "already_exited"),
        2: _FakeProc("race", "race_on_terminate"),
        3: _FakeProc("closed", "closed_on_alive"),
        4: _FakeProc("stubborn", "still_alive_after_join"),
    }

    def _fake_shutdown(wait: bool = True, cancel_futures: bool = False) -> None:
        calls.append(f"shutdown(wait={wait},cancel={cancel_futures})")

    fake_pool = SimpleNamespace(_processes=fake_procs, shutdown=_fake_shutdown)
    _terminate_pool(fake_pool)  # type: ignore[arg-type]

    assert "stubborn:terminate" in calls
    assert "stubborn:kill" in calls
    assert "shutdown(wait=False,cancel=True)" in calls


def test_win_worker_job_explicit_warning_on_failure_and_delayed_pid_assignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Job Object setup/assignment failures warn explicitly and new worker PIDs get assigned."""
    from types import SimpleNamespace

    from modelroot_bench.runner import _WinWorkerJob

    monkeypatch.setattr(sys, "platform", "win32")

    class _FakeKernel32Fail:
        class _Fn:
            argtypes: ClassVar[list[Any]] = []
            restype: Any = None

            def __init__(self, rv: int) -> None:
                self.rv = rv

            def __call__(self, *_args: Any) -> int:
                return self.rv

        def __init__(self) -> None:
            self.CreateJobObjectW = self._Fn(0)
            self.SetInformationJobObject = self._Fn(0)
            self.OpenProcess = self._Fn(0)
            self.AssignProcessToJobObject = self._Fn(0)
            self.CloseHandle = self._Fn(1)

    monkeypatch.setattr(ctypes, "WinDLL", lambda *_a, **_kw: _FakeKernel32Fail(), raising=False)
    with pytest.warns(RuntimeWarning, match="Windows Job Object setup failed"):
        job_fail = _WinWorkerJob()
    assert job_fail.active is False
    assert job_fail.unavailable_reason is not None

    # Now test AssignProcessToJobObject failure warning & retry + subsequent PID assignment
    assigned_calls: list[int] = []

    class _FakeKernel32Partial(_FakeKernel32Fail):
        def __init__(self) -> None:
            super().__init__()
            self.CreateJobObjectW = self._Fn(100)
            self.SetInformationJobObject = self._Fn(1)
            self.OpenProcess = self._Fn(200)
            self.fail_first = True

            def _assign(_job: int, _proc_h: int) -> int:
                assigned_calls.append(len(assigned_calls) + 1)
                if self.fail_first:
                    self.fail_first = False
                    return 0
                return 1

            self.AssignProcessToJobObject = _assign  # type: ignore[assignment]

    monkeypatch.setattr(ctypes, "WinDLL", lambda *_a, **_kw: _FakeKernel32Partial(), raising=False)
    job = _WinWorkerJob()
    assert job.active is True
    fake_pool = SimpleNamespace(_processes={101: SimpleNamespace(pid=101)})
    with pytest.warns(RuntimeWarning, match="AssignProcessToJobObject failed for worker PID 101"):
        job.assign_pool(fake_pool)  # type: ignore[arg-type]
    assert 101 not in job.assigned_pids

    # Delayed/new worker PID 202 joins pool later and gets assigned cleanly
    fake_pool._processes[202] = SimpleNamespace(pid=202)
    job.assign_pool(fake_pool)  # type: ignore[arg-type]
    assert job.assigned_pids == {101, 202}
    job.close()
    assert job.assigned_pids == set()


def _win_kernel32() -> Any:
    """Return kernel32 WinDLL with explicit 64-bit-safe HANDLE argtypes/restypes."""
    win_dll = getattr(ctypes, "WinDLL", None)
    if win_dll is None:
        return None
    k32 = win_dll("kernel32", use_last_error=True)
    k32.CreateToolhelp32Snapshot.argtypes = [wintypes.DWORD, wintypes.DWORD]
    k32.CreateToolhelp32Snapshot.restype = wintypes.HANDLE
    k32.Process32FirstW.argtypes = [wintypes.HANDLE, wintypes.LPVOID]
    k32.Process32FirstW.restype = wintypes.BOOL
    k32.Process32NextW.argtypes = [wintypes.HANDLE, wintypes.LPVOID]
    k32.Process32NextW.restype = wintypes.BOOL
    k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k32.GetExitCodeProcess.restype = wintypes.BOOL
    k32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
    k32.TerminateProcess.restype = wintypes.BOOL
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.restype = wintypes.BOOL
    return k32


def _get_descendant_pids(root_pid: int) -> set[int]:
    """Return active descendant PIDs of *root_pid* using stdlib OS APIs."""
    parent_to_children: dict[int, list[int]] = {}
    if sys.platform == "win32":

        class _ProcessEntry32W(ctypes.Structure):
            _fields_: ClassVar[list[tuple[str, Any]]] = [
                ("dwSize", wintypes.DWORD),
                ("cntUsage", wintypes.DWORD),
                ("th32ProcessID", wintypes.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", wintypes.DWORD),
                ("cntThreads", wintypes.DWORD),
                ("th32ParentProcessID", wintypes.DWORD),
                ("pcPriClassBase", ctypes.c_long),
                ("dwFlags", wintypes.DWORD),
                ("szExeFile", wintypes.WCHAR * 260),
            ]

        k32 = _win_kernel32()
        if k32 is None:
            return set()
        snap = k32.CreateToolhelp32Snapshot(0x00000002, 0)
        invalid_handle = ctypes.c_void_p(-1).value
        if not snap or snap == invalid_handle:
            return set()
        try:
            entry = _ProcessEntry32W()
            entry.dwSize = ctypes.sizeof(_ProcessEntry32W)
            ok = bool(k32.Process32FirstW(snap, ctypes.byref(entry)))
            while ok:
                parent_to_children.setdefault(int(entry.th32ParentProcessID), []).append(
                    int(entry.th32ProcessID)
                )
                ok = bool(k32.Process32NextW(snap, ctypes.byref(entry)))
        finally:
            k32.CloseHandle(snap)
    else:
        proc = subprocess.run(
            ["ps", "-eo", "pid=,ppid="],
            capture_output=True,
            text=True,
            check=False,
        )
        for line in proc.stdout.splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                pid_i, ppid_i = int(parts[0]), int(parts[1])
                parent_to_children.setdefault(ppid_i, []).append(pid_i)

    descendants: set[int] = set()
    stack = list(parent_to_children.get(root_pid, []))
    while stack:
        cur = stack.pop()
        if cur != root_pid and cur not in descendants:
            descendants.add(cur)
            stack.extend(parent_to_children.get(cur, []))
    return descendants


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32":
        k32 = _win_kernel32()
        if k32 is None:
            return False
        # PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = k32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        try:
            code = wintypes.DWORD(0)
            if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return int(code.value) == 259  # STILL_ACTIVE
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _force_kill_pid(pid: int) -> None:
    if not _pid_is_alive(pid):
        return
    if sys.platform == "win32":
        k32 = _win_kernel32()
        if k32 is None:
            return
        handle = k32.OpenProcess(0x0001, False, pid)  # PROCESS_TERMINATE
        if handle:
            try:
                k32.TerminateProcess(handle, 1)
            finally:
                k32.CloseHandle(handle)
    else:
        with contextlib.suppress(OSError):
            os.kill(pid, signal.SIGKILL)


def test_execute_grid_terminates_workers_on_keyboard_interrupt(tmp_path: pathlib.Path) -> None:
    """Interrupting execute_grid unwinds immediately and terminates in-flight worker processes."""
    specs = [
        ScenarioSpec(
            id="fast_done",
            dataset="synthetic_easy",
            model_spec={"algorithm": "decision_tree", "params": {}},
            scenario_class="clean_control",
            seed=1,
        ),
        ScenarioSpec(
            id="slow_interrupted_a",
            dataset="synthetic_easy",
            model_spec={"algorithm": "decision_tree", "params": {}},
            scenario_class="single_failure",
            seed=2,
        ),
        ScenarioSpec(
            id="slow_interrupted_b",
            dataset="synthetic_easy",
            model_spec={"algorithm": "decision_tree", "params": {}},
            scenario_class="single_failure",
            seed=3,
        ),
    ]
    out_jsonl = tmp_path / "interrupt.jsonl"
    tracked_workers: set[int] = set()

    def _interrupt_after_first(_done: int, _total: int, rec: BenchmarkRecord) -> None:
        tracked_workers.update(_get_descendant_pids(os.getpid()))
        if rec.spec.id == "fast_done":
            raise KeyboardInterrupt("simulated ctrl-c")

    t0 = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        execute_grid(
            specs,
            out_path=out_jsonl,
            workers=2,
            timeout_s=120.0,
            progress_callback=_interrupt_after_first,
            worker_fn=_picklable_fast_or_slow_worker,
        )
    elapsed = time.monotonic() - t0
    assert elapsed < 30.0
    for pid in tracked_workers:
        assert not _pid_is_alive(pid), f"Worker PID {pid} survived KeyboardInterrupt cleanup."


@pytest.mark.parametrize("workers", [1, 2])
def test_timeout_scenario_recorded_as_error_without_crashing_run(
    tmp_path: pathlib.Path,
    workers: int,
) -> None:
    specs = [
        ScenarioSpec(
            id="fast_a",
            dataset="synthetic_easy",
            model_spec={"algorithm": "decision_tree", "params": {}},
            scenario_class="clean_control",
            seed=1,
        ),
        ScenarioSpec(
            id="slow_timeout_target",
            dataset="synthetic_easy",
            model_spec={"algorithm": "decision_tree", "params": {}},
            scenario_class="single_failure",
            seed=2,
        ),
        ScenarioSpec(
            id="fast_b",
            dataset="synthetic_easy",
            model_spec={"algorithm": "decision_tree", "params": {}},
            scenario_class="single_failure",
            seed=3,
        ),
    ]
    out_jsonl = tmp_path / f"timeout_w{workers}.jsonl"

    t0 = time.monotonic()
    records = execute_grid(
        specs,
        out_path=out_jsonl,
        workers=workers,
        timeout_s=1.5,
        worker_fn=_picklable_fast_or_slow_worker,
    )
    elapsed = time.monotonic() - t0

    # Hung worker (60.0s sleep) must be terminated rather than blocking shutdown
    assert elapsed < 35.0, f"Pool waited for hung worker instead of timing out ({elapsed:.2f}s)."
    assert [r.spec.id for r in records] == ["fast_a", "slow_timeout_target", "fast_b"]

    by_id = {r.spec.id: r for r in records}
    assert by_id["fast_a"].result is not None
    assert by_id["fast_a"].result.status == "completed"
    assert by_id["fast_b"].result is not None
    assert by_id["fast_b"].result.status == "completed"

    err_rec = by_id["slow_timeout_target"]
    assert err_rec.result is not None
    assert err_rec.result.status == "error"
    assert err_rec.result.error is not None
    assert "timed out" in err_rec.result.error.lower()

    persisted = read_benchmark_records(out_jsonl)
    assert len(persisted) == 3
    assert {r.spec.id: r.result.status for r in persisted if r.result} == {
        "fast_a": "completed",
        "slow_timeout_target": "error",
        "fast_b": "completed",
    }
    # Error record must not pollute Hypothesis targets in score()
    report = score(persisted, bootstrap=False)
    assert "error" not in report.lenient_metrics


def test_worker_exception_recorded_as_error_and_repeated_spec_ids_deduplicated(
    tmp_path: pathlib.Path,
) -> None:
    base_specs = _make_test_specs(2)
    crash_spec = ScenarioSpec(
        id="boom_crash_target",
        dataset="synthetic_easy",
        model_spec={"algorithm": "decision_tree", "params": {}},
        scenario_class="single_failure",
        seed=99,
    )
    specs_with_dup = [base_specs[0], crash_spec, base_specs[0], base_specs[1]]
    out_jsonl = tmp_path / "dup_and_crash.jsonl"

    records = execute_grid(
        specs_with_dup,
        out_path=out_jsonl,
        workers=2,
        timeout_s=10.0,
        worker_fn=_picklable_fast_or_slow_worker,
    )
    assert [r.spec.id for r in records] == ["scen_00", "boom_crash_target", "scen_01"]
    persisted = read_benchmark_records(out_jsonl)
    assert len(persisted) == 3
    by_id = {r.spec.id: r for r in persisted}
    assert set(by_id.keys()) == {"scen_00", "boom_crash_target", "scen_01"}
    boom_res = by_id["boom_crash_target"].result
    assert boom_res is not None
    assert boom_res.status == "error"
    assert boom_res.error is not None and "simulated worker crash" in boom_res.error


@pytest.mark.bench
def test_kill_and_resume_produces_identical_results(tmp_path: pathlib.Path) -> None:
    """Kill an in-flight parallel subprocess mid-run, then resume and verify exact parity."""
    out_jsonl = tmp_path / "kill_resume.jsonl"
    ref_jsonl = tmp_path / "uninterrupted.jsonl"

    # Reference uninterrupted run (4 scenarios from mini)
    ref_cmd = [
        sys.executable,
        "-m",
        "modelroot_bench",
        "run",
        "--grid",
        "mini",
        "--limit",
        "4",
        "--workers",
        "2",
        "--out",
        str(ref_jsonl),
    ]
    ref_proc = subprocess.run(ref_cmd, capture_output=True, text=True)
    assert ref_proc.returncode == 0, f"{ref_proc.stderr}\n{ref_proc.stdout}"
    ref_records = read_benchmark_records(ref_jsonl)
    assert len(ref_records) == 4

    # Launch run subprocess and kill once partial output (>= 1 completed line) is flushed
    kill_cmd = [
        sys.executable,
        "-m",
        "modelroot_bench",
        "run",
        "--grid",
        "mini",
        "--limit",
        "4",
        "--workers",
        "2",
        "--out",
        str(out_jsonl),
    ]
    kill_log = tmp_path / "kill_run.log"
    partial_observed = False
    observed_workers: set[int] = set()
    with kill_log.open("w", encoding="utf-8") as log_f:
        proc = subprocess.Popen(
            kill_cmd,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=(os.name != "nt"),
        )
        try:
            deadline = time.monotonic() + 120.0
            while time.monotonic() < deadline:
                observed_workers.update(_get_descendant_pids(proc.pid))
                if out_jsonl.exists():
                    lines = [
                        ln
                        for ln in out_jsonl.read_text(encoding="utf-8").splitlines()
                        if ln.strip()
                    ]
                    if 1 <= len(lines) < 4:
                        partial_observed = True
                        break
                    if len(lines) >= 4:
                        break
                if proc.poll() is not None:
                    break
                time.sleep(0.1)

            observed_workers.update(_get_descendant_pids(proc.pid))
            if proc.poll() is None:
                if os.name == "nt":
                    proc.kill()
                else:
                    os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=15.0)

            # Wait briefly for OS kernel cleanup of worker processes and verify zero orphans
            if partial_observed:
                assert observed_workers, "Expected active worker child PIDs during parallel run."
            kill_deadline = time.monotonic() + 5.0
            while time.monotonic() < kill_deadline:
                alive_workers = [pid for pid in observed_workers if _pid_is_alive(pid)]
                if not alive_workers and not _get_descendant_pids(proc.pid):
                    break
                time.sleep(0.1)
            remaining_workers = [pid for pid in observed_workers if _pid_is_alive(pid)]
            assert not remaining_workers, (
                "Worker PIDs survived parent kill and could interfere with resume: "
                f"{remaining_workers}"
            )
        finally:
            if proc.poll() is None:
                proc.kill()
            for pid in observed_workers:
                _force_kill_pid(pid)

    assert out_jsonl.exists(), "Subprocess did not flush partial JSONL output before termination."
    pre_resume_lines = [
        ln for ln in out_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()
    ]
    assert len(pre_resume_lines) >= 1
    if not partial_observed and len(pre_resume_lines) == 4:
        # Remove last line to guarantee resume executes remaining scenarios even on very fast CPUs
        out_jsonl.write_text("\n".join(pre_resume_lines[:2]) + "\n", encoding="utf-8")

    # Resume same command
    resumed_proc = subprocess.run(kill_cmd, capture_output=True, text=True)
    assert resumed_proc.returncode == 0, f"{resumed_proc.stderr}\n{resumed_proc.stdout}"
    assert "Resuming from existing JSONL:" in resumed_proc.stdout

    resumed_records = read_benchmark_records(out_jsonl)
    assert len(resumed_records) == 4

    ref_map = {r.spec.id: r for r in ref_records}
    res_map = {r.spec.id: r for r in resumed_records}
    assert set(res_map.keys()) == set(ref_map.keys())
    for sid in ref_map:
        assert res_map[sid].result is not None and ref_map[sid].result is not None
        assert res_map[sid].result.status == "completed"
        assert res_map[sid].result.statuses == ref_map[sid].result.statuses
        assert res_map[sid].result.control_statuses == ref_map[sid].result.control_statuses
        assert res_map[sid].result.analysis_hash == ref_map[sid].result.analysis_hash
        assert res_map[sid].ground_truth.impact == pytest.approx(ref_map[sid].ground_truth.impact)


def test_execute_grid_resume_from_partial_output_matches_uninterrupted(
    tmp_path: pathlib.Path,
) -> None:
    """Fast deterministic test for partial-output & interrupted-line resume equivalence."""
    specs = _make_test_specs(5)
    full_path = tmp_path / "full.jsonl"
    partial_path = tmp_path / "partial.jsonl"

    expected = execute_grid(
        specs,
        out_path=full_path,
        workers=1,
        worker_fn=_picklable_deterministic_worker,
    )

    # First run subset, simulate truncated trailing line, then resume full grid
    execute_grid(
        specs[:2],
        out_path=partial_path,
        workers=2,
        worker_fn=_picklable_deterministic_worker,
    )
    with partial_path.open("a", encoding="utf-8") as f:
        f.write('{"spec":{"id":"scen_02"')

    with pytest.warns(UserWarning, match="Discarding incomplete trailing line"):
        resumed = execute_grid(
            specs,
            out_path=partial_path,
            workers=2,
            resume=True,
            worker_fn=_picklable_deterministic_worker,
        )

    assert [r.spec.id for r in resumed] == [r.spec.id for r in expected]
    persisted = read_benchmark_records(partial_path)
    assert len(persisted) == 5
    for exp_r, res_r in zip(expected, resumed, strict=True):
        assert res_r.result is not None and exp_r.result is not None
        assert res_r.result.statuses == exp_r.result.statuses
        assert res_r.result.analysis_hash == exp_r.result.analysis_hash


@pytest.mark.bench
def test_mini_grid_parallel_and_serial_produce_identical_statuses(tmp_path: pathlib.Path) -> None:
    """Execute full 24-scenario mini grid serially vs workers=4 and assert identical statuses."""
    cfg = load_grid_config("mini")
    specs = build_grid(cfg)
    assert len(specs) == 24

    serial_recs = execute_grid(
        specs,
        out_path=tmp_path / "mini_serial.jsonl",
        workers=1,
        timeout_s=None,
    )
    parallel_recs = execute_grid(
        specs,
        out_path=tmp_path / "mini_parallel.jsonl",
        workers=4,
        timeout_s=300.0,
    )

    assert [r.spec.id for r in serial_recs] == [r.spec.id for r in parallel_recs]
    for s_rec, p_rec in zip(serial_recs, parallel_recs, strict=True):
        assert s_rec.result is not None and p_rec.result is not None
        assert s_rec.result.status == "completed"
        assert p_rec.result.status == "completed"
        assert p_rec.result.statuses == s_rec.result.statuses
        assert p_rec.result.control_statuses == s_rec.result.control_statuses
        assert p_rec.result.top1 == s_rec.result.top1
        assert p_rec.result.analysis_hash == s_rec.result.analysis_hash


@pytest.mark.integration
def test_cli_parallel_run_resume_and_manifest(tmp_path: pathlib.Path) -> None:
    """Verify CLI --workers 2, progress output, manifest writing, and resume skipping."""
    out_jsonl = tmp_path / "cli_parallel.jsonl"
    manifest_path = tmp_path / "cli_parallel.manifest.json"

    cmd_step1 = [
        sys.executable,
        "-m",
        "modelroot_bench",
        "run",
        "--grid",
        "mini",
        "--limit",
        "2",
        "--workers",
        "2",
        "--timeout",
        "120",
        "--out",
        str(out_jsonl),
    ]
    res1 = subprocess.run(cmd_step1, capture_output=True, text=True)
    assert res1.returncode == 0, f"{res1.stderr}\n{res1.stdout}"
    assert "workers=2" in res1.stdout
    assert "[2/2]" in res1.stdout
    assert manifest_path.is_file()
    m1 = read_manifest(manifest_path)
    assert m1.n_scenarios == 2
    assert m1.n_completed == 2
    assert m1.n_errors == 0
    assert m1.workers == 2
    assert len(read_benchmark_records(out_jsonl)) == 2

    # Resume with limit=4 -> should skip the 2 completed and execute 2 remaining
    cmd_step2 = [
        sys.executable,
        "-m",
        "modelroot_bench",
        "run",
        "--grid",
        "mini",
        "--limit",
        "4",
        "--workers",
        "2",
        "--timeout",
        "120",
        "--out",
        str(out_jsonl),
    ]
    res2 = subprocess.run(cmd_step2, capture_output=True, text=True)
    assert res2.returncode == 0, f"{res2.stderr}\n{res2.stdout}"
    assert "2 completed skipped, 2 remaining" in res2.stdout

    final_records = read_benchmark_records(out_jsonl)
    assert len(final_records) == 4
    assert len({r.spec.id for r in final_records}) == 4

    m2 = read_manifest(manifest_path)
    assert m2.n_scenarios == 4
    assert m2.n_completed == 4
    assert m2.manifest_hash != m1.manifest_hash


def _timed_spec(
    sid: str,
    sleep_s: float,
    *,
    scenario_class: str = "single_failure",
    seed: int = 1,
) -> ScenarioSpec:
    return ScenarioSpec(
        id=sid,
        dataset="synthetic_easy",
        model_spec={"algorithm": "decision_tree", "params": {"sleep_s": sleep_s}},
        scenario_class=scenario_class,  # type: ignore[arg-type]
        seed=seed,
    )


def test_multiple_simultaneous_timeouts_replacement_pool_and_worker_cleanup(
    tmp_path: pathlib.Path,
) -> None:
    """Simultaneous timeouts kill workers cleanly and resume queued specs in a replacement pool."""
    specs = [
        _timed_spec("cc_fast", 0.02, scenario_class="clean_control", seed=1),
        _timed_spec("slow_sim_1", 60.0, seed=2),
        _timed_spec("slow_sim_2", 60.0, seed=3),
        _timed_spec("queued_after_1", 0.02, seed=4),
        _timed_spec("queued_after_2", 0.02, seed=5),
    ]
    out_jsonl = tmp_path / "multi_timeout.jsonl"
    seen_pids: set[int] = set()

    def _track_pids(_done: int, _total: int, _rec: BenchmarkRecord) -> None:
        seen_pids.update(_get_descendant_pids(os.getpid()))

    t0 = time.monotonic()
    records = execute_grid(
        specs,
        out_path=out_jsonl,
        workers=2,
        timeout_s=0.45,
        progress_callback=_track_pids,
        worker_fn=_picklable_timed_worker,
    )
    elapsed = time.monotonic() - t0

    assert elapsed < 35.0
    assert [r.spec.id for r in records] == [s.id for s in specs]
    by_id = {r.spec.id: r for r in records}
    assert by_id["cc_fast"].result is not None and by_id["cc_fast"].result.status == "completed"
    assert (
        by_id["queued_after_1"].result is not None
        and by_id["queued_after_1"].result.status == "completed"
    )
    assert (
        by_id["queued_after_2"].result is not None
        and by_id["queued_after_2"].result.status == "completed"
    )

    for slow_id in ("slow_sim_1", "slow_sim_2"):
        res = by_id[slow_id].result
        assert res is not None and res.status == "error"
        assert res.error is not None and "timed out" in res.error.lower()

    persisted = read_benchmark_records(out_jsonl)
    assert {r.spec.id for r in persisted} == {s.id for s in specs}
    assert len(persisted) == len(specs)

    # Wait briefly for OS cleanup and assert zero surviving workers
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and (
        any(_pid_is_alive(p) for p in seen_pids) or _get_descendant_pids(os.getpid())
    ):
        time.sleep(0.05)
    assert not any(_pid_is_alive(p) for p in seen_pids)
    assert not _get_descendant_pids(os.getpid())


def test_tainted_pool_terminates_immediately_and_records_in_flight_errors(
    tmp_path: pathlib.Path,
) -> None:
    """Expiring one slot terminates the tainted pool without waiting for sibling timeout."""
    specs = [
        _timed_spec("cc_fast", 0.02, scenario_class="clean_control", seed=1),
        _timed_spec("slow_first", 60.0, seed=2),
        _timed_spec("medium_setup", 0.90, seed=3),
        _timed_spec("sibling_in_flight", 60.0, seed=4),
        _timed_spec("queued_after", 0.02, seed=5),
    ]
    out_jsonl = tmp_path / "taint_immediate.jsonl"
    seen_pids: set[int] = set()
    event_times: dict[str, tuple[str, float]] = {}
    t0 = time.monotonic()

    def _on_prog(_done: int, _total: int, rec: BenchmarkRecord) -> None:
        seen_pids.update(_get_descendant_pids(os.getpid()))
        assert rec.result is not None
        event_times[rec.spec.id] = (rec.result.status, time.monotonic() - t0)

    records = execute_grid(
        specs,
        out_path=out_jsonl,
        workers=2,
        timeout_s=1.50,
        progress_callback=_on_prog,
        worker_fn=_picklable_timed_worker,
    )

    assert [r.spec.id for r in records] == [s.id for s in specs]
    by_id = {r.spec.id: r for r in records}
    assert by_id["cc_fast"].result is not None and by_id["cc_fast"].result.status == "completed"
    assert (
        by_id["medium_setup"].result is not None
        and by_id["medium_setup"].result.status == "completed"
    )
    assert (
        by_id["queued_after"].result is not None
        and by_id["queued_after"].result.status == "completed"
    )

    slow_res = by_id["slow_first"].result
    assert slow_res is not None and slow_res.status == "error"
    assert slow_res.error is not None and "timed out" in slow_res.error.lower()

    sib_res = by_id["sibling_in_flight"].result
    assert sib_res is not None and sib_res.status == "error"
    assert sib_res.error is not None and "terminated" in sib_res.error.lower()

    # sibling_in_flight started around t_medium (~0.9s after Phase 2 began); it must be terminated
    # when slow_first expires (~1.5s), NOT after waiting another full 1.5s until t_medium + 1.5s.
    _, t_med = event_times["medium_setup"]
    _, t_slow = event_times["slow_first"]
    _, t_sib = event_times["sibling_in_flight"]
    assert abs(t_sib - t_slow) < 1.2
    assert t_sib < t_med + 1.15

    persisted = read_benchmark_records(out_jsonl)
    assert len(persisted) == len(specs)
    assert not any(_pid_is_alive(p) for p in seen_pids)
    assert not _get_descendant_pids(os.getpid())


def test_future_completing_after_deadline_not_accepted(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A future that finishes after its timeout deadline must be recorded as an error."""
    specs = [
        _timed_spec("cc_fast", 0.02, scenario_class="clean_control", seed=1),
        _timed_spec("late_completer", 0.35, seed=2),
    ]
    out_jsonl = tmp_path / "late_complete.jsonl"

    real_wait = concurrent.futures.wait

    def _wait_after_deadline(
        fs: Any,
        timeout: float | None = None,
        return_when: str = concurrent.futures.FIRST_COMPLETED,
    ) -> tuple[set[concurrent.futures.Future[Any]], set[concurrent.futures.Future[Any]]]:
        # Wait long enough for late_completer (0.35s) to complete past timeout_s (0.20s)
        # so it is already in ``done`` when wait() returns, testing post-deadline rejection.
        if timeout is not None and timeout < 0.20:
            time.sleep(0.45)
        return real_wait(fs, timeout=timeout, return_when=return_when)

    monkeypatch.setattr(concurrent.futures, "wait", _wait_after_deadline)

    records = execute_grid(
        specs,
        out_path=out_jsonl,
        workers=1,
        timeout_s=0.20,
        worker_fn=_picklable_timed_worker,
    )

    by_id = {r.spec.id: r for r in records}
    late_res = by_id["late_completer"].result
    assert late_res is not None
    assert late_res.status == "error"
    assert late_res.error is not None and "timed out" in late_res.error.lower()

    persisted = {r.spec.id: r for r in read_benchmark_records(out_jsonl)}
    assert persisted["late_completer"].result is not None
    assert persisted["late_completer"].result.status == "error"


def test_timeout_starts_at_worker_execution_not_submit(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dispatch delay after submit() must not burn timeout, while slow work fails."""
    from modelroot_bench import runner as runner_mod

    class _DelayedDispatchExecutor(ProcessPoolExecutor):
        """ProcessPoolExecutor delaying worker dispatch after submit() returns proxy Future."""

        def submit(self, fn: Any, /, *args: Any, **kwargs: Any) -> concurrent.futures.Future[Any]:
            if getattr(fn, "__name__", "") == "_worker_noop":
                return super().submit(fn, *args, **kwargs)
            proxy: concurrent.futures.Future[Any] = concurrent.futures.Future()

            def _delayed() -> None:
                time.sleep(0.50)
                if proxy.cancelled():
                    return
                try:
                    real_fut = super(_DelayedDispatchExecutor, self).submit(fn, *args, **kwargs)
                except Exception as exc:
                    proxy.set_exception(exc)
                    return

                def _forward(done_fut: concurrent.futures.Future[Any]) -> None:
                    if proxy.done():
                        return
                    if done_fut.cancelled():
                        proxy.cancel()
                        return
                    exc = done_fut.exception()
                    if exc is not None:
                        proxy.set_exception(exc)
                    else:
                        proxy.set_result(done_fut.result())

                real_fut.add_done_callback(_forward)

            threading.Thread(target=_delayed, daemon=True).start()
            return proxy

    monkeypatch.setattr(runner_mod, "ProcessPoolExecutor", _DelayedDispatchExecutor)

    # 1. Dispatch takes 0.50s (> timeout_s=0.35s), but worker execution takes 0.05s (< 0.35s)
    ok_specs = [
        _timed_spec("cc_fast", 0.02, scenario_class="clean_control", seed=1),
        _timed_spec("delayed_dispatch_fast", 0.05, seed=2),
    ]
    ok_records = execute_grid(
        ok_specs,
        out_path=tmp_path / "delayed_ok.jsonl",
        workers=1,
        timeout_s=0.35,
        worker_fn=_picklable_timed_worker,
    )
    ok_by_id = {r.spec.id: r for r in ok_records}
    assert (
        ok_by_id["delayed_dispatch_fast"].result is not None
        and ok_by_id["delayed_dispatch_fast"].result.status == "completed"
    )

    # 2. Worker execution itself takes 0.50s (>= timeout_s=0.35s) -> still times out reliably
    slow_specs = [
        _timed_spec("cc_fast_2", 0.02, scenario_class="clean_control", seed=3),
        _timed_spec("delayed_dispatch_slow", 0.50, seed=4),
    ]
    slow_records = execute_grid(
        slow_specs,
        out_path=tmp_path / "delayed_slow.jsonl",
        workers=1,
        timeout_s=0.35,
        worker_fn=_picklable_timed_worker,
    )
    slow_by_id = {r.spec.id: r for r in slow_records}
    slow_res = slow_by_id["delayed_dispatch_slow"].result
    assert slow_res is not None
    assert slow_res.status == "error"
    assert slow_res.error is not None and "timed out" in slow_res.error.lower()


def test_drain_start_queue_uses_worker_timestamp_and_validates_payloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_drain_start_queue stores worker-reported start timestamp and rejects malformed events."""
    from modelroot_bench import runner as runner_mod
    from modelroot_bench.runner import _drain_start_queue, _InFlightTask

    class _MemQueue:
        def __init__(self, items: list[Any]) -> None:
            self._items = list(items)

        def empty(self) -> bool:
            return not self._items

        def get(self) -> Any:
            return self._items.pop(0)

    spec1 = _timed_spec("t1", 0.02, seed=1)
    spec2 = _timed_spec("t2", 0.02, seed=2)
    task1 = _InFlightTask(task_id=1, spec=spec1, submitted_at=100.0)
    task2 = _InFlightTask(task_id=2, spec=spec2, submitted_at=100.0)
    task_by_id = {1: task1, 2: task2}

    # Malformed events must be ignored safely without corrupting state
    bad_queue = _MemQueue(
        [
            "not_a_tuple",
            ("start", 1),
            ("start", 1, 9999),  # missing worker timestamp
            ("start", True, 9999, 101.0),  # bool task_id
            ("start", 1, "bad_pid", 101.0),
            ("start", 1, 0, 101.0),
            ("start", 1, 4321, float("nan")),
            ("start", 1, 4321, -5.0),
            ("start", 1, 4321, True),
            ("finish", 1, float("inf")),
            ("finish", 1, -1.0),
            ("finish", 1, True),
            ("unknown", 1, 4321, 101.0),
        ]
    )
    _drain_start_queue(bad_queue, task_by_id)
    assert task1.started_at is None
    assert task1.worker_pid is None
    assert task1.exec_elapsed_s is None

    # Valid worker-reported timestamps must be stored verbatim (not parent receipt clock)
    monkeypatch.setattr(time, "monotonic", lambda: 9999.0)
    good_queue = _MemQueue(
        [
            ("start", 1, 4321, 105.25),
            ("start", 1, 4321, 109.99),  # duplicate start preserves first start timestamp
            ("finish", 1, 0.375),
            ("start", 2, 4322, 106.5),
        ]
    )
    _drain_start_queue(good_queue, task_by_id)
    assert task1.started_at == pytest.approx(105.25)
    assert task1.worker_pid == 4321
    assert task1.exec_elapsed_s == pytest.approx(0.375)
    assert task2.started_at == pytest.approx(106.5)
    assert task2.worker_pid == 4322

    # End-to-end check with real ProcessPoolExecutor: parent stalls 0.25s before draining
    # start_queue; stored started_at must still match the earlier worker start time, not receipt_t.
    monkeypatch.undo()
    captured: dict[str, Any] = {}
    real_drain = runner_mod._drain_start_queue

    def _delayed_drain(q: Any, tmap: dict[int, _InFlightTask]) -> None:
        if 2 in tmap and "started_at" not in captured:
            time.sleep(0.25)
            receipt_t = time.monotonic()
            real_drain(q, tmap)
            task_ref = tmap.get(2)
            if task_ref is not None and task_ref.started_at is not None:
                captured["started_at"] = task_ref.started_at
                captured["receipt_t"] = receipt_t
                captured["worker_pid"] = task_ref.worker_pid
        else:
            real_drain(q, tmap)

    monkeypatch.setattr(runner_mod, "_drain_start_queue", _delayed_drain)
    recs = execute_grid(
        [
            _timed_spec("cc_fast", 0.02, scenario_class="clean_control", seed=10),
            _timed_spec("worker_ts_check", 0.02, seed=11),
        ],
        workers=1,
        timeout_s=5.0,
        worker_fn=_picklable_timed_worker,
    )
    assert [r.result.status for r in recs if r.result] == ["completed", "completed"]
    assert captured["worker_pid"] is not None and captured["worker_pid"] > 0
    assert captured["started_at"] <= captured["receipt_t"] - 0.15
