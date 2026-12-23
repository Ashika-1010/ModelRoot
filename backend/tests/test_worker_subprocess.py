"""Subprocess worker execution, timeout, memory limit, and hook-gate tests (M27)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import AnalysisRow
from app.services.job_service import JobService
from app.services.result_mapper import ResultMapper
from app.services.storage import StorageService
from app.worker import Worker
from modelroot.engine import run_job
from modelroot.schemas.config import AnalysisConfig

BACKEND_ROOT = Path(__file__).resolve().parent.parent


def _is_pid_alive(pid: int) -> bool:
    """Cross-platform check whether *pid* still exists."""
    if pid <= 0:
        return False
    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.windll.kernel32
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            exit_code = ctypes.c_ulong()
            if kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                STILL_ACTIVE = 259
                return exit_code.value == STILL_ACTIVE
            return False
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def test_worker_e2e_enqueue_execute_and_persist(
    session_factory: sessionmaker[Session],
    storage_service: StorageService,
    sample_config: AnalysisConfig,
    job_service: JobService,
    result_mapper: ResultMapper,
) -> None:
    with session_factory() as session:
        job = job_service.enqueue(session, sample_config)
        job_id = job.id

    worker = Worker(session_factory, storage_service, job_timeout_s=120.0)
    processed = worker.run_until_empty()
    assert processed == [job_id]

    with session_factory() as session:
        row = session.get(AnalysisRow, job_id)
        assert row is not None
        assert row.status == "completed", (
            f"Expected completed, got {row.status}: {row.error_code} {row.error_message}"
        )
        assert row.progress == 1.0
        assert row.worker_pid is not None
        assert row.finished_at is not None

        loaded = result_mapper.load_result(session, job_id)
        assert loaded.reproducibility_hash == row.reproducibility_hash
        assert loaded.config.model_spec.algorithm == sample_config.model_spec.algorithm

    # Scratch workspace cleaned up after execution.
    assert not (storage_service.jobs_dir / job_id).exists()


def test_worker_records_structured_error_for_missing_dataset(
    session_factory: sessionmaker[Session],
    storage_service: StorageService,
    sample_config: AnalysisConfig,
    job_service: JobService,
    tmp_path: Path,
) -> None:
    missing_cfg = sample_config.model_copy(update={"data_path": tmp_path / "does_not_exist.csv"})
    with session_factory() as session:
        job = job_service.enqueue(session, missing_cfg)
        job_id = job.id

    worker = Worker(session_factory, storage_service, job_timeout_s=120.0)
    worker.run_until_empty()

    with session_factory() as session:
        row = session.get(AnalysisRow, job_id)
        assert row is not None
        assert row.status == "failed"
        assert row.error_code is not None and row.error_code != ""
        assert row.error_message is not None and row.error_message != ""
        assert row.finished_at is not None


@pytest.mark.security
def test_test_hook_rejected_unless_env_enabled(
    session_factory: sessionmaker[Session],
    storage_service: StorageService,
    sample_config: AnalysisConfig,
    job_service: JobService,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MODELROOT_ALLOW_TEST_HOOKS", raising=False)

    cfg_path = tmp_path / "cfg.json"
    out_path = tmp_path / "out.json"
    err_path = tmp_path / "err.json"
    cfg_path.write_text(sample_config.model_dump_json(), encoding="utf-8")

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "modelroot.engine.run_job",
            "--config",
            str(cfg_path),
            "--out",
            str(out_path),
            "--error-out",
            str(err_path),
            "--test-hook",
            "tests._test_hooks:noop_ok",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2
    assert not out_path.exists()
    err_payload = json.loads(err_path.read_text(encoding="utf-8"))
    assert err_payload["error_code"] == "TEST_HOOK_DENIED"

    with session_factory() as session:
        job = job_service.enqueue(session, sample_config)
        job_id = job.id

    worker = Worker(
        session_factory,
        storage_service,
        job_timeout_s=30.0,
        test_hook="tests._test_hooks:noop_ok",
    )
    worker.run_until_empty()

    with session_factory() as session:
        row = session.get(AnalysisRow, job_id)
        assert row is not None
        assert row.status == "failed"
        assert row.error_code == "TEST_HOOK_DENIED"


def test_worker_hard_timeout_kills_sleeping_subprocess(
    session_factory: sessionmaker[Session],
    storage_service: StorageService,
    sample_config: AnalysisConfig,
    job_service: JobService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MODELROOT_ALLOW_TEST_HOOKS", "1")
    monkeypatch.setenv("PYTHONPATH", str(BACKEND_ROOT))

    with session_factory() as session:
        job = job_service.enqueue(session, sample_config)
        job_id = job.id

    worker = Worker(
        session_factory,
        storage_service,
        job_timeout_s=0.6,
        poll_interval_s=0.05,
        test_hook="tests._test_hooks:SleepingHypothesis",
    )
    t0 = time.monotonic()
    worker.run_until_empty()
    elapsed = time.monotonic() - t0

    assert elapsed < 10.0

    with session_factory() as session:
        row = session.get(AnalysisRow, job_id)
        assert row is not None
        assert row.status == "failed"
        assert row.error_code == "TIMEOUT"
        assert row.worker_pid is not None
        assert not _is_pid_alive(row.worker_pid)


def test_memory_limit_behavior_and_windows_platform_note(
    session_factory: sessionmaker[Session],
    storage_service: StorageService,
    sample_config: AnalysisConfig,
    job_service: JobService,
    result_mapper: ResultMapper,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MODELROOT_ALLOW_TEST_HOOKS", "1")
    monkeypatch.setenv("PYTHONPATH", str(BACKEND_ROOT))

    # 1. Hook raising MemoryError records MEMORY_LIMIT on all platforms.
    with session_factory() as session:
        oom_job = job_service.enqueue(session, sample_config)
        oom_id = oom_job.id

    oom_worker = Worker(
        session_factory,
        storage_service,
        job_timeout_s=30.0,
        mem_limit_mb=512,
        test_hook="tests._test_hooks:raise_memory_error",
    )
    oom_worker.run_until_empty()

    with session_factory() as session:
        oom_row = session.get(AnalysisRow, oom_id)
        assert oom_row is not None
        assert oom_row.status == "failed"
        assert oom_row.error_code == "MEMORY_LIMIT"
        if sys.platform == "win32":
            assert oom_row.mem_limit_note == run_job.MEMORY_LIMIT_NOT_ENFORCED_NOTE

    # 2. Successful run on Windows records explicit platform note without failing.
    if sys.platform == "win32":
        with session_factory() as session:
            ok_job = job_service.enqueue(session, sample_config)
            ok_id = ok_job.id
        win_worker = Worker(session_factory, storage_service, job_timeout_s=120.0, mem_limit_mb=512)
        win_worker.run_until_empty()
        with session_factory() as session:
            ok_row = session.get(AnalysisRow, ok_id)
            assert ok_row is not None
            assert ok_row.status == "completed", (
                f"Expected completed, got {ok_row.status}: "
                f"{ok_row.error_code} {ok_row.error_message}"
            )
            assert ok_row.mem_limit_note == run_job.MEMORY_LIMIT_NOT_ENFORCED_NOTE
            loaded = result_mapper.load_result(session, ok_id)
            assert run_job.MEMORY_LIMIT_NOT_ENFORCED_NOTE in loaded.warnings

    # 3. Verify POSIX rlimit invocation contract independently of host OS.
    calls: list[tuple[int, tuple[int, int]]] = []
    fake_resource = SimpleNamespace(
        RLIMIT_AS=9,
        RLIMIT_CPU=0,
        RLIM_INFINITY=-1,
        getrlimit=lambda _res: (-1, -1),
        setrlimit=lambda res, limits: calls.append((res, limits)),
    )
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setitem(sys.modules, "resource", fake_resource)
    note = run_job._apply_resource_limits(256, 30)
    assert note is None
    assert (9, (256 * 1024 * 1024, 256 * 1024 * 1024)) in calls
    assert (0, (30, 30)) in calls


def test_worker_startup_recovers_stale_running_job_and_drains_queue(
    session_factory: sessionmaker[Session],
    storage_service: StorageService,
    sample_config: AnalysisConfig,
    job_service: JobService,
) -> None:
    with session_factory() as session:
        stale_job = job_service.enqueue(session, sample_config)
        fresh_job = job_service.enqueue(session, sample_config)
        stale_id = stale_job.id
        fresh_id = fresh_job.id

    with session_factory() as session:
        claimed = job_service.claim_next(session, worker_pid=999999)
        assert claimed is not None and claimed.id == stale_id

    worker = Worker(session_factory, storage_service, job_timeout_s=120.0)
    processed = worker.run_until_empty(recover_stale=True)
    assert processed == [fresh_id]

    with session_factory() as session:
        stale_row = session.get(AnalysisRow, stale_id)
        fresh_row = session.get(AnalysisRow, fresh_id)
        assert stale_row is not None
        assert stale_row.status == "failed"
        assert stale_row.error_message == "worker restarted"
        assert fresh_row is not None
        assert fresh_row.status == "completed", (
            f"Expected completed, got {fresh_row.status}: "
            f"{fresh_row.error_code} {fresh_row.error_message}"
        )


def test_atomic_write_text_retries_transient_permission_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dest = tmp_path / "progress.json"
    real_replace = os.replace
    attempts = 0

    def _flaky_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        nonlocal attempts
        attempts += 1
        if attempts <= 2:
            raise PermissionError(13, "Simulated Windows sharing violation")
        real_replace(src, dst)

    monkeypatch.setattr(run_job.os, "replace", _flaky_replace)
    run_job._atomic_write_text('{"stage": "ok"}', dest)
    assert attempts == 3
    assert json.loads(dest.read_text(encoding="utf-8")) == {"stage": "ok"}


def test_worker_aborts_cleanly_when_claim_is_recovered_mid_flight(
    session_factory: sessionmaker[Session],
    storage_service: StorageService,
    sample_config: AnalysisConfig,
    job_service: JobService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MODELROOT_ALLOW_TEST_HOOKS", "1")
    monkeypatch.setenv("PYTHONPATH", str(BACKEND_ROOT))

    with session_factory() as session:
        job = job_service.enqueue(session, sample_config)
        job_id = job.id

    with session_factory() as session:
        claimed = job_service.claim_next(session, worker_pid=5555)
        assert claimed is not None
        old_gen = claimed.claim_generation
        config_json = claimed.config_json

    # Simulate another process running stale recovery shortly after job starts.
    recover_done = False

    orig_update = job_service.update_progress

    def _recover_on_first_progress(
        session: Session,
        analysis_id: str,
        *,
        stage: str,
        progress: float,
        worker_pid: int | None = None,
        claim_generation: int | None = None,
    ) -> bool:
        nonlocal recover_done
        if not recover_done:
            recover_done = True
            with session_factory() as other_sess:
                job_service.recover_stale_jobs(other_sess, reason="recovered externally")
        return orig_update(
            session,
            analysis_id,
            stage=stage,
            progress=progress,
            worker_pid=worker_pid,
            claim_generation=claim_generation,
        )

    monkeypatch.setattr(job_service, "update_progress", _recover_on_first_progress)

    worker = Worker(
        session_factory,
        storage_service,
        job_service=job_service,
        job_timeout_s=10.0,
        poll_interval_s=0.05,
        test_hook="tests._test_hooks:SleepingHypothesis",
    )
    worker._execute_claimed_job(job_id, config_json, claim_generation=old_gen)

    with session_factory() as session:
        row = session.get(AnalysisRow, job_id)
        assert row is not None
        assert row.status == "failed"
        assert row.error_code == "WORKER_RESTARTED"
        assert row.error_message == "recovered externally"
        assert row.claim_generation == old_gen + 1
        assert row.result_json is None
