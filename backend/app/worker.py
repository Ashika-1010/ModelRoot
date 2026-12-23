"""Subprocess worker executing queued analyses with hard timeouts and limits (M27)."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from app.db.session import create_sqlite_engine, make_session_factory, run_migrations
from app.services.job_service import JobService
from app.services.result_mapper import StaleClaimError
from app.services.storage import StorageService
from modelroot.engine.run_job import MEMORY_LIMIT_NOT_ENFORCED_NOTE
from modelroot.schemas.result import AnalysisResult


def _read_json_if_valid(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _terminate_process_tree(proc: subprocess.Popen[bytes]) -> None:
    """Forcefully terminate a spawned job subprocess and any child processes."""
    if proc.poll() is not None:
        return

    if sys.platform == "win32":
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        with contextlib.suppress(Exception):
            subprocess.run(
                ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                capture_output=True,
                timeout=10,
                check=False,
                creationflags=creationflags,
            )
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=5)
        return

    # POSIX: terminate entire session/process group first.
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except OSError:
        with contextlib.suppress(OSError):
            proc.kill()
    with contextlib.suppress(subprocess.TimeoutExpired):
        proc.wait(timeout=5)


class Worker:
    """Polls SQLite for queued analyses and executes each in an isolated subprocess."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        storage: StorageService,
        *,
        job_service: JobService | None = None,
        job_timeout_s: float | None = None,
        mem_limit_mb: int | None = None,
        cpu_limit_s: int | None = None,
        poll_interval_s: float = 0.2,
        python_executable: str | None = None,
        test_hook: str | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.storage = storage
        self.job_service = job_service or JobService()

        if job_timeout_s is not None:
            self.job_timeout_s = float(job_timeout_s)
        else:
            self.job_timeout_s = float(os.environ.get("MODELROOT_JOB_TIMEOUT_S", "1200"))

        if mem_limit_mb is not None:
            self.mem_limit_mb: int | None = int(mem_limit_mb)
        else:
            raw_mem = os.environ.get("MODELROOT_MEM_LIMIT_MB")
            self.mem_limit_mb = int(raw_mem) if raw_mem and raw_mem.strip() else None

        self.cpu_limit_s = cpu_limit_s
        self.poll_interval_s = max(0.02, float(poll_interval_s))
        self.python_executable = python_executable or sys.executable
        self.test_hook = test_hook

    def run_startup_recovery(self) -> list[str]:
        """Fail any jobs left in ``running`` state from a previous worker crash."""
        with self.session_factory() as session:
            return self.job_service.recover_stale_jobs(session, reason="worker restarted")

    def run_once(self) -> str | None:
        """Claim and execute at most one queued job. Return ``analysis_id`` or ``None``."""
        with self.session_factory() as session:
            claimed = self.job_service.claim_next(session)
            if claimed is None:
                return None
            analysis_id = claimed.id
            config_json = claimed.config_json
            claim_generation = claimed.claim_generation

        self._execute_claimed_job(analysis_id, config_json, claim_generation=claim_generation)
        return analysis_id

    def run_until_empty(
        self,
        *,
        recover_stale: bool = True,
        max_jobs: int | None = None,
    ) -> list[str]:
        """Drain queued jobs until none remain (or *max_jobs* have executed)."""
        if recover_stale:
            self.run_startup_recovery()
        processed: list[str] = []
        while max_jobs is None or len(processed) < max_jobs:
            job_id = self.run_once()
            if job_id is None:
                break
            processed.append(job_id)
        return processed

    def run_forever(
        self,
        *,
        recover_stale: bool = True,
        idle_sleep_s: float = 0.5,
        stop_event: Any | None = None,
    ) -> None:
        """Continuously claim and execute jobs until *stop_event* is set."""
        if recover_stale:
            self.run_startup_recovery()
        while stop_event is None or not stop_event.is_set():
            job_id = self.run_once()
            if job_id is None:
                time.sleep(idle_sleep_s)

    def _effective_mem_limit_note(
        self,
        *,
        progress_data: dict[str, Any] | None = None,
        error_data: dict[str, Any] | None = None,
        result: AnalysisResult | None = None,
    ) -> str | None:
        note = str(MEMORY_LIMIT_NOT_ENFORCED_NOTE)
        for payload in (error_data, progress_data):
            if payload and isinstance(payload.get("mem_limit_note"), str):
                return str(payload["mem_limit_note"])
        if result is not None and note in result.warnings:
            return note
        if sys.platform == "win32" and self.mem_limit_mb is not None and self.mem_limit_mb > 0:
            return note
        return None

    def _execute_claimed_job(
        self,
        analysis_id: str,
        config_json: str,
        *,
        claim_generation: int | None = None,
    ) -> None:
        if self.test_hook is not None and os.environ.get("MODELROOT_ALLOW_TEST_HOOKS") != "1":
            with self.session_factory() as session, contextlib.suppress(StaleClaimError):
                self.job_service.mark_failed(
                    session,
                    analysis_id,
                    error_code="TEST_HOOK_DENIED",
                    error_message=(
                        "--test-hook is disabled unless MODELROOT_ALLOW_TEST_HOOKS=1 is set."
                    ),
                    mem_limit_note=self._effective_mem_limit_note(),
                    claim_generation=claim_generation,
                )
            return

        workdir = self.storage.create_job_workdir(analysis_id)
        config_path = workdir / "config.json"
        result_path = workdir / "result.json"
        progress_path = workdir / "progress.json"
        error_path = workdir / "error.json"
        stdout_path = workdir / "stdout.log"
        stderr_path = workdir / "stderr.log"

        config_path.write_text(config_json, encoding="utf-8")

        cmd = [
            self.python_executable,
            "-m",
            "modelroot.engine.run_job",
            "--config",
            str(config_path),
            "--out",
            str(result_path),
            "--progress",
            str(progress_path),
            "--error-out",
            str(error_path),
        ]
        if self.mem_limit_mb is not None and self.mem_limit_mb > 0:
            cmd.extend(["--mem-limit-mb", str(self.mem_limit_mb)])
        if self.cpu_limit_s is not None and self.cpu_limit_s > 0:
            cmd.extend(["--cpu-limit-s", str(self.cpu_limit_s)])
        if self.test_hook is not None:
            cmd.extend(["--test-hook", self.test_hook])

        child_env = os.environ.copy()
        child_env.setdefault("OMP_NUM_THREADS", "1")
        child_env.setdefault("OPENBLAS_NUM_THREADS", "1")
        child_env.setdefault("MKL_NUM_THREADS", "1")
        child_env.setdefault("NUMEXPR_NUM_THREADS", "1")

        popen_kwargs: dict[str, Any] = {
            "cwd": str(workdir),
            "env": child_env,
        }
        if sys.platform == "win32":
            popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        else:
            popen_kwargs["start_new_session"] = True

        last_progress_signature: tuple[str, float] | None = None
        proc: subprocess.Popen[bytes] | None = None
        timed_out = False
        claim_lost = False

        try:
            with (
                stdout_path.open("wb") as out_log,
                stderr_path.open("wb") as err_log,
            ):
                proc = subprocess.Popen(
                    cmd,
                    stdout=out_log,
                    stderr=err_log,
                    **popen_kwargs,
                )
                with self.session_factory() as session:
                    if not self.job_service.update_progress(
                        session,
                        analysis_id,
                        stage="starting",
                        progress=0.0,
                        worker_pid=proc.pid,
                        claim_generation=claim_generation,
                    ):
                        claim_lost = True
                        _terminate_process_tree(proc)

                deadline = time.monotonic() + self.job_timeout_s
                while not claim_lost and proc.poll() is None:
                    prog_data = _read_json_if_valid(progress_path)
                    if prog_data is not None:
                        stage = str(prog_data.get("stage", "running"))
                        frac = float(prog_data.get("progress", 0.0))
                        sig = (stage, frac)
                        if sig != last_progress_signature:
                            with self.session_factory() as session:
                                if not self.job_service.update_progress(
                                    session,
                                    analysis_id,
                                    stage=stage,
                                    progress=frac,
                                    worker_pid=proc.pid,
                                    claim_generation=claim_generation,
                                ):
                                    claim_lost = True
                                    _terminate_process_tree(proc)
                                    break
                            last_progress_signature = sig

                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        timed_out = True
                        _terminate_process_tree(proc)
                        break
                    time.sleep(min(self.poll_interval_s, remaining))

            if claim_lost:
                return

            worker_pid = proc.pid if proc is not None else None
            prog_data = _read_json_if_valid(progress_path)
            err_data = _read_json_if_valid(error_path)

            if timed_out:
                with self.session_factory() as session, contextlib.suppress(StaleClaimError):
                    self.job_service.mark_failed(
                        session,
                        analysis_id,
                        error_code="TIMEOUT",
                        error_message=(
                            f"Analysis subprocess exceeded timeout of {self.job_timeout_s:.2f}s"
                        ),
                        mem_limit_note=self._effective_mem_limit_note(progress_data=prog_data),
                        worker_pid=worker_pid,
                        claim_generation=claim_generation,
                    )
                return

            returncode = proc.returncode if proc is not None else 1
            if returncode == 0 and result_path.is_file():
                try:
                    result = AnalysisResult.model_validate_json(
                        result_path.read_text(encoding="utf-8")
                    )
                except Exception as exc:
                    with self.session_factory() as session, contextlib.suppress(StaleClaimError):
                        self.job_service.mark_failed(
                            session,
                            analysis_id,
                            error_code="INVALID_RESULT",
                            error_message=f"Failed to parse runner output: {exc}",
                            mem_limit_note=self._effective_mem_limit_note(progress_data=prog_data),
                            worker_pid=worker_pid,
                            claim_generation=claim_generation,
                        )
                    return

                mem_note = self._effective_mem_limit_note(
                    progress_data=prog_data,
                    result=result,
                )
                with self.session_factory() as session, contextlib.suppress(StaleClaimError):
                    self.job_service.complete_from_result(
                        session,
                        analysis_id,
                        result,
                        mem_limit_note=mem_note,
                        worker_pid=worker_pid,
                        claim_generation=claim_generation,
                    )
                return

            stderr_tail = ""
            if stderr_path.is_file():
                try:
                    stderr_tail = stderr_path.read_text(encoding="utf-8", errors="replace").strip()
                except OSError:
                    stderr_tail = ""

            if err_data is not None:
                error_code = str(err_data.get("error_code") or "SUBPROCESS_FAILED")
                error_message = str(err_data.get("error_message") or stderr_tail or "Job failed")
            else:
                if "MemoryError" in stderr_tail or (
                    self.mem_limit_mb is not None and returncode in {-9, 137}
                ):
                    error_code = "MEMORY_LIMIT"
                else:
                    error_code = "WORKER_CRASHED" if returncode < 0 else "SUBPROCESS_FAILED"
                error_message = f"Subprocess exited with code {returncode}" + (
                    f": {stderr_tail[-1000:]}" if stderr_tail else ""
                )

            with self.session_factory() as session, contextlib.suppress(StaleClaimError):
                self.job_service.mark_failed(
                    session,
                    analysis_id,
                    error_code=error_code,
                    error_message=error_message,
                    mem_limit_note=self._effective_mem_limit_note(
                        progress_data=prog_data,
                        error_data=err_data,
                    ),
                    worker_pid=worker_pid,
                    claim_generation=claim_generation,
                )
        finally:
            self.storage.cleanup_job_workdir(analysis_id)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="app.worker",
        description="Run the ModelRoot SQLite background worker.",
    )
    parser.add_argument("--db", required=True, help="SQLite database file path or URL.")
    parser.add_argument("--storage", required=True, help="Root directory for dataset/job storage.")
    parser.add_argument(
        "--once",
        action="store_true",
        help="Drain currently queued jobs and exit.",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=None,
        help="Per-job hard wall-clock timeout in seconds.",
    )
    parser.add_argument(
        "--mem-limit-mb",
        type=int,
        default=None,
        help="Per-job memory limit in MB (POSIX RLIMIT_AS; noted on Windows).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for starting the standalone M27 worker process."""
    args = _build_parser().parse_args(argv)
    db_arg = args.db
    db_url = db_arg if "://" in db_arg else f"sqlite:///{Path(db_arg).resolve().as_posix()}"
    run_migrations(db_url)
    engine = create_sqlite_engine(db_url)
    try:
        storage = StorageService(args.storage)
        worker = Worker(
            make_session_factory(engine),
            storage,
            job_timeout_s=args.timeout_s,
            mem_limit_mb=args.mem_limit_mb,
        )
        if args.once:
            worker.run_until_empty()
        else:
            worker.run_forever()
    finally:
        engine.dispose()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
