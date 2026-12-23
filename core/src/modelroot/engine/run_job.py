"""Subprocess job runner entry point for ModelRoot backend worker (M27).

Usage::

    python -m modelroot.engine.run_job --config c.json --out r.json

Exit codes:
    0   -- completed successfully (``--out`` contains serialized ``AnalysisResult``)
    1   -- internal/unexpected failure (or memory limit exceeded)
    2   -- invalid CLI input, disallowed test hook, or ``ContractViolation`` / ``InvalidModelSpec``
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import inspect
import json
import os
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from modelroot.config.thresholds import Thresholds
from modelroot.data.errors import ContractViolation
from modelroot.engine.pipeline import diagnose
from modelroot.hypotheses.base import Hypothesis
from modelroot.models.registry import InvalidModelSpec
from modelroot.schemas.config import AnalysisConfig
from modelroot.schemas.result import AnalysisResult

MEMORY_LIMIT_NOT_ENFORCED_NOTE = "memory_limit_not_enforced_on_this_platform"


def _atomic_write_text(text: str, dest: Path, *, max_replace_attempts: int = 8) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=dest.parent,
            prefix=f".{dest.name}.tmp.",
            suffix=".json",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(max_replace_attempts):
            try:
                os.replace(tmp_path, dest)
                break
            except PermissionError:
                if attempt + 1 >= max_replace_attempts:
                    raise
                # Windows raises WinError 5/32 if the parent worker concurrently reads progress.
                time.sleep(0.005 * (attempt + 1))
    finally:
        if tmp_path is not None and tmp_path.exists():
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)


def _apply_resource_limits(
    mem_limit_mb: int | None,
    cpu_limit_s: int | None,
) -> str | None:
    """Apply POSIX memory/CPU rlimits when available; return platform note otherwise."""
    if sys.platform == "win32":
        if mem_limit_mb is not None and mem_limit_mb > 0:
            return MEMORY_LIMIT_NOT_ENFORCED_NOTE
        return None

    import resource

    if mem_limit_mb is not None and mem_limit_mb > 0:
        limit_bytes = int(mem_limit_mb) * 1024 * 1024
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        if hard != resource.RLIM_INFINITY:
            limit_bytes = min(limit_bytes, hard)
        target_hard = hard if hard != resource.RLIM_INFINITY else limit_bytes
        if soft == resource.RLIM_INFINITY or soft > limit_bytes:
            resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, min(limit_bytes, target_hard)))

    if cpu_limit_s is not None and cpu_limit_s > 0:
        soft_c, hard_c = resource.getrlimit(resource.RLIMIT_CPU)
        target_c = int(cpu_limit_s)
        if hard_c != resource.RLIM_INFINITY:
            target_c = min(target_c, hard_c)
        target_hard_c = hard_c if hard_c != resource.RLIM_INFINITY else target_c
        if soft_c == resource.RLIM_INFINITY or soft_c > target_c:
            resource.setrlimit(resource.RLIMIT_CPU, (target_c, min(target_c, target_hard_c)))

    return None


def _load_test_hook(spec: str) -> Any:
    """Resolve ``MODULE:FUNC`` test hook only when ``MODELROOT_ALLOW_TEST_HOOKS=1``."""
    if os.environ.get("MODELROOT_ALLOW_TEST_HOOKS") != "1":
        raise PermissionError("--test-hook is disabled unless MODELROOT_ALLOW_TEST_HOOKS=1 is set.")
    if ":" not in spec:
        raise ValueError(f"Invalid --test-hook format {spec!r}; expected MODULE:FUNC.")
    mod_name, attr_name = spec.split(":", 1)
    if not mod_name or not attr_name:
        raise ValueError(f"Invalid --test-hook format {spec!r}; expected MODULE:FUNC.")
    module = importlib.import_module(mod_name)
    return getattr(module, attr_name)


def _write_error_sidecar(
    error_path: Path | None,
    *,
    code: str,
    message: str,
    mem_limit_note: str | None = None,
) -> None:
    if error_path is None:
        return
    payload = {
        "error_code": code,
        "error_message": message,
        "mem_limit_note": mem_limit_note,
    }
    _atomic_write_text(json.dumps(payload, indent=2) + "\n", error_path)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="modelroot.engine.run_job",
        description="Execute one ModelRoot analysis job in an isolated process.",
    )
    parser.add_argument("--config", required=True, help="Path to AnalysisConfig JSON file.")
    parser.add_argument("--out", required=True, help="Destination path for AnalysisResult JSON.")
    parser.add_argument(
        "--progress",
        default=None,
        help="Optional JSON path for atomic stage/progress updates.",
    )
    parser.add_argument(
        "--error-out",
        default=None,
        help="Optional JSON path for structured error reporting on failure.",
    )
    parser.add_argument(
        "--mem-limit-mb",
        type=int,
        default=None,
        help="Memory limit in MB (defaults to MODELROOT_MEM_LIMIT_MB env if set).",
    )
    parser.add_argument(
        "--cpu-limit-s",
        type=int,
        default=None,
        help="Optional POSIX RLIMIT_CPU seconds.",
    )
    parser.add_argument(
        "--test-hook",
        default=None,
        help="Optional MODULE:FUNC test hook (requires MODELROOT_ALLOW_TEST_HOOKS=1).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one serialized ``AnalysisConfig`` job to ``--out``."""
    args = _build_parser().parse_args(argv)
    config_path = Path(args.config)
    out_path = Path(args.out)
    progress_path = Path(args.progress) if args.progress else None
    error_path = Path(args.error_out) if args.error_out else None

    raw_mem = args.mem_limit_mb
    if raw_mem is None:
        env_mem = os.environ.get("MODELROOT_MEM_LIMIT_MB")
        if env_mem is not None and env_mem.strip():
            try:
                raw_mem = int(env_mem)
            except ValueError:
                _write_error_sidecar(
                    error_path,
                    code="INVALID_CONFIG",
                    message=f"Invalid MODELROOT_MEM_LIMIT_MB: {env_mem!r}",
                )
                print(f"Error: invalid MODELROOT_MEM_LIMIT_MB: {env_mem!r}", file=sys.stderr)
                return 2

    mem_note: str | None = None
    try:
        mem_note = _apply_resource_limits(raw_mem, args.cpu_limit_s)
    except Exception as exc:
        _write_error_sidecar(
            error_path,
            code="RLIMIT_ERROR",
            message=f"Failed to configure resource limits: {exc}",
        )
        print(f"Error configuring resource limits: {exc}", file=sys.stderr)
        return 1

    if not config_path.is_file():
        msg = f"AnalysisConfig file not found: {config_path}"
        _write_error_sidecar(
            error_path,
            code="CONFIG_MISSING",
            message=msg,
            mem_limit_note=mem_note,
        )
        print(f"Error: {msg}", file=sys.stderr)
        return 2

    try:
        config = AnalysisConfig.model_validate_json(config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        msg = f"Invalid AnalysisConfig JSON: {exc}"
        _write_error_sidecar(
            error_path,
            code="INVALID_CONFIG",
            message=msg,
            mem_limit_note=mem_note,
        )
        print(f"Error: {msg}", file=sys.stderr)
        return 2

    def _on_progress(stage: str, fraction: float) -> None:
        if progress_path is not None:
            payload = {
                "stage": stage,
                "progress": float(fraction),
                "updated_at": time.time(),
                "mem_limit_note": mem_note,
            }
            with contextlib.suppress(OSError):
                _atomic_write_text(json.dumps(payload), progress_path)

    if progress_path is not None:
        _on_progress("starting", 0.0)

    hypotheses_override: list[type[Hypothesis]] | None = None
    hook_target: Any = None
    if args.test_hook:
        try:
            hook_target = _load_test_hook(args.test_hook)
        except Exception as exc:
            msg = str(exc)
            err_code = (
                "TEST_HOOK_DENIED" if isinstance(exc, PermissionError) else "TEST_HOOK_INVALID"
            )
            _write_error_sidecar(
                error_path,
                code=err_code,
                message=msg,
                mem_limit_note=mem_note,
            )
            print(f"Error: {msg}", file=sys.stderr)
            return 2

    try:
        if hook_target is not None:
            if isinstance(hook_target, type) and issubclass(hook_target, Hypothesis):
                hypotheses_override = [hook_target]
                result = diagnose(
                    config,
                    hypotheses=hypotheses_override,
                    thresholds=Thresholds(),
                    on_progress=_on_progress,
                )
            elif callable(hook_target):
                fn: Callable[..., Any] = hook_target
                sig = inspect.signature(fn)
                hook_val = fn(config) if len(sig.parameters) >= 1 else fn()
                if isinstance(hook_val, AnalysisResult):
                    result = hook_val
                elif isinstance(hook_val, list) and all(
                    isinstance(item, type) and issubclass(item, Hypothesis) for item in hook_val
                ):
                    result = diagnose(
                        config,
                        hypotheses=hook_val,
                        thresholds=Thresholds(),
                        on_progress=_on_progress,
                    )
                else:
                    raise TypeError(
                        "Test hook must return AnalysisResult or list[type[Hypothesis]]."
                    )
            else:
                raise TypeError("Test hook target must be a Hypothesis subclass or callable.")
        else:
            result = diagnose(config, thresholds=Thresholds(), on_progress=_on_progress)
    except MemoryError as exc:
        msg = f"Job exceeded memory limit: {exc}"
        _write_error_sidecar(error_path, code="MEMORY_LIMIT", message=msg, mem_limit_note=mem_note)
        print(f"Error: {msg}", file=sys.stderr)
        return 1
    except ContractViolation as exc:
        _write_error_sidecar(
            error_path,
            code=exc.code.value,
            message=exc.message,
            mem_limit_note=mem_note,
        )
        print(f"Contract error: {exc}", file=sys.stderr)
        return 2
    except InvalidModelSpec as exc:
        _write_error_sidecar(
            error_path,
            code="INVALID_MODEL_SPEC",
            message=str(exc),
            mem_limit_note=mem_note,
        )
        print(f"Invalid model spec: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        _write_error_sidecar(
            error_path,
            code="INTERNAL_ERROR",
            message=msg,
            mem_limit_note=mem_note,
        )
        print(f"Internal error: {msg}", file=sys.stderr)
        return 1

    if mem_note and mem_note not in result.warnings:
        result = result.model_copy(update={"warnings": [*result.warnings, mem_note]})

    _atomic_write_text(result.model_dump_json(indent=2) + "\n", out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
