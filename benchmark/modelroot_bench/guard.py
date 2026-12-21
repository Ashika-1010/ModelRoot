"""Guarded held-out benchmark execution protocol and run log (M24)."""

from __future__ import annotations

import json
import os
import tempfile
import uuid
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from modelroot.evidence.rules import RULE_SET_VERSION
from pydantic import BaseModel, ConfigDict, ValidationError

from modelroot_bench.datasets.real import get_datasets_config_path, verify_assignment_policy
from modelroot_bench.freeze import (
    FreezeTamperError,
    FrozenThresholds,
    compute_code_fingerprint,
    get_default_frozen_dir,
    get_seed_set,
    load_and_verify_freeze,
)
from modelroot_bench.io import _is_truncated_trailing_json
from modelroot_bench.scenario import ScenarioSpec


class HeldoutGuardError(RuntimeError):
    """Raised when held-out execution violates any M24 protocol guard condition."""


class HeldoutRunLogEntry(BaseModel):
    """Append-only audit record in ``benchmark/frozen/heldout_runs.jsonl``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    run_id: str
    status: Literal["started", "completed", "failed"]
    freeze_version: str
    frozen_hash: str
    rule_set_version: str
    seed_set: str
    seeds: list[int]
    assignment_sha256: str
    code_fingerprint: str
    out_path: str
    n_scenarios: int = 0
    n_completed: int = 0
    n_errors: int = 0
    manifest_hash: str | None = None
    error: str | None = None


class HeldoutRunAuthorization(BaseModel):
    """Validated guard token authorizing a single guarded held-out run or resume."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    resumed: bool
    frozen: FrozenThresholds
    guard_log_path: Path
    out_path: Path


def get_default_guard_log_path() -> Path:
    """Return default ``benchmark/frozen/heldout_runs.jsonl`` path."""
    return get_default_frozen_dir() / "heldout_runs.jsonl"


def _rewrite_guard_log_atomic(entries: Sequence[HeldoutRunLogEntry], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(entry.model_dump_json() + "\n" for entry in entries)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=log_path.parent,
            prefix=f".{log_path.name}.tmp.",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, log_path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def append_heldout_log_entry(entry: HeldoutRunLogEntry, path: str | Path) -> None:
    """Append and fsync one guard log entry cleanly, recovering truncated tails if present."""
    log_path = Path(path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if log_path.exists() and log_path.stat().st_size > 0:
        existing, truncated = _load_heldout_run_log_with_recovery(log_path)
        raw_bytes = log_path.read_bytes()
        if truncated or not raw_bytes.endswith(b"\n"):
            _rewrite_guard_log_atomic([*existing, entry], log_path)
            return
    line = entry.model_dump_json() + "\n"
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def _load_heldout_run_log_with_recovery(
    path: str | Path,
) -> tuple[list[HeldoutRunLogEntry], bool]:
    """Read guard log entries and report whether a trailing incomplete line was discarded."""
    log_path = Path(path)
    if not log_path.exists():
        return [], False
    raw_text = log_path.read_text(encoding="utf-8")
    raw_lines = raw_text.splitlines()
    non_empty = [idx for idx, ln in enumerate(raw_lines) if ln.strip()]
    if not non_empty:
        return [], False
    last_idx = non_empty[-1]
    entries: list[HeldoutRunLogEntry] = []
    discarded_trailing = False
    for idx in non_empty:
        line_str = raw_lines[idx].strip()
        is_last = idx == last_idx
        try:
            data: Any = json.loads(line_str)
        except json.JSONDecodeError as exc:
            if is_last and _is_truncated_trailing_json(raw_text, line_str, exc):
                warnings.warn(
                    f"Discarding incomplete trailing guard log line {idx + 1} in {log_path}: {exc}",
                    stacklevel=2,
                )
                discarded_trailing = True
                continue
            raise HeldoutGuardError(
                f"Corrupted guard log on line {idx + 1} of {log_path}: {exc}"
            ) from exc
        try:
            entries.append(HeldoutRunLogEntry.model_validate(data))
        except ValidationError as exc:
            raise HeldoutGuardError(
                f"Invalid guard log entry on line {idx + 1} of {log_path}: {exc}"
            ) from exc
    return entries, discarded_trailing


def load_heldout_run_log(path: str | Path) -> list[HeldoutRunLogEntry]:
    """Read guard log entries, safely discarding only a truncated trailing write."""
    entries, _ = _load_heldout_run_log_with_recovery(path)
    return entries


def _fold_run_states(
    entries: Sequence[HeldoutRunLogEntry],
) -> dict[str, tuple[HeldoutRunLogEntry, str]]:
    """Map each run_id to ``(latest_entry, state)`` where state is started|completed|failed."""
    states: dict[str, tuple[HeldoutRunLogEntry, str]] = {}
    for entry in entries:
        states[entry.run_id] = (entry, entry.status)
    return states


def authorize_heldout_run(
    *,
    specs: Sequence[ScenarioSpec],
    frozen_path: str | Path | None,
    confirm_final: bool,
    out_path: str | Path,
    resume_run_id: str | None = None,
    guard_log_path: str | Path | None = None,
    datasets_config_path: Path | None = None,
    core_package_dir: Path | None = None,
    run_id_factory: Any = None,
) -> HeldoutRunAuthorization:
    """Enforce all six M24 held-out execution guards before any scenario runs.

    Refuses with ``HeldoutGuardError`` and executes zero analyses when any guard fails:
      a. Freeze file missing.
      b. Frozen hash invalid / tampered.
      c. ``--confirm-final`` missing.
      d. ``heldout_runs.jsonl`` already has a run for the same freeze version or seed set
         (except resuming an uncompleted ``started`` run with matching ``run_id`` and
         ``frozen_hash``).
      e. Recorded ``assignment_sha256`` or ``code_fingerprint`` (or rule set version)
         differs from current repository state.
      f. Any scenario is not explicitly assigned ``role="heldout"``.
    """
    # (a) Freeze missing
    if frozen_path is None:
        raise HeldoutGuardError("Refusing held-out run: --frozen FILE is required.")
    f_path = Path(frozen_path)
    if not f_path.is_file():
        raise HeldoutGuardError(f"Refusing held-out run: freeze file missing at {f_path}.")

    # (b) Frozen hash invalid / tampered
    try:
        frozen = load_and_verify_freeze(f_path)
    except (FileNotFoundError, FreezeTamperError, ValueError) as exc:
        raise HeldoutGuardError(f"Refusing held-out run: invalid freeze file: {exc}") from exc

    # (c) --confirm-final missing
    if not confirm_final:
        raise HeldoutGuardError(
            "Refusing held-out run: --confirm-final is required for final held-out evaluation."
        )

    # (e) Assignment hash, rule set version, and code fingerprint must match current workspace
    ds_cfg_path = datasets_config_path or get_datasets_config_path()
    try:
        raw_ds_cfg = json.loads(ds_cfg_path.read_text(encoding="utf-8"))
        current_assignment_sha = verify_assignment_policy(raw_ds_cfg, config_path=ds_cfg_path)
    except Exception as exc:
        raise HeldoutGuardError(
            f"Refusing held-out run: dataset assignment verification failed: {exc}"
        ) from exc

    if frozen.assignment_sha256 != current_assignment_sha:
        raise HeldoutGuardError(
            "Refusing held-out run: assignment_sha256 mismatch "
            f"(freeze={frozen.assignment_sha256}, current={current_assignment_sha})."
        )

    if frozen.rule_set_version != RULE_SET_VERSION:
        raise HeldoutGuardError(
            "Refusing held-out run: rule_set_version mismatch "
            f"(freeze={frozen.rule_set_version!r}, current={RULE_SET_VERSION!r})."
        )

    try:
        current_code_fp = compute_code_fingerprint(core_package_dir=core_package_dir)
    except Exception as exc:
        raise HeldoutGuardError(
            f"Refusing held-out run: unable to compute code_fingerprint: {exc}"
        ) from exc

    if frozen.code_fingerprint != current_code_fp:
        raise HeldoutGuardError(
            "Refusing held-out run: code_fingerprint mismatch "
            f"(freeze={frozen.code_fingerprint}, current={current_code_fp}). "
            "Create a new rule-set freeze before running held-out."
        )

    # Validate seed set contract cleanly
    expected_seeds = list(get_seed_set(frozen.seed_set))
    if list(frozen.seeds) != expected_seeds:
        raise HeldoutGuardError(
            f"Refusing held-out run: freeze seeds {frozen.seeds} do not match "
            f"seed_set {frozen.seed_set!r} ({expected_seeds})."
        )

    # (f) Every scenario must explicitly carry role='heldout' and not target a dev dataset
    if not specs:
        raise HeldoutGuardError("Refusing held-out run: scenario list is empty.")
    ds_roles = {
        str(k): str(v.get("role", ""))
        for k, v in dict(raw_ds_cfg.get("datasets") or {}).items()
        if isinstance(v, dict)
    }
    for spec in specs:
        if spec.role != "heldout":
            raise HeldoutGuardError(
                f"Refusing held-out run: scenario {spec.id!r} has role={spec.role!r}, "
                "expected 'heldout'."
            )
        if spec.dataset in ds_roles and ds_roles[spec.dataset] != "heldout":
            raise HeldoutGuardError(
                f"Refusing held-out run: scenario {spec.id!r} uses dataset "
                f"{spec.dataset!r} assigned to role={ds_roles[spec.dataset]!r}, not 'heldout'."
            )

    # (d) Check guard log for prior runs matching freeze_version or seed_set
    log_path = Path(guard_log_path) if guard_log_path is not None else get_default_guard_log_path()
    entries = load_heldout_run_log(log_path)
    run_states = _fold_run_states(entries)

    resumed_entry: HeldoutRunLogEntry | None = None
    for existing_id, (entry, state) in run_states.items():
        same_freeze = entry.freeze_version == frozen.freeze_version
        same_seed_set = entry.seed_set == frozen.seed_set
        if not (same_freeze or same_seed_set):
            continue

        if state == "started":
            if (
                resume_run_id is not None
                and resume_run_id == existing_id
                and entry.frozen_hash == frozen.frozen_hash
                and same_freeze
                and same_seed_set
            ):
                resumed_entry = entry
                continue
            raise HeldoutGuardError(
                f"Refusing held-out run: interrupted run_id={existing_id!r} is marked 'started' "
                f"for freeze_version={entry.freeze_version!r}, seed_set={entry.seed_set!r}. "
                "Resume with the exact same --run-id and matching freeze hash rather than "
                "creating a fresh run."
            )

        raise HeldoutGuardError(
            f"Refusing held-out run: guard log {log_path} already records status={state!r} "
            f"(run_id={existing_id!r}) for freeze_version={entry.freeze_version!r}, "
            f"seed_set={entry.seed_set!r}."
        )

    resolved_out = Path(out_path)
    if resumed_entry is not None:
        return HeldoutRunAuthorization(
            run_id=resumed_entry.run_id,
            resumed=True,
            frozen=frozen,
            guard_log_path=log_path,
            out_path=resolved_out,
        )

    if resume_run_id is not None:
        raise HeldoutGuardError(
            f"Refusing held-out resume: no active 'started' entry found for {resume_run_id!r}."
        )

    new_run_id = (
        str(run_id_factory()) if run_id_factory is not None else f"heldout-{uuid.uuid4().hex[:12]}"
    )
    start_entry = HeldoutRunLogEntry(
        run_id=new_run_id,
        status="started",
        freeze_version=frozen.freeze_version,
        frozen_hash=frozen.frozen_hash,
        rule_set_version=frozen.rule_set_version,
        seed_set=frozen.seed_set,
        seeds=list(frozen.seeds),
        assignment_sha256=frozen.assignment_sha256,
        code_fingerprint=frozen.code_fingerprint,
        out_path=str(resolved_out),
        n_scenarios=len(specs),
    )
    append_heldout_log_entry(start_entry, log_path)
    return HeldoutRunAuthorization(
        run_id=new_run_id,
        resumed=False,
        frozen=frozen,
        guard_log_path=log_path,
        out_path=resolved_out,
    )


def record_heldout_completion(
    auth: HeldoutRunAuthorization,
    *,
    n_scenarios: int,
    n_completed: int,
    n_errors: int,
    manifest_hash: str | None = None,
) -> HeldoutRunLogEntry:
    """Append terminal ``completed`` entry to the held-out guard log."""
    entry = HeldoutRunLogEntry(
        run_id=auth.run_id,
        status="completed",
        freeze_version=auth.frozen.freeze_version,
        frozen_hash=auth.frozen.frozen_hash,
        rule_set_version=auth.frozen.rule_set_version,
        seed_set=auth.frozen.seed_set,
        seeds=list(auth.frozen.seeds),
        assignment_sha256=auth.frozen.assignment_sha256,
        code_fingerprint=auth.frozen.code_fingerprint,
        out_path=str(auth.out_path),
        n_scenarios=n_scenarios,
        n_completed=n_completed,
        n_errors=n_errors,
        manifest_hash=manifest_hash,
    )
    append_heldout_log_entry(entry, auth.guard_log_path)
    return entry


def record_heldout_failure(auth: HeldoutRunAuthorization, error: str) -> HeldoutRunLogEntry:
    """Append terminal ``failed`` entry when an authorized run aborts with an error."""
    entry = HeldoutRunLogEntry(
        run_id=auth.run_id,
        status="failed",
        freeze_version=auth.frozen.freeze_version,
        frozen_hash=auth.frozen.frozen_hash,
        rule_set_version=auth.frozen.rule_set_version,
        seed_set=auth.frozen.seed_set,
        seeds=list(auth.frozen.seeds),
        assignment_sha256=auth.frozen.assignment_sha256,
        code_fingerprint=auth.frozen.code_fingerprint,
        out_path=str(auth.out_path),
        error=error,
    )
    append_heldout_log_entry(entry, auth.guard_log_path)
    return entry


def verify_heldout_provenance(
    *,
    frozen: FrozenThresholds,
    manifest_hash: str | None = None,
    guard_log_path: str | Path | None = None,
) -> tuple[bool, str | None, str]:
    """Check whether *frozen* and *manifest_hash* have a completed guard entry."""
    log_path = Path(guard_log_path) if guard_log_path is not None else get_default_guard_log_path()
    if not log_path.exists():
        return False, None, f"Guard log not found at {log_path}"
    try:
        entries = load_heldout_run_log(log_path)
    except HeldoutGuardError as exc:
        return False, None, str(exc)

    states = _fold_run_states(entries)
    for run_id, (entry, state) in states.items():
        if (
            state == "completed"
            and entry.freeze_version == frozen.freeze_version
            and entry.frozen_hash == frozen.frozen_hash
            and entry.seed_set == frozen.seed_set
            and (manifest_hash is None or entry.manifest_hash in (None, manifest_hash))
        ):
            return True, run_id, "Verified completed guarded held-out run"
    return (
        False,
        None,
        f"No matching completed guard entry in {log_path} for "
        f"freeze_version={frozen.freeze_version!r}, seed_set={frozen.seed_set!r}",
    )
