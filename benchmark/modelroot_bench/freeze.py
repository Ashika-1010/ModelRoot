"""Frozen threshold artifacts and integrity verification (M24)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from modelroot.config.thresholds import Thresholds
from modelroot.evidence.rules import RULE_SET_VERSION
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from modelroot_bench.datasets.real import get_datasets_config_path, verify_assignment_policy
from modelroot_bench.manifest import _canonical_sha256, collect_versions

SEED_SETS: dict[str, tuple[int, ...]] = {
    "A": (100, 101, 102),
    "B": (200, 201, 202),
    "C": (300, 301, 302),
}

# Development and mini seeds that must never overlap held-out seed sets.
DEV_RESERVED_SEEDS: frozenset[int] = frozenset({42, 43, 44, 45, 46, 47, 48, 49, 50})


class FreezeValidationError(ValueError):
    """Raised when freeze inputs are invalid, infeasible, or fail verification."""


class FreezeTamperError(FreezeValidationError):
    """Raised when a freeze or tuning artifact fails cryptographic hash verification."""


class FrozenThresholds(BaseModel):
    """Immutable frozen threshold artifact for guarded held-out evaluation (M24)."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    freeze_version: str
    rule_set_version: str
    thresholds: Thresholds
    tuned: bool
    tuning_report_hash: str | None = None
    assignment_sha256: str
    seed_set: str
    seeds: list[int] = Field(default_factory=list)
    versions: dict[str, str] = Field(default_factory=dict)
    git_commit: str | None = None
    code_fingerprint: str
    frozen_hash: str = ""


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def get_default_frozen_dir() -> Path:
    """Return default ``benchmark/frozen`` directory."""
    return _repo_root() / "benchmark" / "frozen"


def get_seed_set(seed_set: str) -> tuple[int, ...]:
    """Validate and resolve a named held-out seed set (e.g. ``'A'`` -> ``(100, 101, 102)``)."""
    key = seed_set.strip().upper()
    if key not in SEED_SETS:
        raise FreezeValidationError(
            f"Unknown seed_set {seed_set!r}; expected one of {sorted(SEED_SETS)}."
        )
    seeds = SEED_SETS[key]
    overlap = set(seeds) & DEV_RESERVED_SEEDS
    if overlap:
        raise FreezeValidationError(
            f"Seed set {key!r} overlaps reserved development seeds: {sorted(overlap)}."
        )
    return seeds


def compute_code_fingerprint(core_package_dir: Path | None = None) -> str:
    """Compute SHA-256 over sorted relative paths and contents of ``core/src/modelroot/**/*.py``."""
    root = core_package_dir or (_repo_root() / "core" / "src" / "modelroot")
    if not root.is_dir():
        raise FileNotFoundError(f"Core source directory not found for code fingerprint: {root}")
    py_files = sorted(
        (p for p in root.rglob("*.py") if p.is_file()),
        key=lambda p: p.relative_to(root).as_posix(),
    )
    if not py_files:
        raise FreezeValidationError(f"No Python files found under {root} for code fingerprint.")
    hasher = hashlib.sha256()
    for py_path in py_files:
        rel = py_path.relative_to(root).as_posix()
        # Normalize CRLF -> LF so fingerprint stays stable across Windows and Linux checkouts.
        content = py_path.read_bytes().replace(b"\r\n", b"\n")
        hasher.update(rel.encode("utf-8"))
        hasher.update(b"\0")
        hasher.update(content)
        hasher.update(b"\0")
    return hasher.hexdigest()


def _get_git_commit_safe(repo_root: Path | None = None) -> str | None:
    root = repo_root or _repo_root()
    if not (root / ".git").exists():
        return None
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    sha = proc.stdout.strip()
    return sha or None


def compute_frozen_hash(frozen: FrozenThresholds) -> str:
    """Compute canonical SHA-256 over freeze content excluding ``frozen_hash``."""
    payload = frozen.model_dump(mode="json", exclude={"frozen_hash"})
    return _canonical_sha256(payload)


def suggested_git_tag_command(freeze_version: str) -> str:
    """Return the manual git tag suggestion string (never auto-executed)."""
    clean_ver = freeze_version.strip()
    return f'git tag -a freeze-{clean_ver} -m "ModelRoot M24 frozen thresholds {clean_ver}"'


def _atomic_write_json(payload_text: str, out_path: Path) -> None:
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
            f.write(payload_text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _load_and_verify_tuning_report(tuning_dir: Path) -> tuple[Thresholds, str]:
    report_path = tuning_dir / "tuning_report.json"
    if not report_path.is_file():
        raise FreezeValidationError(f"Tuning report not found: {report_path}")
    try:
        raw: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FreezeTamperError(f"Invalid tuning_report.json at {report_path}: {exc}") from exc

    recorded_hash = raw.get("report_hash")
    if not isinstance(recorded_hash, str) or not recorded_hash:
        raise FreezeTamperError(f"Tuning report missing 'report_hash' in {report_path}.")
    payload_without_hash = {k: v for k, v in raw.items() if k != "report_hash"}
    expected_hash = _canonical_sha256(payload_without_hash)
    if recorded_hash != expected_hash:
        raise FreezeTamperError(
            f"Tuning report hash mismatch in {report_path}: "
            f"expected {expected_hash}, got {recorded_hash}."
        )

    if raw.get("feasible") is not True:
        raise FreezeValidationError(
            f"Cannot freeze infeasible tuning output in {report_path}; "
            "use --defaults or resolve tuning infeasibility first."
        )

    best_thresholds_raw = raw.get("best_thresholds")
    if not isinstance(best_thresholds_raw, dict):
        raise FreezeValidationError(f"Missing 'best_thresholds' in {report_path}.")
    try:
        thresholds = Thresholds.model_validate(best_thresholds_raw)
    except ValidationError as exc:
        raise FreezeValidationError(f"Invalid threshold payload in {report_path}: {exc}") from exc
    return thresholds, recorded_hash


def create_freeze(
    *,
    version: str,
    seed_set: str,
    tuning_dir: str | Path | None = None,
    defaults: bool = False,
    out_dir: str | Path | None = None,
    datasets_config_path: Path | None = None,
    core_package_dir: Path | None = None,
) -> tuple[FrozenThresholds, Path, str]:
    """Create and atomically persist a verified frozen threshold artifact.

    Exactly one of *tuning_dir* or ``defaults=True`` must be supplied.
    """
    clean_version = version.strip()
    if not clean_version:
        raise FreezeValidationError("Freeze version must not be empty.")
    if bool(tuning_dir) == bool(defaults):
        raise FreezeValidationError("Specify exactly one of --tuning DIR or --defaults.")

    seed_key = seed_set.strip().upper()
    seeds = list(get_seed_set(seed_key))

    if tuning_dir is not None:
        thresholds, tuning_hash = _load_and_verify_tuning_report(Path(tuning_dir))
        tuned = True
    else:
        thresholds = Thresholds()
        tuning_hash = None
        tuned = False

    ds_cfg_path = datasets_config_path or get_datasets_config_path()
    try:
        raw_ds_cfg = json.loads(ds_cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FreezeValidationError(f"Unable to read datasets config {ds_cfg_path}: {exc}") from exc
    assignment_sha = verify_assignment_policy(raw_ds_cfg, config_path=ds_cfg_path)
    code_fp = compute_code_fingerprint(core_package_dir=core_package_dir)

    frozen_dir = Path(out_dir) if out_dir is not None else get_default_frozen_dir()
    out_path = frozen_dir / f"thresholds_{clean_version}.json"
    if out_path.exists():
        raise FileExistsError(
            f"Frozen artifact already exists at {out_path}; create a new version (e.g. v2)."
        )

    draft = FrozenThresholds(
        freeze_version=clean_version,
        rule_set_version=RULE_SET_VERSION,
        thresholds=thresholds,
        tuned=tuned,
        tuning_report_hash=tuning_hash,
        assignment_sha256=assignment_sha,
        seed_set=seed_key,
        seeds=seeds,
        versions=collect_versions(),
        git_commit=_get_git_commit_safe(),
        code_fingerprint=code_fp,
        frozen_hash="",
    )
    frozen = draft.model_copy(update={"frozen_hash": compute_frozen_hash(draft)})
    _atomic_write_json(frozen.model_dump_json(indent=2) + "\n", out_path)
    return frozen, out_path, suggested_git_tag_command(clean_version)


def load_and_verify_freeze(path: str | Path) -> FrozenThresholds:
    """Load a frozen threshold file and verify schema and canonical ``frozen_hash``."""
    freeze_path = Path(path)
    if not freeze_path.is_file():
        raise FileNotFoundError(f"Frozen thresholds file not found: {freeze_path}")
    try:
        raw_text = freeze_path.read_text(encoding="utf-8")
        frozen = FrozenThresholds.model_validate_json(raw_text)
    except (OSError, ValidationError) as exc:
        raise FreezeTamperError(
            f"Invalid or corrupted freeze artifact at {freeze_path}: {exc}"
        ) from exc

    expected_hash = compute_frozen_hash(frozen)
    if not frozen.frozen_hash or frozen.frozen_hash != expected_hash:
        raise FreezeTamperError(
            f"Frozen threshold hash mismatch in {freeze_path}: "
            f"expected {expected_hash}, found {frozen.frozen_hash!r}."
        )
    return frozen
