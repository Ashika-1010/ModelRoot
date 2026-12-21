"""Reproducibility manifest generation and verification for benchmark runs (M23).

Captures software/rule/schema versions, dataset policy digests, grid digests,
threshold digests, and deterministic result digests into a JSON artifact with
a stable canonical SHA-256 ``manifest_hash``.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import tempfile
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Any

import modelroot
from modelroot.config.thresholds import Thresholds
from modelroot.evidence.rules import RULE_SET_VERSION
from modelroot.schemas.common import SCHEMA_VERSION as CORE_SCHEMA_VERSION
from pydantic import BaseModel, ConfigDict, Field

import modelroot_bench
from modelroot_bench.scenario import BenchmarkRecord, ScenarioSpec


class BenchmarkManifest(BaseModel):
    """Reproducibility manifest for a benchmark execution (M23).

    All fields participate in deterministic ``manifest_hash`` calculation;
    no volatile wall-clock timestamps are embedded.
    """

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    grid_name: str
    n_scenarios: int
    n_completed: int = 0
    n_errors: int = 0
    workers: int = 1
    timeout_s: float | None = None
    versions: dict[str, str] = Field(default_factory=dict)
    grid_sha256: str
    thresholds_sha256: str
    assignment_sha256: str | None = None
    results_sha256: str | None = None
    git_commit: str | None = None
    manifest_hash: str = ""
    freeze_version: str | None = None
    frozen_hash: str | None = None
    seed_set: str | None = None
    run_id: str | None = None


def _canonical_sha256(payload: Any) -> str:
    """Compute a stable SHA-256 hex digest from canonical JSON."""
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _safe_pkg_version(name: str) -> str:
    try:
        return pkg_version(name)
    except PackageNotFoundError:
        return "unknown"


def collect_versions() -> dict[str, str]:
    """Collect sorted software, rule-set, and schema versions."""
    raw = {
        "core_schema": CORE_SCHEMA_VERSION,
        "modelroot": modelroot.__version__,
        "modelroot_bench": modelroot_bench.__version__,
        "numpy": _safe_pkg_version("numpy"),
        "pandas": _safe_pkg_version("pandas"),
        "pydantic": _safe_pkg_version("pydantic"),
        "python": platform.python_version(),
        "rule_set": RULE_SET_VERSION,
        "scikit_learn": _safe_pkg_version("scikit-learn"),
        "scipy": _safe_pkg_version("scipy"),
    }
    return {k: raw[k] for k in sorted(raw)}


def compute_grid_sha256(specs: Sequence[ScenarioSpec]) -> str:
    """Compute a deterministic SHA-256 digest over ordered scenario specifications."""
    payload = [spec.model_dump(mode="json") for spec in specs]
    return _canonical_sha256(payload)


def compute_thresholds_sha256(thresholds: Thresholds | None = None) -> str:
    """Compute a deterministic SHA-256 digest of ModelRoot decision thresholds."""
    th = thresholds or Thresholds()
    return _canonical_sha256(th.model_dump(mode="json"))


def compute_results_sha256(records: Sequence[BenchmarkRecord]) -> str:
    """Compute order-independent SHA-256 over scenario outcomes and analysis hashes.

    Sorted by ``spec.id`` and excludes volatile wall-clock ``runtime_s`` so
    serial, parallel, and resumed runs with identical outcomes yield the same hash.
    """
    entries: list[dict[str, Any]] = []
    for rec in sorted(records, key=lambda r: r.spec.id):
        res = rec.result
        entries.append(
            {
                "id": rec.spec.id,
                "status": res.status if res is not None else "missing",
                "analysis_hash": res.analysis_hash if res is not None else "",
                "statuses": dict(sorted(res.statuses.items())) if res is not None else {},
                "control_statuses": (
                    dict(sorted(res.control_statuses.items())) if res is not None else {}
                ),
                "impact": round(float(rec.ground_truth.impact), 12),
                "no_effect": bool(rec.ground_truth.no_effect),
            }
        )
    return _canonical_sha256(entries)


def _read_assignment_sha256(datasets_config_path: Path | None = None) -> str | None:
    """Read immutable dev/held-out assignment digest from benchmark/configs/datasets.json."""
    if datasets_config_path is None:
        repo_root = Path(__file__).resolve().parent.parent.parent
        datasets_config_path = repo_root / "benchmark" / "configs" / "datasets.json"
    if not datasets_config_path.is_file():
        return None
    try:
        raw = json.loads(datasets_config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    digest = raw.get("assignment_sha256")
    return str(digest) if isinstance(digest, str) and digest else None


def _get_git_commit() -> str | None:
    """Best-effort lookup of the current Git HEAD commit SHA."""
    repo_root = Path(__file__).resolve().parent.parent.parent
    if not (repo_root / ".git").exists():
        return None
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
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


def compute_manifest_hash(manifest: BenchmarkManifest) -> str:
    """Compute stable SHA-256 digest over all deterministic manifest fields."""
    payload = manifest.model_dump(mode="json", exclude={"manifest_hash"})
    return _canonical_sha256(payload)


def build_manifest(
    *,
    grid_name: str,
    specs: Sequence[ScenarioSpec],
    records: Sequence[BenchmarkRecord] | None = None,
    workers: int = 1,
    timeout_s: float | None = None,
    datasets_config_path: Path | None = None,
    include_git_commit: bool = True,
    thresholds: Thresholds | None = None,
    freeze_version: str | None = None,
    frozen_hash: str | None = None,
    seed_set: str | None = None,
    run_id: str | None = None,
) -> BenchmarkManifest:
    """Build a deterministic :class:`BenchmarkManifest` with a populated ``manifest_hash``.

    Args:
        grid_name: Name or path identifier of the executed grid.
        specs: Ordered scenario specifications in the run.
        records: Optional completed/error benchmark records produced by the run.
        workers: Configured worker count.
        timeout_s: Configured per-scenario timeout in seconds (or ``None``).
        datasets_config_path: Optional override path to ``datasets.json``.
        include_git_commit: Whether to record current Git HEAD SHA if available.

    Returns:
        Validated :class:`BenchmarkManifest`.
    """
    rec_list = list(records) if records is not None else []
    n_completed = sum(
        1 for r in rec_list if r.result is not None and r.result.status == "completed"
    )
    n_errors = sum(1 for r in rec_list if r.result is not None and r.result.status == "error")

    manifest = BenchmarkManifest(
        grid_name=grid_name,
        n_scenarios=len(specs),
        n_completed=n_completed,
        n_errors=n_errors,
        workers=workers,
        timeout_s=timeout_s,
        versions=collect_versions(),
        grid_sha256=compute_grid_sha256(specs),
        thresholds_sha256=compute_thresholds_sha256(thresholds),
        assignment_sha256=_read_assignment_sha256(datasets_config_path),
        results_sha256=compute_results_sha256(rec_list) if records is not None else None,
        git_commit=_get_git_commit() if include_git_commit else None,
        freeze_version=freeze_version,
        frozen_hash=frozen_hash,
        seed_set=seed_set,
        run_id=run_id,
    )
    return manifest.model_copy(update={"manifest_hash": compute_manifest_hash(manifest)})


def write_manifest(manifest: BenchmarkManifest, path: str | Path) -> Path:
    """Write a manifest JSON file atomically via temp file, flush/fsync, and ``os.replace``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = manifest.model_dump_json(indent=2) + "\n"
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
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return out_path


def read_manifest(path: str | Path) -> BenchmarkManifest:
    """Read and validate a :class:`BenchmarkManifest` from JSON."""
    in_path = Path(path)
    return BenchmarkManifest.model_validate_json(in_path.read_text(encoding="utf-8"))
