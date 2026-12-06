"""Official-source acquisition and SHA-256 verification for M22 real datasets.

Usage:
    python benchmark/scripts/download_data.py --dataset all
    python benchmark/scripts/download_data.py --dataset default_credit magic_gamma
    python benchmark/scripts/download_data.py --verify-only

This script never alters ``benchmark/configs/datasets.json``. It computes SHA-256
digests locally into ``<data_dir>/manifest.json``, refuses mismatches against either
pinned config hashes or existing local manifest hashes (unless ``--force`` is set),
and writes cleaned CSV files to ``<data_dir>/processed/<name>.csv``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

# Allow running directly as a standalone script (`python benchmark/scripts/download_data.py`)
_BENCH_ROOT = Path(__file__).resolve().parent.parent
if str(_BENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(_BENCH_ROOT))

from modelroot_bench.datasets.real import (  # noqa: E402
    get_default_data_dir,
    load_real_dataset_configs,
    preprocess_from_zip_file,
)

UrlOpener = Callable[[str], Any]


def sha256_bytes(payload: bytes) -> str:
    """Compute hex SHA-256 digest of in-memory bytes."""
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file on disk."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(actual: str, expected: str | None, context: str) -> None:
    """Raise ``ValueError`` when an expected SHA-256 digest is present and mismatches."""
    if expected is not None and actual.lower() != expected.lower():
        raise ValueError(
            f"SHA-256 verification failed for {context}: "
            f"expected {expected.lower()}, got {actual.lower()}."
        )


def _default_urlopen(url: str) -> Any:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "ModelRoot-DatasetAcquisition/1.0"},
    )
    return urllib.request.urlopen(req, timeout=120)


def load_local_manifest(manifest_path: Path) -> dict[str, Any]:
    """Load existing local SHA-256 manifest or return an empty manifest structure."""
    if not manifest_path.is_file():
        return {"schema_version": "1.0", "datasets": {}}
    with manifest_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or not isinstance(data.get("datasets"), dict):
        raise ValueError(f"Corrupt local manifest at {manifest_path}.")
    return data


def save_local_manifest(manifest_path: Path, manifest: dict[str, Any]) -> None:
    """Persist local manifest JSON atomically."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(manifest_path)


def _download_to_temp_and_hash(url_fn: UrlOpener, url: str, tmp_path: Path) -> str:
    """Stream HTTP response to *tmp_path* while computing SHA-256, removing partial on failure."""
    digest = hashlib.sha256()
    try:
        with url_fn(url) as resp, tmp_path.open("wb") as out_file:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                digest.update(chunk)
                out_file.write(chunk)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return digest.hexdigest()


def prepare_dataset(
    name: str,
    cfg: dict[str, Any],
    data_dir: Path,
    *,
    force: bool = False,
    verify_only: bool = False,
    opener: UrlOpener | None = None,
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Download (unless present or ``verify_only``), verify SHA-256, and preprocess one dataset."""
    raw_dir = data_dir / "raw"
    proc_dir = data_dir / "processed"
    raw_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    raw_path = raw_dir / f"{name}.zip"
    proc_path = proc_dir / f"{name}.csv"
    pinned_sha = cfg.get("sha256")
    manifest_entry = manifest.get("datasets", {}).get(name, {}) if manifest is not None else {}
    expected_manifest_raw_sha = manifest_entry.get("raw_sha256") if not force else None

    if verify_only:
        if not raw_path.is_file():
            raise FileNotFoundError(f"Cannot verify {name!r}: raw archive not found at {raw_path}.")
        raw_sha = sha256_file(raw_path)
        verify_sha256(raw_sha, pinned_sha, f"{name} raw archive (datasets.json)")
        verify_sha256(raw_sha, expected_manifest_raw_sha, f"{name} raw archive (local manifest)")

        if not proc_path.is_file():
            raise FileNotFoundError(
                f"Cannot verify {name!r}: processed CSV not found at {proc_path}."
            )
        proc_sha = sha256_file(proc_path)
        verify_sha256(
            proc_sha,
            manifest_entry.get("processed_sha256") if not force else None,
            f"{name} processed CSV (local manifest)",
        )
        return {
            "name": name,
            "role": cfg["role"],
            "source_url": cfg["source_url"],
            "license": cfg["license"],
            "raw_path": str(raw_path),
            "raw_sha256": raw_sha,
            "processed_path": str(proc_path),
            "processed_sha256": proc_sha,
            "verified": True,
        }

    url_fn = opener or _default_urlopen
    tmp_raw: Path | None = None
    tmp_proc: Path | None = None
    try:
        if force or not raw_path.is_file():
            tmp_raw = raw_dir / f".{name}.zip.tmp"
            raw_sha = _download_to_temp_and_hash(url_fn, str(cfg["source_url"]), tmp_raw)
            verify_sha256(raw_sha, pinned_sha, f"{name} downloaded archive (datasets.json)")
            verify_sha256(
                raw_sha, expected_manifest_raw_sha, f"{name} downloaded archive (manifest)"
            )
            source_zip = tmp_raw
        else:
            raw_sha = sha256_file(raw_path)
            verify_sha256(raw_sha, pinned_sha, f"{name} cached archive (datasets.json)")
            verify_sha256(raw_sha, expected_manifest_raw_sha, f"{name} cached archive (manifest)")
            source_zip = raw_path

        df = preprocess_from_zip_file(name, source_zip)

        expected_rows = cfg.get("expected_rows")
        if expected_rows is not None and len(df) != int(expected_rows):
            raise ValueError(f"{name} expected {expected_rows} preprocessed rows, got {len(df)}.")
        expected_cols = cfg.get("expected_cols")
        if expected_cols is not None and len(df.columns) != int(expected_cols):
            raise ValueError(
                f"{name} expected {expected_cols} preprocessed columns, got {len(df.columns)}."
            )

        tmp_proc = proc_dir / f".{name}.csv.tmp"
        df.to_csv(tmp_proc, index=False, lineterminator="\n")
        proc_sha = sha256_file(tmp_proc)

        # Promote staged artifacts only after download, SHA-256, and preprocessing succeed.
        if tmp_raw is not None:
            tmp_raw.replace(raw_path)
            tmp_raw = None
        tmp_proc.replace(proc_path)
        tmp_proc = None
    except BaseException:
        if tmp_raw is not None:
            tmp_raw.unlink(missing_ok=True)
        if tmp_proc is not None:
            tmp_proc.unlink(missing_ok=True)
        raise

    target_col = str(cfg["target"])
    return {
        "name": name,
        "role": cfg["role"],
        "uci_id": cfg["uci_id"],
        "source_url": cfg["source_url"],
        "license": cfg["license"],
        "raw_path": str(raw_path),
        "raw_sha256": raw_sha,
        "processed_path": str(proc_path),
        "processed_sha256": proc_sha,
        "rows": len(df),
        "cols": len(df.columns),
        "positive_rate": float(df[target_col].mean()),
        "updated_utc": datetime.now(UTC).isoformat(),
    }


def main(
    argv: Sequence[str] | None = None,
    *,
    opener: UrlOpener | None = None,
) -> int:
    """CLI entrypoint for downloading, preprocessing, and verifying M22 real datasets."""
    parser = argparse.ArgumentParser(description="Acquire and verify ModelRoot M22 real datasets.")
    parser.add_argument(
        "--dataset",
        nargs="+",
        default=["all"],
        help="Dataset name(s) to acquire or 'all' (default: all).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Local data cache directory (defaults to MODELROOT_DATA_DIR or benchmark/data).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional override path to datasets.json.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite existing raw/processed artifacts.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing local raw archives and processed CSVs against SHA-256 records.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    configs = load_real_dataset_configs(args.config)
    selected = list(configs.keys()) if "all" in args.dataset else list(args.dataset)
    unknown = [name for name in selected if name not in configs]
    if unknown:
        raise SystemExit(f"Unknown dataset(s): {unknown}. Available: {sorted(configs.keys())}")

    data_dir = args.data_dir if args.data_dir is not None else get_default_data_dir()
    manifest_path = data_dir / "manifest.json"
    manifest = load_local_manifest(manifest_path)

    for name in selected:
        entry = prepare_dataset(
            name=name,
            cfg=configs[name],
            data_dir=data_dir,
            force=args.force,
            verify_only=args.verify_only,
            opener=opener,
            manifest=manifest,
        )
        if not args.verify_only:
            manifest["datasets"][name] = entry
        print(
            f"[{name}] role={entry['role']} raw_sha256={entry['raw_sha256'][:12]}... "
            f"proc_sha256={entry['processed_sha256'][:12]}..."
        )

    if not args.verify_only:
        save_local_manifest(manifest_path, manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
