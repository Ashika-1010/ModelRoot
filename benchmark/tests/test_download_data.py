"""Offline tests for benchmark/scripts/download_data.py acquisition & SHA-256 verification."""

from __future__ import annotations

import gzip
import importlib.util
import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "download_data.py"
_SPEC = importlib.util.spec_from_file_location("download_data", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_DOWNLOAD_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["download_data"] = _DOWNLOAD_MOD
_SPEC.loader.exec_module(_DOWNLOAD_MOD)


class _MockResponse:
    def __init__(self, payload: bytes) -> None:
        self._buf = io.BytesIO(payload)

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self) -> _MockResponse:
        return self

    def __exit__(self, *args: Any) -> None:
        return None


def _zip_bytes(member_name: str, data: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(member_name, data)
    return buf.getvalue()


def _write_temp_datasets_config(path: Path, datasets: dict[str, dict[str, Any]]) -> None:
    from modelroot_bench.datasets.real import compute_assignment_sha256

    policy = {
        "dev": [name for name, cfg in datasets.items() if cfg.get("role") == "dev"],
        "heldout": [name for name, cfg in datasets.items() if cfg.get("role") == "heldout"],
    }
    payload = {
        "schema_version": "1.0",
        "assignment_policy": policy,
        "assignment_sha256": compute_assignment_sha256(policy),
        "datasets": datasets,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_download_data_offline_acquisition_manifest_and_verify(
    tmp_path: Path,
) -> None:
    adult_csv = (
        b"39, State-gov, 77516, Bachelors, 13, Never-married, Adm-clerical, "
        b"Not-in-family, White, Male, 2174, 0, 40, United-States, <=50K\n"
        b"52, Self-emp-not-inc, 209642, HS-grad, 9, Married-civ-spouse, "
        b"Exec-managerial, Husband, White, Male, 0, 0, 45, United-States, >50K\n"
    )
    magic_csv = (
        b"10.0,5.0,2.5,0.2,0.1,1.0,2.0,3.0,4.0,50.0,g\n"
        b"20.0,8.0,3.1,0.5,0.2,2.0,3.0,4.0,5.0,70.0,h\n"
    )

    # Minimal covertype_1v2 fixture
    cov_row_1 = [*([2500] * 10), 1, 0, 0, 0, 1, *([0] * 39), 1]
    cov_row_2 = [*([2700] * 10), 0, 1, 0, 0, 0, 1, *([0] * 38), 2]
    cov_gz = gzip.compress(
        pd.DataFrame([cov_row_1, cov_row_2]).to_csv(header=False, index=False).encode("utf-8")
    )

    from modelroot_bench.datasets.real import load_real_dataset_configs

    configs = load_real_dataset_configs()
    cfg_subset = {
        "magic_gamma": {**configs["magic_gamma"], "expected_rows": None},
        "adult_income": {**configs["adult_income"], "expected_rows": None},
        "covertype_1v2": {**configs["covertype_1v2"], "subsample_n": 10},
    }
    cfg_path = tmp_path / "datasets.json"
    _write_temp_datasets_config(cfg_path, cfg_subset)

    payloads = {
        configs["magic_gamma"]["source_url"]: _zip_bytes("magic04.data", magic_csv),
        configs["adult_income"]["source_url"]: _zip_bytes("adult.data", adult_csv),
        configs["covertype_1v2"]["source_url"]: _zip_bytes("covtype.data.gz", cov_gz),
    }

    calls: list[str] = []

    def _mock_opener(url: str) -> _MockResponse:
        calls.append(url)
        return _MockResponse(payloads[url])

    data_dir = tmp_path / "cache"
    rc = _DOWNLOAD_MOD.main(
        ["--dataset", "all", "--data-dir", str(data_dir), "--config", str(cfg_path)],
        opener=_mock_opener,
    )
    assert rc == 0
    assert len(calls) == 3

    manifest = _DOWNLOAD_MOD.load_local_manifest(data_dir / "manifest.json")
    assert set(manifest["datasets"].keys()) == {"magic_gamma", "adult_income", "covertype_1v2"}
    assert (data_dir / "processed" / "magic_gamma.csv").is_file()
    assert (data_dir / "processed" / "adult_income.csv").is_file()
    assert (data_dir / "processed" / "covertype_1v2.csv").is_file()

    # --verify-only passes offline when untouched
    rc_verify = _DOWNLOAD_MOD.main(
        [
            "--dataset",
            "all",
            "--data-dir",
            str(data_dir),
            "--config",
            str(cfg_path),
            "--verify-only",
        ],
        opener=_mock_opener,
    )
    assert rc_verify == 0

    # Mutate processed CSV => verify-only must refuse hash mismatch
    (data_dir / "processed" / "magic_gamma.csv").write_text("tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 verification failed"):
        _DOWNLOAD_MOD.main(
            [
                "--dataset",
                "magic_gamma",
                "--data-dir",
                str(data_dir),
                "--config",
                str(cfg_path),
                "--verify-only",
            ],
            opener=_mock_opener,
        )

    # Pinned hash mismatch on fresh download also rejected cleanly without leaving partial files
    bad_cfg = {**cfg_subset["adult_income"], "sha256": "0" * 64}
    with pytest.raises(ValueError, match="SHA-256 verification failed"):
        _DOWNLOAD_MOD.prepare_dataset(
            "adult_income",
            bad_cfg,
            tmp_path / "cache_bad",
            opener=_mock_opener,
        )
    assert not (tmp_path / "cache_bad" / "raw" / "adult_income.zip").exists()
    assert not (tmp_path / "cache_bad" / "processed" / "adult_income.csv").exists()


class _StreamingMockResponse:
    def __init__(self, chunks: list[bytes], fail_after: int | None = None) -> None:
        self._chunks = chunks
        self._idx = 0
        self._fail_after = fail_after

    def read(self, n: int = -1) -> bytes:
        if self._fail_after is not None and self._idx >= self._fail_after:
            raise ConnectionError("Simulated interrupted stream")
        if self._idx >= len(self._chunks):
            return b""
        chunk = self._chunks[self._idx]
        self._idx += 1
        return chunk

    def __enter__(self) -> _StreamingMockResponse:
        return self

    def __exit__(self, *args: Any) -> None:
        return None


def test_download_data_recovery_corrupt_interrupted_preprocess_cache_and_force(
    tmp_path: Path,
) -> None:
    from modelroot_bench.datasets.real import load_real_dataset_configs

    configs = load_real_dataset_configs()
    magic_cfg = {**configs["magic_gamma"], "expected_rows": None}
    valid_zip = _zip_bytes(
        "magic04.data",
        b"10.0,5.0,2.5,0.2,0.1,1.0,2.0,3.0,4.0,50.0,g\n"
        b"20.0,8.0,3.1,0.5,0.2,2.0,3.0,4.0,5.0,70.0,h\n",
    )

    data_dir = tmp_path / "recovery_cache"

    # 1. Interrupted download: must leave neither final zip nor temp file
    def _interrupted_opener(_url: str) -> _StreamingMockResponse:
        return _StreamingMockResponse([valid_zip[:16], valid_zip[16:32]], fail_after=1)

    with pytest.raises(ConnectionError, match="interrupted stream"):
        _DOWNLOAD_MOD.prepare_dataset(
            "magic_gamma",
            magic_cfg,
            data_dir,
            opener=_interrupted_opener,
        )
    assert not (data_dir / "raw" / "magic_gamma.zip").exists()
    assert not (data_dir / "raw" / ".magic_gamma.zip.tmp").exists()

    # 2. Corrupt zip archive: must NOT cache invalid archive
    with pytest.raises(zipfile.BadZipFile):
        _DOWNLOAD_MOD.prepare_dataset(
            "magic_gamma",
            magic_cfg,
            data_dir,
            opener=lambda _u: _MockResponse(b"not-a-zip"),
        )
    assert not (data_dir / "raw" / "magic_gamma.zip").exists()
    assert not (data_dir / "processed" / "magic_gamma.csv").exists()

    # 3. Preprocessing failure (wrong row count / bad labels): must NOT promote raw zip
    bad_rows_zip = _zip_bytes("magic04.data", b"10.0,5.0,2.5,0.2,0.1,1.0,2.0,3.0,4.0,50.0,bad\n")
    with pytest.raises(ValueError, match="class labels"):
        _DOWNLOAD_MOD.prepare_dataset(
            "magic_gamma",
            magic_cfg,
            data_dir,
            opener=lambda _u: _MockResponse(bad_rows_zip),
        )
    assert not (data_dir / "raw" / "magic_gamma.zip").exists()
    assert not (data_dir / "processed" / "magic_gamma.csv").exists()

    # 4. Safe retry succeeds without --force, populates local manifest & cache
    cfg_path = tmp_path / "cfg.json"
    _write_temp_datasets_config(cfg_path, {"magic_gamma": magic_cfg})
    fetch_count = 0

    def _good_opener(_url: str) -> _MockResponse:
        nonlocal fetch_count
        fetch_count += 1
        return _MockResponse(valid_zip)

    assert (
        _DOWNLOAD_MOD.main(
            ["--dataset", "magic_gamma", "--data-dir", str(data_dir), "--config", str(cfg_path)],
            opener=_good_opener,
        )
        == 0
    )
    assert fetch_count == 1
    assert (data_dir / "raw" / "magic_gamma.zip").is_file()
    assert (data_dir / "processed" / "magic_gamma.csv").is_file()

    # 5. Subsequent run without --force uses cached archive without calling opener
    assert (
        _DOWNLOAD_MOD.main(
            ["--dataset", "magic_gamma", "--data-dir", str(data_dir), "--config", str(cfg_path)],
            opener=_good_opener,
        )
        == 0
    )
    assert fetch_count == 1

    # 6. Explicit --force re-downloads and updates archive cleanly
    updated_zip = _zip_bytes(
        "magic04.data",
        b"10.0,5.0,2.5,0.2,0.1,1.0,2.0,3.0,4.0,50.0,g\n"
        b"20.0,8.0,3.1,0.5,0.2,2.0,3.0,4.0,5.0,70.0,h\n"
        b"22.0,9.0,3.3,0.6,0.3,2.2,3.2,4.2,5.2,72.0,h\n",
    )
    assert (
        _DOWNLOAD_MOD.main(
            [
                "--dataset",
                "magic_gamma",
                "--data-dir",
                str(data_dir),
                "--config",
                str(cfg_path),
                "--force",
            ],
            opener=lambda _u: _MockResponse(updated_zip),
        )
        == 0
    )
    manifest = _DOWNLOAD_MOD.load_local_manifest(data_dir / "manifest.json")
    assert manifest["datasets"]["magic_gamma"]["rows"] == 3
