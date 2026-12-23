"""Security, rate-limit, route-table, and OpenAPI snapshot tests for M28 API."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.security.rate_limit import TokenBucketRateLimiter
from modelroot.data.loader import Limits

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_OPENAPI_PATH = _REPO_ROOT / "docs" / "openapi.json"
_EXPORT_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "export_openapi.py"


def _load_build_openapi_json() -> str:
    spec = importlib.util.spec_from_file_location("m28_export_openapi", _EXPORT_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return str(module.build_openapi_json())


@pytest.mark.security
@pytest.mark.parametrize(
    ("filename", "payload", "content_type", "expected_status", "expected_code"),
    [
        (
            "model.pkl",
            b"\x80\x04\x95evil",
            "application/octet-stream",
            415,
            "UNSUPPORTED_MEDIA_TYPE",
        ),
        ("fake.csv", b"\x80\x04\x95pickle_bytes", "text/csv", 415, "UNSUPPORTED_MEDIA_TYPE"),
        ("archive.csv", b"PK\x03\x04\x14\x00\x00\x00", "text/csv", 415, "UNSUPPORTED_MEDIA_TYPE"),
        ("nul.csv", b"f1,target\n1,\x000\n", "text/csv", 415, "NULL_BYTES"),
        ("bad_utf8.csv", b"f1,target\n1,\xff\xfe\n", "text/csv", 415, "BAD_ENCODING"),
        ("empty.csv", b"", "text/csv", 422, "NO_HEADER"),
    ],
)
def test_upload_endpoint_rejects_malicious_files(
    tmp_path: Path,
    filename: str,
    payload: bytes,
    content_type: str,
    expected_status: int,
    expected_code: str,
) -> None:
    db_url = f"sqlite:///{(tmp_path / 'sec.db').resolve().as_posix()}"
    app = create_app(
        database_url=db_url,
        storage_dir=tmp_path / "storage",
        run_db_migrations=True,
    )
    with TestClient(app) as client:
        resp = client.post(
            "/api/v1/datasets",
            files={"file": (filename, payload, content_type)},
        )
        assert resp.status_code == expected_status, resp.text
        assert resp.json()["error"]["code"] == expected_code


@pytest.mark.security
def test_upload_endpoint_enforces_byte_cap_and_ignores_traversal_name(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'cap.db').resolve().as_posix()}"
    app = create_app(
        database_url=db_url,
        storage_dir=tmp_path / "storage",
        run_db_migrations=True,
        upload_limits=Limits(max_file_bytes=256, max_rows=500, max_cols=10, min_rows=10),
    )
    with TestClient(app) as client:
        oversize = b"f1,target\n" + (b"0.1,0\n" * 100)
        too_big = client.post(
            "/api/v1/datasets",
            files={"file": ("big.csv", oversize, "text/csv")},
        )
        assert too_big.status_code == 413
        assert too_big.json()["error"]["code"] == "FILE_TOO_LARGE"

        valid = b"f1,target\n" + (b"0.1,0\n0.9,1\n" * 6)
        ok = client.post(
            "/api/v1/datasets",
            files={"file": ("../../escape/evil.csv", valid, "text/csv")},
        )
        assert ok.status_code == 201, ok.text
        assert ok.json()["original_filename"] == "evil.csv"
        stored_files = list((tmp_path / "storage" / "datasets").glob("*.csv"))
        assert len(stored_files) == 1
        assert stored_files[0].name != "evil.csv"


@pytest.mark.security
def test_rate_limit_returns_429_with_retry_after(tmp_path: Path, sample_csv_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'rl.db').resolve().as_posix()}"
    now = [0.0]
    limiter = TokenBucketRateLimiter(capacity=1.0, refill_per_second=0.25, clock=lambda: now[0])
    app = create_app(
        database_url=db_url,
        storage_dir=tmp_path / "storage",
        run_db_migrations=True,
        rate_limiter=limiter,
    )
    with TestClient(app) as client:
        payload = sample_csv_path.read_bytes()
        r1 = client.post("/api/v1/datasets", files={"file": ("a.csv", payload, "text/csv")})
        assert r1.status_code == 201
        r2 = client.post("/api/v1/datasets", files={"file": ("b.csv", payload, "text/csv")})
        assert r2.status_code == 429
        assert r2.json()["error"]["code"] == "RATE_LIMITED"
        assert "retry-after" in {k.lower() for k in r2.headers}


@pytest.mark.security
def test_no_model_upload_or_deferred_demo_routes_exist(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'routes.db').resolve().as_posix()}"
    app = create_app(
        database_url=db_url,
        storage_dir=tmp_path / "storage",
        run_db_migrations=False,
    )
    paths = set(app.openapi()["paths"].keys())
    forbidden_fragments = ("model-upload", "upload-model", "pickle", "onnx", "joblib", "/demos")
    for path in paths:
        lower = path.lower()
        assert not any(frag in lower for frag in forbidden_fragments), (
            f"Unexpected forbidden route exposed: {path}"
        )


def test_openapi_snapshot_matches_exported_schema() -> None:
    assert _OPENAPI_PATH.is_file(), f"Missing committed OpenAPI snapshot at {_OPENAPI_PATH}"
    expected = _load_build_openapi_json()
    actual = _OPENAPI_PATH.read_text(encoding="utf-8")
    assert actual == expected
