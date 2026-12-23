"""Filesystem storage security and path-traversal tests (M27)."""

from __future__ import annotations

import hashlib

import pytest
from sqlalchemy.orm import Session, sessionmaker

from app.services.storage import StorageService


@pytest.mark.security
@pytest.mark.parametrize(
    "malicious_name",
    [
        "../../etc/passwd",
        "..\\..\\Windows\\System32\\cmd.exe",
        "/abs/path/evil.csv",
        "C:\\temp\\escape.csv",
        "dir/sub/../../payload\x00.csv",
    ],
)
def test_upload_ignores_path_traversal_and_assigns_random_filename(
    storage_service: StorageService,
    session_factory: sessionmaker[Session],
    malicious_name: str,
) -> None:
    payload = b"f1,target\n0.1,0\n0.9,1\n"
    expected_sha = hashlib.sha256(payload).hexdigest()

    with session_factory() as session:
        row = storage_service.save_and_register(session, payload, malicious_name)

    resolved = storage_service.resolve_dataset_path(row)
    assert resolved.parent == storage_service.datasets_dir
    assert resolved.is_file()
    assert row.stored_filename.endswith(".csv")
    assert "/" not in row.stored_filename and "\\" not in row.stored_filename
    assert ".." not in row.stored_filename
    assert row.sha256 == expected_sha
    assert row.size_bytes == len(payload)
    assert "\x00" not in row.original_filename


@pytest.mark.security
def test_resolve_dataset_path_rejects_escaped_stored_filename(
    storage_service: StorageService,
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        row = storage_service.save_and_register(session, b"a,target\n1,0\n", "ok.csv")
        row.stored_filename = "../outside.csv"
        with pytest.raises(ValueError, match="escapes datasets directory"):
            storage_service.resolve_dataset_path(row)
