"""Managed filesystem storage for uploaded datasets and worker scratch directories (M27)."""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from sqlalchemy.orm import Session

from app.db.models import DatasetRow

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


@dataclass(frozen=True, slots=True)
class StoredFile:
    """Metadata returned when a dataset is persisted to managed storage."""

    dataset_id: str
    original_filename: str
    stored_filename: str
    storage_path: Path
    sha256: str
    size_bytes: int


def _sanitize_original_filename(name: str | None) -> str:
    """Extract a display-only basename, never used to construct filesystem paths."""
    if not name:
        return "dataset.csv"
    normalized = name.replace("\\", "/")
    base = normalized.rsplit("/", maxsplit=1)[-1]
    base = _CONTROL_CHARS_RE.sub("", base).strip()
    if not base or base in {".", ".."}:
        return "dataset.csv"
    return base[:255]


class StorageService:
    """Stores datasets with random UUID filenames and path-traversal protection."""

    def __init__(self, root_dir: Path | str) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.datasets_dir = (self.root_dir / "datasets").resolve()
        self.jobs_dir = (self.root_dir / "jobs").resolve()
        self.datasets_dir.mkdir(parents=True, exist_ok=True)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)

    def _assert_within_datasets_dir(self, path: Path) -> Path:
        resolved = path.resolve()
        if resolved.parent != self.datasets_dir:
            raise ValueError(
                f"Resolved path {resolved} escapes datasets directory {self.datasets_dir}"
            )
        return resolved

    def save_bytes(
        self,
        data: bytes,
        original_filename: str,
        *,
        dataset_id: str | None = None,
    ) -> StoredFile:
        """Write raw bytes atomically under a server-generated UUID filename."""
        import io

        return self.save_stream(
            io.BytesIO(data),
            original_filename=original_filename,
            dataset_id=dataset_id,
        )

    def save_stream(
        self,
        stream: BinaryIO,
        original_filename: str,
        *,
        dataset_id: str | None = None,
        chunk_size: int = 65536,
    ) -> StoredFile:
        """Stream an upload atomically into managed storage and compute SHA-256."""
        ds_id = dataset_id or str(uuid.uuid4())
        if not _SAFE_ID_RE.match(ds_id):
            raise ValueError(f"Invalid dataset_id: {ds_id!r}")

        safe_original = _sanitize_original_filename(original_filename)
        stored_filename = f"{uuid.uuid4().hex}.csv"
        dest_path = self._assert_within_datasets_dir(self.datasets_dir / stored_filename)

        hasher = hashlib.sha256()
        total_bytes = 0
        fd, tmp_name = tempfile.mkstemp(
            prefix=".upload_",
            suffix=".tmp",
            dir=self.datasets_dir,
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as handle:
                while True:
                    chunk = stream.read(chunk_size)
                    if not chunk:
                        break
                    hasher.update(chunk)
                    total_bytes += len(chunk)
                    handle.write(chunk)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, dest_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

        return StoredFile(
            dataset_id=ds_id,
            original_filename=safe_original,
            stored_filename=stored_filename,
            storage_path=dest_path,
            sha256=hasher.hexdigest(),
            size_bytes=total_bytes,
        )

    def save_and_register(
        self,
        session: Session,
        data: bytes,
        original_filename: str,
        *,
        dataset_id: str | None = None,
        n_rows: int | None = None,
        n_cols: int | None = None,
        profile_json: str | None = None,
    ) -> DatasetRow:
        """Persist bytes to disk and insert a corresponding ``DatasetRow``."""
        stored = self.save_bytes(data, original_filename, dataset_id=dataset_id)
        row = DatasetRow(
            id=stored.dataset_id,
            original_filename=stored.original_filename,
            stored_filename=stored.stored_filename,
            storage_path=str(stored.storage_path),
            sha256=stored.sha256,
            size_bytes=stored.size_bytes,
            n_rows=n_rows,
            n_cols=n_cols,
            profile_json=profile_json,
        )
        try:
            tx = session.begin_nested() if session.in_transaction() else session.begin()
            with tx:
                session.add(row)
                session.flush()
        except Exception:
            stored.storage_path.unlink(missing_ok=True)
            raise
        return row

    def resolve_dataset_path(self, row: DatasetRow) -> Path:
        """Resolve a persisted dataset path and verify it stays in ``datasets_dir``."""
        candidate = self.datasets_dir / row.stored_filename
        return self._assert_within_datasets_dir(candidate)

    def delete_dataset(self, session: Session, dataset_id: str) -> bool:
        """Delete the ``DatasetRow`` and its backing file if present."""
        tx = session.begin_nested() if session.in_transaction() else session.begin()
        stored_path: Path | None = None
        with tx:
            row = session.get(DatasetRow, dataset_id)
            if row is None:
                return False
            stored_path = self.resolve_dataset_path(row)
            session.delete(row)
            session.flush()
        if stored_path is not None:
            stored_path.unlink(missing_ok=True)
        return True

    def create_job_workdir(self, analysis_id: str) -> Path:
        """Create and return an isolated scratch directory for one job execution."""
        if not _SAFE_ID_RE.match(analysis_id):
            raise ValueError(f"Invalid analysis_id: {analysis_id!r}")
        workdir = (self.jobs_dir / analysis_id).resolve()
        if workdir.parent != self.jobs_dir:
            raise ValueError(f"Job workdir escapes jobs_dir: {workdir}")
        workdir.mkdir(parents=True, exist_ok=True)
        return workdir

    def cleanup_job_workdir(self, analysis_id: str) -> None:
        """Remove a job scratch directory if it exists."""
        if not _SAFE_ID_RE.match(analysis_id):
            raise ValueError(f"Invalid analysis_id: {analysis_id!r}")
        workdir = (self.jobs_dir / analysis_id).resolve()
        if workdir.parent == self.jobs_dir and workdir.exists():
            shutil.rmtree(workdir, ignore_errors=True)
