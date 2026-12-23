"""Hardened streaming CSV upload validation and content sniffing (M28)."""

from __future__ import annotations

import codecs
import tempfile
from pathlib import Path
from typing import Any, BinaryIO, cast

from starlette.datastructures import UploadFile

from app.services.storage import StorageService, StoredFile, _sanitize_original_filename
from modelroot.data.errors import ErrorCode
from modelroot.data.loader import Limits

_DISALLOWED_CONTENT_TYPES = frozenset(
    {
        "application/x-python-serialize",
        "application/zip",
        "application/x-zip-compressed",
        "application/pdf",
        "application/x-msdownload",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    }
)
_DISALLOWED_CT_PREFIXES = ("image/", "audio/", "video/")
_ZIP_SIGNATURES = (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")


class UploadValidationError(Exception):
    """Structured HTTP validation failure raised before/during CSV ingestion."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.status_code = status_code
        self.code = code
        self.message = message
        self.details = details
        super().__init__(f"[{code}] {message}")


def validate_csv_upload_metadata(
    filename: str | None,
    content_type: str | None = None,
) -> str:
    """Validate upload extension and media type, returning display-only basename."""
    safe_name = _sanitize_original_filename(filename)
    if not filename or Path(safe_name).suffix.lower() != ".csv":
        raise UploadValidationError(
            415,
            "UNSUPPORTED_MEDIA_TYPE",
            "Only .csv file uploads are accepted.",
            details={"filename": safe_name},
        )

    if content_type:
        media_type = content_type.split(";", maxsplit=1)[0].strip().lower()
        if media_type in _DISALLOWED_CONTENT_TYPES or media_type.startswith(
            _DISALLOWED_CT_PREFIXES
        ):
            raise UploadValidationError(
                415,
                "UNSUPPORTED_MEDIA_TYPE",
                f"Unsupported media type {media_type!r}; expected text/csv.",
                details={"content_type": media_type},
            )
    return safe_name


def _sniff_prefix(first_chunk: bytes) -> None:
    """Reject known binary payloads (pickle, zip) before buffering or writing."""
    if first_chunk.startswith(b"\x80"):
        raise UploadValidationError(
            415,
            "UNSUPPORTED_MEDIA_TYPE",
            "Binary pickle payloads are not accepted.",
        )
    if any(first_chunk.startswith(sig) for sig in _ZIP_SIGNATURES):
        raise UploadValidationError(
            415,
            "UNSUPPORTED_MEDIA_TYPE",
            "ZIP/compressed archive payloads are not accepted.",
        )


class _IncrementalCsvValidator:
    """Shared streaming validator enforcing byte cap, magic sniff, NUL, and UTF-8."""

    def __init__(self, max_file_bytes: int) -> None:
        self.max_file_bytes = max_file_bytes
        self.decoder = codecs.getincrementaldecoder("utf-8-sig")(errors="strict")
        self.total_bytes = 0
        self.saw_first = False

    def feed(self, chunk: bytes) -> None:
        self.total_bytes += len(chunk)
        if self.total_bytes > self.max_file_bytes:
            raise UploadValidationError(
                413,
                ErrorCode.FILE_TOO_LARGE.value,
                f"Upload exceeds limit of {self.max_file_bytes:,} bytes.",
                details={"max_file_bytes": self.max_file_bytes},
            )

        if not self.saw_first:
            self.saw_first = True
            _sniff_prefix(chunk)

        if b"\x00" in chunk:
            raise UploadValidationError(
                415,
                ErrorCode.NULL_BYTES.value,
                "File contains null bytes; binary files are not accepted.",
            )

        try:
            self.decoder.decode(chunk, final=False)
        except UnicodeDecodeError as exc:
            raise UploadValidationError(
                415,
                ErrorCode.BAD_ENCODING.value,
                "File is not valid UTF-8 or UTF-8-BOM.",
            ) from exc

    def finalize(self) -> None:
        try:
            self.decoder.decode(b"", final=True)
        except UnicodeDecodeError as exc:
            raise UploadValidationError(
                415,
                ErrorCode.BAD_ENCODING.value,
                "File contains incomplete UTF-8 sequences.",
            ) from exc

        if self.total_bytes == 0:
            raise UploadValidationError(
                422,
                ErrorCode.NO_HEADER.value,
                "Uploaded CSV file is empty.",
            )


def validate_csv_stream(
    stream: BinaryIO,
    *,
    limits: Limits | None = None,
    chunk_size: int = 65536,
) -> int:
    """Validate a binary CSV stream incrementally without buffering all bytes."""
    eff_limits = limits or Limits()
    validator = _IncrementalCsvValidator(eff_limits.max_file_bytes)
    while True:
        chunk = stream.read(chunk_size)
        if not chunk:
            break
        validator.feed(chunk)
    validator.finalize()
    return validator.total_bytes


async def stream_and_store_csv(
    upload_file: UploadFile,
    storage: StorageService,
    *,
    limits: Limits | None = None,
    chunk_size: int = 65536,
) -> StoredFile:
    """Validate an uploaded CSV incrementally while streaming and store via *storage*."""
    eff_limits = limits or Limits()
    safe_name = validate_csv_upload_metadata(upload_file.filename, upload_file.content_type)
    validator = _IncrementalCsvValidator(eff_limits.max_file_bytes)

    with tempfile.SpooledTemporaryFile(max_size=1024 * 1024, mode="w+b") as spool:
        while True:
            chunk = await upload_file.read(chunk_size)
            if not chunk:
                break
            validator.feed(chunk)
            spool.write(chunk)
        validator.finalize()
        spool.seek(0)
        return storage.save_stream(
            cast(BinaryIO, spool),
            original_filename=safe_name,
            chunk_size=chunk_size,
        )
