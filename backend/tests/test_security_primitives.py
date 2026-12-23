"""Unit security tests for streaming upload validation and token-bucket rate limiting (M28)."""

from __future__ import annotations

import io

import pytest

from app.security.rate_limit import TokenBucketRateLimiter
from app.security.upload_checks import (
    UploadValidationError,
    validate_csv_stream,
    validate_csv_upload_metadata,
)
from modelroot.data.errors import ErrorCode
from modelroot.data.loader import Limits


@pytest.mark.security
@pytest.mark.parametrize(
    "bad_name",
    ["model.pkl", "archive.zip", "notes.txt", "no_extension", "../../evil.pkl"],
)
def test_validate_csv_upload_metadata_rejects_non_csv_extensions(bad_name: str) -> None:
    with pytest.raises(UploadValidationError) as exc_info:
        validate_csv_upload_metadata(bad_name, "text/csv")
    assert exc_info.value.status_code == 415


@pytest.mark.security
def test_validate_csv_upload_metadata_rejects_binary_content_types() -> None:
    with pytest.raises(UploadValidationError) as exc_info:
        validate_csv_upload_metadata("data.csv", "application/x-python-serialize")
    assert exc_info.value.status_code == 415


@pytest.mark.security
@pytest.mark.parametrize(
    ("payload", "expected_status", "expected_code"),
    [
        (b"\x80\x04\x95abc,1\n0,1\n", 415, "UNSUPPORTED_MEDIA_TYPE"),
        (b"PK\x03\x04\x14\x00\x00\x00", 415, "UNSUPPORTED_MEDIA_TYPE"),
        (b"a,b\n1,\x002\n", 415, ErrorCode.NULL_BYTES.value),
        (b"a,b\n1,\xff\xfe\n", 415, ErrorCode.BAD_ENCODING.value),
        (b"", 422, ErrorCode.NO_HEADER.value),
    ],
)
def test_sniff_and_spool_rejects_malicious_payloads(
    payload: bytes,
    expected_status: int,
    expected_code: str,
) -> None:
    with pytest.raises(UploadValidationError) as exc_info:
        validate_csv_stream(io.BytesIO(payload))
    assert exc_info.value.status_code == expected_status
    assert exc_info.value.code == expected_code


@pytest.mark.security
def test_sniff_and_spool_enforces_streaming_byte_cap() -> None:
    limits = Limits(max_file_bytes=64)
    oversize = b"a,b\n" + (b"1,2\n" * 30)
    with pytest.raises(UploadValidationError) as exc_info:
        validate_csv_stream(io.BytesIO(oversize), limits=limits, chunk_size=16)
    assert exc_info.value.status_code == 413
    assert exc_info.value.code == ErrorCode.FILE_TOO_LARGE.value


@pytest.mark.security
def test_token_bucket_rate_limiter_refill_and_isolation() -> None:
    now = [100.0]
    limiter = TokenBucketRateLimiter(capacity=2.0, refill_per_second=0.5, clock=lambda: now[0])

    assert limiter.allow("10.0.0.1") == (True, 0.0)
    assert limiter.allow("10.0.0.1") == (True, 0.0)
    allowed, retry_after = limiter.allow("10.0.0.1")
    assert allowed is False
    assert retry_after == pytest.approx(2.0)

    # Different IP remains independent.
    assert limiter.allow("10.0.0.2") == (True, 0.0)

    # Advancing clock refills tokens deterministically.
    now[0] += 2.0
    assert limiter.allow("10.0.0.1") == (True, 0.0)
