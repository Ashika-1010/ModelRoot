"""Shared FastAPI dependencies and application state container (M28)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from fastapi import Depends, HTTPException, Request
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.security.rate_limit import TokenBucketRateLimiter, extract_client_ip
from app.services.job_service import JobService
from app.services.result_mapper import ResultMapper
from app.services.storage import StorageService
from modelroot.data.loader import Limits


@dataclass(slots=True)
class AppState:
    """Runtime services attached to ``app.state.modelroot``."""

    engine: Engine
    session_factory: sessionmaker[Session]
    storage: StorageService
    job_service: JobService
    result_mapper: ResultMapper
    rate_limiter: TokenBucketRateLimiter
    upload_limits: Limits
    max_concurrent_jobs: int
    benchmark_results_path: Path | None


def get_app_state(request: Request) -> AppState:
    """Retrieve the configured :class:`AppState` from the FastAPI app."""
    state: AppState = request.app.state.modelroot
    return state


def get_db(state: AppState = Depends(get_app_state)) -> Iterator[Session]:
    """Yield a fresh SQLAlchemy ``Session`` per HTTP request."""
    session = state.session_factory()
    try:
        yield session
    finally:
        session.close()


def enforce_rate_limit(request: Request, state: AppState = Depends(get_app_state)) -> None:
    """Apply the in-memory per-IP token bucket limiter."""
    client_ip = extract_client_ip(request)
    allowed, retry_after = state.rate_limiter.allow(client_ip)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail={
                "code": "RATE_LIMITED",
                "message": "Rate limit exceeded; please retry shortly.",
                "details": {"retry_after_s": round(retry_after, 3)},
            },
            headers={"Retry-After": str(max(1, round(retry_after)))},
        )
