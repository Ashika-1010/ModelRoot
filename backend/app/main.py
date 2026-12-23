"""FastAPI application factory, exception mapping, and middleware (M28)."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app import __version__
from app.api import analyses_router, datasets_router, health_router, meta_router
from app.db.session import (
    create_sqlite_engine,
    make_session_factory,
    run_migrations,
    sqlite_url_for_path,
)
from app.deps import AppState
from app.schemas import ErrorDetail, ErrorEnvelope
from app.security.rate_limit import TokenBucketRateLimiter
from app.security.upload_checks import UploadValidationError
from app.services.job_service import JobService
from app.services.result_mapper import ResultMapper
from app.services.storage import StorageService
from modelroot.data.errors import ContractViolation, ErrorCode
from modelroot.data.loader import Limits
from modelroot.models.registry import InvalidModelSpec

_CONTRACT_HTTP_STATUS: dict[ErrorCode, int] = {
    ErrorCode.FILE_TOO_LARGE: 413,
    ErrorCode.BAD_ENCODING: 415,
    ErrorCode.NULL_BYTES: 415,
}


def _error_response(
    status_code: int,
    code: str,
    message: str,
    *,
    details: Any | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    envelope = ErrorEnvelope(
        error=ErrorDetail(code=code, message=message, details=details),
    )
    return JSONResponse(
        status_code=status_code,
        content=envelope.model_dump(exclude_none=True),
        headers=headers,
    )


def _parse_cors_origins(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def create_app(
    *,
    database_url: str | None = None,
    storage_dir: Path | str | None = None,
    run_db_migrations: bool = True,
    upload_limits: Limits | None = None,
    rate_limiter: TokenBucketRateLimiter | None = None,
    max_concurrent_jobs: int | None = None,
    benchmark_results_path: Path | str | None = None,
    cors_origins: list[str] | None = None,
) -> FastAPI:
    """Create and configure the ModelRoot FastAPI application."""
    db_url = database_url or os.environ.get("MODELROOT_DATABASE_URL")
    if not db_url:
        db_file = os.environ.get("MODELROOT_DB_PATH", "modelroot.db")
        db_url = sqlite_url_for_path(db_file)

    root_storage = storage_dir or os.environ.get("MODELROOT_STORAGE_DIR", "storage")
    if run_db_migrations:
        run_migrations(db_url)

    engine = create_sqlite_engine(db_url)
    session_factory = make_session_factory(engine)
    storage = StorageService(root_storage)
    result_mapper = ResultMapper()
    job_service = JobService(mapper=result_mapper)

    limiter = rate_limiter or TokenBucketRateLimiter(
        capacity=float(os.environ.get("MODELROOT_RATE_LIMIT_CAPACITY", "60")),
        refill_per_second=float(os.environ.get("MODELROOT_RATE_LIMIT_REFILL", "1.0")),
    )
    eff_max_jobs = (
        int(max_concurrent_jobs)
        if max_concurrent_jobs is not None
        else int(os.environ.get("MODELROOT_MAX_CONCURRENT_JOBS", "2"))
    )
    raw_bench_path = (
        str(benchmark_results_path)
        if benchmark_results_path is not None
        else os.environ.get("MODELROOT_BENCHMARK_RESULTS_PATH")
    )
    eff_bench_path = Path(raw_bench_path) if raw_bench_path else None

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            engine.dispose()

    app = FastAPI(
        title="ModelRoot API",
        version=__version__,
        description=(
            "Thin HTTP wrapper over ModelRoot diagnostics, SQLite persistence, "
            "and hardened CSV ingestion (M28)."
        ),
        lifespan=_lifespan,
    )
    app.state.modelroot = AppState(
        engine=engine,
        session_factory=session_factory,
        storage=storage,
        job_service=job_service,
        result_mapper=result_mapper,
        rate_limiter=limiter,
        upload_limits=upload_limits or Limits(),
        max_concurrent_jobs=eff_max_jobs,
        benchmark_results_path=eff_bench_path,
    )

    origins = (
        cors_origins
        if cors_origins is not None
        else _parse_cors_origins(os.environ.get("MODELROOT_CORS_ORIGINS"))
    )
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
            allow_headers=["Content-Type", "Accept"],
        )

    @app.exception_handler(UploadValidationError)
    async def _handle_upload_error(_req: Request, exc: UploadValidationError) -> JSONResponse:
        return _error_response(
            exc.status_code,
            exc.code,
            exc.message,
            details=exc.details,
        )

    @app.exception_handler(ContractViolation)
    async def _handle_contract_violation(_req: Request, exc: ContractViolation) -> JSONResponse:
        status_code = _CONTRACT_HTTP_STATUS.get(exc.code, 422)
        return _error_response(status_code, exc.code.value, exc.message)

    @app.exception_handler(InvalidModelSpec)
    async def _handle_invalid_model_spec(_req: Request, exc: InvalidModelSpec) -> JSONResponse:
        return _error_response(422, "INVALID_MODEL_SPEC", str(exc))

    @app.exception_handler(HTTPException)
    async def _handle_http_exception(_req: Request, exc: HTTPException) -> JSONResponse:
        if isinstance(exc.detail, dict):
            code = str(exc.detail.get("code", f"HTTP_{exc.status_code}"))
            message = str(exc.detail.get("message", "Request failed."))
            details = exc.detail.get("details")
        else:
            code = f"HTTP_{exc.status_code}"
            message = str(exc.detail)
            details = None
        return _error_response(
            exc.status_code,
            code,
            message,
            details=details,
            headers=dict(exc.headers) if exc.headers else None,
        )

    @app.exception_handler(RequestValidationError)
    async def _handle_validation_error(_req: Request, exc: RequestValidationError) -> JSONResponse:
        return _error_response(
            422,
            "VALIDATION_ERROR",
            "Request validation failed.",
            details=exc.errors(),
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected(_req: Request, _exc: Exception) -> JSONResponse:
        return _error_response(
            500,
            "INTERNAL_ERROR",
            "An unexpected internal error occurred.",
        )

    app.include_router(health_router)
    app.include_router(meta_router)
    app.include_router(datasets_router)
    app.include_router(analyses_router)
    return app
