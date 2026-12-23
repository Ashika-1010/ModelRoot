"""Shared pytest fixtures for ModelRoot M27 backend tests."""

from __future__ import annotations

import csv
import random
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.db.session import (
    create_sqlite_engine,
    make_session_factory,
    run_migrations,
    sqlite_url_for_path,
)
from app.services.job_service import JobService
from app.services.result_mapper import ResultMapper
from app.services.storage import StorageService
from modelroot.schemas.common import Algorithm, PrimaryMetric, SplitMode
from modelroot.schemas.config import (
    AnalysisConfig,
    Metadata,
    ModelSpec,
    SplitConfig,
)


def _write_synthetic_binary_csv(dest: Path, *, n_rows: int = 120, seed: int = 42) -> Path:
    rng = random.Random(seed)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["f1", "f2", "f3", "cat", "target"])
        for i in range(n_rows):
            y = 1 if (i % 5 == 0) else 0
            f1 = round(rng.gauss(1.0 if y == 1 else -0.5, 0.9), 4)
            f2 = round(rng.uniform(-2.0, 2.0), 4)
            f3 = round(rng.gauss(0.0, 1.0), 4)
            cat = "a" if i % 2 == 0 else "b"
            writer.writerow([f1, f2, f3, cat, y])
    return dest


@pytest.fixture()
def db_url(tmp_path: Path) -> str:
    """Return a temporary SQLite database URL with schema migrated to head."""
    url = sqlite_url_for_path(tmp_path / "db" / "modelroot_test.db")
    run_migrations(url)
    return url


@pytest.fixture()
def engine(db_url: str) -> Iterator[Engine]:
    """Yield a WAL-configured SQLite engine and dispose it cleanly after teardown."""
    eng = create_sqlite_engine(db_url)
    try:
        yield eng
    finally:
        eng.dispose()


@pytest.fixture()
def session_factory(engine: Engine) -> sessionmaker[Session]:
    """Yield a session factory bound to *engine*."""
    return make_session_factory(engine)


@pytest.fixture()
def storage_service(tmp_path: Path) -> StorageService:
    """Yield a ``StorageService`` rooted in a temporary directory."""
    return StorageService(tmp_path / "storage")


@pytest.fixture()
def result_mapper() -> ResultMapper:
    """Return a ``ResultMapper`` instance."""
    return ResultMapper()


@pytest.fixture()
def job_service(result_mapper: ResultMapper) -> JobService:
    """Return a ``JobService`` instance."""
    return JobService(mapper=result_mapper)


@pytest.fixture()
def sample_csv_path(tmp_path: Path) -> Path:
    """Generate a compact synthetic binary classification CSV for fast M27 runs."""
    return _write_synthetic_binary_csv(tmp_path / "data" / "sample.csv", n_rows=120, seed=42)


@pytest.fixture()
def sample_config(sample_csv_path: Path) -> AnalysisConfig:
    """Return a fast, deterministic ``AnalysisConfig`` backed by *sample_csv_path*."""
    return AnalysisConfig(
        data_path=sample_csv_path,
        target="target",
        positive_class="1",
        split=SplitConfig(mode=SplitMode.single_file, test_size=0.25),
        model_spec=ModelSpec(algorithm=Algorithm.logistic_regression, params={"max_iter": 200}),
        primary_metric=PrimaryMetric.roc_auc,
        metadata=Metadata(categorical_columns=["cat"]),
        seed=42,
        budget_s=60.0,
        explain=True,
    )
