"""Atomic job claiming and startup stale-job recovery tests (M27)."""

from __future__ import annotations

import threading

import pytest
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import AnalysisRow, EvidenceRow, HypothesisRow
from app.services.job_service import JobService
from app.services.result_mapper import ResultMapper, StaleClaimError
from modelroot.engine.pipeline import diagnose
from modelroot.schemas.config import AnalysisConfig


def test_atomic_claim_next_prevents_double_claiming_across_threads(
    session_factory: sessionmaker[Session],
    sample_config: AnalysisConfig,
    job_service: JobService,
) -> None:
    n_jobs = 10
    enqueued_ids: set[str] = set()
    with session_factory() as session:
        for _ in range(n_jobs):
            row = job_service.enqueue(session, sample_config)
            enqueued_ids.add(row.id)

    barrier = threading.Barrier(2)
    claimed_by_worker: list[list[str]] = [[], []]
    errors: list[BaseException] = []

    def _worker_claim(idx: int) -> None:
        try:
            barrier.wait(timeout=5)
            while True:
                with session_factory() as session:
                    row = job_service.claim_next(session, worker_pid=1000 + idx)
                if row is None:
                    break
                claimed_by_worker[idx].append(row.id)
        except BaseException as exc:  # pragma: no cover - assertion failure visibility
            errors.append(exc)

    t0 = threading.Thread(target=_worker_claim, args=(0,))
    t1 = threading.Thread(target=_worker_claim, args=(1,))
    t0.start()
    t1.start()
    t0.join(timeout=15)
    t1.join(timeout=15)

    assert not errors
    all_claimed = claimed_by_worker[0] + claimed_by_worker[1]
    assert len(all_claimed) == n_jobs
    assert set(all_claimed) == enqueued_ids
    assert set(claimed_by_worker[0]).isdisjoint(set(claimed_by_worker[1]))

    with session_factory() as session:
        remaining_queued = session.query(AnalysisRow).filter_by(status="queued").count()
        running_count = session.query(AnalysisRow).filter_by(status="running").count()
        assert remaining_queued == 0
        assert running_count == n_jobs


def test_recover_stale_jobs_fails_only_running_rows(
    session_factory: sessionmaker[Session],
    sample_config: AnalysisConfig,
    job_service: JobService,
) -> None:
    with session_factory() as session:
        running_job = job_service.enqueue(session, sample_config)
        queued_job = job_service.enqueue(session, sample_config)
        running_id = running_job.id
        queued_id = queued_job.id

    with session_factory() as session:
        claimed = job_service.claim_next(session, worker_pid=4321)
        assert claimed is not None
        assert claimed.id == running_id

    with session_factory() as session:
        recovered = job_service.recover_stale_jobs(session, reason="worker restarted")
        assert recovered == [running_id]

    with session_factory() as session:
        stale_row = session.get(AnalysisRow, running_id)
        queued_row = session.get(AnalysisRow, queued_id)
        assert stale_row is not None
        assert stale_row.status == "failed"
        assert stale_row.error_code == "WORKER_RESTARTED"
        assert stale_row.error_message == "worker restarted"
        assert stale_row.finished_at is not None

        assert queued_row is not None
        assert queued_row.status == "queued"


def test_stale_worker_cannot_update_complete_or_fail_after_recovery(
    session_factory: sessionmaker[Session],
    sample_config: AnalysisConfig,
    job_service: JobService,
    result_mapper: ResultMapper,
) -> None:
    result = diagnose(sample_config)
    with session_factory() as session:
        job = job_service.enqueue(session, sample_config)
        job_id = job.id
        assert job.claim_generation == 0

    with session_factory() as session:
        claimed = job_service.claim_next(session, worker_pid=1111)
        assert claimed is not None
        old_gen = claimed.claim_generation
        assert old_gen == 1

    # Recovery invalidates the previous worker's claim generation.
    with session_factory() as session:
        recovered = job_service.recover_stale_jobs(session, reason="worker restarted")
        assert recovered == [job_id]

    with session_factory() as session:
        recovered_row = session.get(AnalysisRow, job_id)
        assert recovered_row is not None
        assert recovered_row.claim_generation == old_gen + 1

    # 1. Old worker attempts to update progress after recovery -> rejected (False).
    with session_factory() as session:
        updated = job_service.update_progress(
            session,
            job_id,
            stage="hypotheses",
            progress=0.5,
            worker_pid=1111,
            claim_generation=old_gen,
        )
        assert updated is False

    # 2. Old worker attempts to mark_failed after recovery -> raises StaleClaimError.
    with (
        session_factory() as session,
        pytest.raises(StaleClaimError),
    ):
        job_service.mark_failed(
            session,
            job_id,
            error_code="INTERNAL_ERROR",
            error_message="stale error should not win",
            worker_pid=1111,
            claim_generation=old_gen,
        )

    # 3. Old worker attempts to complete after recovery -> raises StaleClaimError.
    with (
        session_factory() as session,
        pytest.raises(StaleClaimError),
    ):
        job_service.complete_from_result(
            session,
            job_id,
            result,
            worker_pid=1111,
            claim_generation=old_gen,
        )

    # Recovered failure fields and empty result/child tables must remain untouched.
    with session_factory() as session:
        row = session.get(AnalysisRow, job_id)
        assert row is not None
        assert row.status == "failed"
        assert row.stage == "failed"
        assert row.progress == 0.0
        assert row.error_code == "WORKER_RESTARTED"
        assert row.error_message == "worker restarted"
        assert row.result_json is None
        assert session.query(HypothesisRow).filter_by(analysis_id=job_id).count() == 0
        assert session.query(EvidenceRow).filter_by(analysis_id=job_id).count() == 0
        with pytest.raises(ValueError, match="has no persisted result_json"):
            result_mapper.load_result(session, job_id)


def test_reclaimed_job_blocks_old_worker_and_allows_current_worker(
    session_factory: sessionmaker[Session],
    sample_config: AnalysisConfig,
    job_service: JobService,
    result_mapper: ResultMapper,
) -> None:
    result = diagnose(sample_config)
    with session_factory() as session:
        job = job_service.enqueue(session, sample_config)
        job_id = job.id

    with session_factory() as session:
        old_claim = job_service.claim_next(session, worker_pid=1001)
        assert old_claim is not None
        old_gen = old_claim.claim_generation
        assert old_gen == 1

    # Simulate crash recovery followed by job requeue & reclaim by a new worker.
    with session_factory() as session:
        assert job_service.recover_stale_jobs(session) == [job_id]
        row = session.get(AnalysisRow, job_id)
        assert row is not None
        row.status = "queued"
        row.stage = "queued"
        row.error_code = None
        row.error_message = None
        row.finished_at = None
        session.commit()

    with session_factory() as session:
        new_claim = job_service.claim_next(session, worker_pid=2002)
        assert new_claim is not None
        new_gen = new_claim.claim_generation
        assert new_gen > old_gen

    # Previous worker (with old_gen) still sees status=="running", yet its claim
    # generation is stale and all updates/completions/failures must be rejected.
    with session_factory() as session:
        assert (
            job_service.update_progress(
                session,
                job_id,
                stage="late_stage",
                progress=0.9,
                worker_pid=1001,
                claim_generation=old_gen,
            )
            is False
        )
    with session_factory() as session, pytest.raises(StaleClaimError):
        job_service.mark_failed(
            session,
            job_id,
            error_code="STALE_ERR",
            error_message="stale failure",
            worker_pid=1001,
            claim_generation=old_gen,
        )
    with session_factory() as session, pytest.raises(StaleClaimError):
        job_service.complete_from_result(
            session,
            job_id,
            result,
            worker_pid=1001,
            claim_generation=old_gen,
        )

    with session_factory() as session:
        in_flight = session.get(AnalysisRow, job_id)
        assert in_flight is not None
        assert in_flight.status == "running"
        assert in_flight.worker_pid == 2002
        assert in_flight.claim_generation == new_gen
        assert in_flight.result_json is None

    # Current worker updates progress and completes normally.
    with session_factory() as session:
        assert (
            job_service.update_progress(
                session,
                job_id,
                stage="hypotheses",
                progress=0.75,
                worker_pid=2002,
                claim_generation=new_gen,
            )
            is True
        )
        completed = job_service.complete_from_result(
            session,
            job_id,
            result,
            worker_pid=2002,
            claim_generation=new_gen,
        )
        assert completed.status == "completed"
        assert completed.worker_pid == 2002
        loaded = result_mapper.load_result(session, job_id)
        assert loaded.reproducibility_hash == result.reproducibility_hash
