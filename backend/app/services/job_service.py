"""DB-backed job queue lifecycle service (M27)."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from app.db.models import AnalysisRow, utcnow
from app.services.result_mapper import ResultMapper, StaleClaimError
from modelroot.schemas.config import AnalysisConfig
from modelroot.schemas.result import AnalysisResult


class JobService:
    """Manage job creation, atomic SQLite claiming, progress updates, and recovery."""

    def __init__(self, mapper: ResultMapper | None = None) -> None:
        self.mapper = mapper or ResultMapper()

    def enqueue(
        self,
        session: Session,
        config: AnalysisConfig | dict[str, Any],
        *,
        dataset_id: str | None = None,
        analysis_id: str | None = None,
    ) -> AnalysisRow:
        """Validate *config* and persist a new ``queued`` analysis job."""
        parsed = (
            config if isinstance(config, AnalysisConfig) else AnalysisConfig.model_validate(config)
        )
        job_id = analysis_id or str(uuid.uuid4())
        row = AnalysisRow(
            id=job_id,
            dataset_id=dataset_id,
            status="queued",
            stage="queued",
            progress=0.0,
            claim_generation=0,
            config_json=parsed.model_dump_json(),
            algorithm=parsed.model_spec.algorithm.value,
            primary_metric=parsed.primary_metric.value,
        )
        tx = session.begin_nested() if session.in_transaction() else session.begin()
        with tx:
            session.add(row)
            session.flush()
        return row

    def claim_next(
        self,
        session: Session,
        *,
        worker_pid: int | None = None,
        max_attempts: int = 8,
    ) -> AnalysisRow | None:
        """Atomically claim the oldest ``queued`` job via guarded ``UPDATE ... WHERE``.

        Uses compare-and-set semantics on ``(status='queued', claim_generation)``
        so concurrent workers never claim the same row and previous claims are
        superseded cleanly.
        """
        for _ in range(max_attempts):
            with session.begin():
                candidate = session.execute(
                    select(AnalysisRow.id, AnalysisRow.claim_generation)
                    .where(AnalysisRow.status == "queued")
                    .order_by(AnalysisRow.created_at.asc(), AnalysisRow.id.asc())
                    .limit(1)
                ).first()
                if candidate is None:
                    return None
                next_id, cur_gen = str(candidate[0]), int(candidate[1])

                now = utcnow()
                stmt = (
                    update(AnalysisRow)
                    .where(
                        AnalysisRow.id == next_id,
                        AnalysisRow.status == "queued",
                        AnalysisRow.claim_generation == cur_gen,
                    )
                    .values(
                        status="running",
                        stage="starting",
                        progress=0.0,
                        started_at=now,
                        worker_pid=worker_pid,
                        claim_generation=cur_gen + 1,
                    )
                )
                res = session.execute(stmt)
                if getattr(res, "rowcount", 0) == 1:
                    claimed = session.get(AnalysisRow, next_id, populate_existing=True)
                    if claimed is not None:
                        return claimed
        return None

    def update_progress(
        self,
        session: Session,
        analysis_id: str,
        *,
        stage: str,
        progress: float,
        worker_pid: int | None = None,
        claim_generation: int | None = None,
    ) -> bool:
        """Update progress for a currently ``running`` job matching *claim_generation*.

        Returns ``True`` if the row was updated, ``False`` if the claim is no
        longer active.
        """
        clamped = max(0.0, min(1.0, float(progress)))
        values: dict[str, Any] = {"stage": stage, "progress": clamped}
        if worker_pid is not None:
            values["worker_pid"] = worker_pid

        stmt = update(AnalysisRow).where(
            AnalysisRow.id == analysis_id,
            AnalysisRow.status == "running",
        )
        if claim_generation is not None:
            stmt = stmt.where(AnalysisRow.claim_generation == claim_generation)

        tx = session.begin_nested() if session.in_transaction() else session.begin()
        with tx:
            res = session.execute(stmt.values(**values))
            return getattr(res, "rowcount", 0) == 1

    def complete_from_result(
        self,
        session: Session,
        analysis_id: str,
        result: AnalysisResult,
        *,
        mem_limit_note: str | None = None,
        worker_pid: int | None = None,
        claim_generation: int | None = None,
    ) -> AnalysisRow:
        """Persist completed/partial ``AnalysisResult`` only while claim remains active."""
        return self.mapper.save_result(
            session,
            analysis_id,
            result,
            mem_limit_note=mem_limit_note,
            worker_pid=worker_pid,
            expected_status="running",
            expected_claim_generation=claim_generation,
        )

    def mark_failed(
        self,
        session: Session,
        analysis_id: str,
        *,
        error_code: str,
        error_message: str,
        mem_limit_note: str | None = None,
        worker_pid: int | None = None,
        claim_generation: int | None = None,
    ) -> AnalysisRow:
        """Transition a ``running`` job to ``failed`` if the claim is still active."""
        values: dict[str, Any] = {
            "status": "failed",
            "stage": "failed",
            "error_code": error_code,
            "error_message": error_message[:4000],
            "finished_at": utcnow(),
        }
        if mem_limit_note is not None:
            values["mem_limit_note"] = mem_limit_note
        if worker_pid is not None:
            values["worker_pid"] = worker_pid

        stmt = update(AnalysisRow).where(
            AnalysisRow.id == analysis_id,
            AnalysisRow.status == "running",
        )
        if claim_generation is not None:
            stmt = stmt.where(AnalysisRow.claim_generation == claim_generation)

        tx = session.begin_nested() if session.in_transaction() else session.begin()
        with tx:
            res = session.execute(stmt.values(**values))
            if getattr(res, "rowcount", 0) != 1:
                existing = session.get(AnalysisRow, analysis_id, populate_existing=True)
                if existing is None:
                    raise KeyError(f"Analysis {analysis_id!r} not found")
                raise StaleClaimError(
                    f"Stale claim for analysis {analysis_id!r}: "
                    f"current status={existing.status!r}, "
                    f"claim_generation={existing.claim_generation}"
                )
            row = session.get(AnalysisRow, analysis_id, populate_existing=True)
            assert row is not None
            return row

    def recover_stale_jobs(
        self,
        session: Session,
        *,
        reason: str = "worker restarted",
    ) -> list[str]:
        """Mark leftover ``running`` jobs as ``failed`` and bump ``claim_generation``.

        Incrementing ``claim_generation`` permanently revokes the previous
        worker's authority even if the job is later re-queued or reclaimed.
        """
        tx = session.begin_nested() if session.in_transaction() else session.begin()
        with tx:
            stale_ids = list(
                session.scalars(
                    select(AnalysisRow.id)
                    .where(AnalysisRow.status == "running")
                    .order_by(AnalysisRow.created_at.asc())
                ).all()
            )
            if not stale_ids:
                return []
            session.execute(
                update(AnalysisRow)
                .where(AnalysisRow.id.in_(stale_ids), AnalysisRow.status == "running")
                .values(
                    status="failed",
                    stage="failed",
                    error_code="WORKER_RESTARTED",
                    error_message=reason,
                    claim_generation=AnalysisRow.claim_generation + 1,
                    finished_at=utcnow(),
                )
            )
            return stale_ids

    def get_job(self, session: Session, analysis_id: str) -> AnalysisRow | None:
        """Fetch an ``AnalysisRow`` by ID."""
        return session.get(AnalysisRow, analysis_id)

    def list_jobs(
        self,
        session: Session,
        *,
        status: str | None = None,
    ) -> Sequence[AnalysisRow]:
        """List jobs ordered newest first."""
        stmt = select(AnalysisRow)
        if status is not None:
            stmt = stmt.where(AnalysisRow.status == status)
        stmt = stmt.order_by(AnalysisRow.created_at.desc(), AnalysisRow.id.asc())
        return session.scalars(stmt).all()
