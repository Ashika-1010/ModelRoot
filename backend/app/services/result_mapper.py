"""Authoritative ``AnalysisResult`` persistence and derived child-table indexing (M27)."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from datetime import datetime
from typing import Any

from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.models import (
    AnalysisRow,
    EvidenceRow,
    ExperimentResultRow,
    ExperimentRow,
    HypothesisRow,
    ReportRow,
    utcnow,
)
from modelroot.report import render_report
from modelroot.schemas.result import AnalysisResult

_VALID_REPORT_FORMATS = frozenset({"html", "md", "json"})


class StaleClaimError(RuntimeError):
    """Raised when a worker attempts to mutate a job after losing its claim."""


class ResultMapper:
    """Persist, load, and query ``AnalysisResult`` artifacts in SQLite.

    ``analyses.result_json`` is always the authoritative representation.
    Child tables are updated inside the exact same transaction/savepoint so a
    failure while indexing child rows rolls back the authoritative write.
    """

    def save_result(
        self,
        session: Session,
        analysis_id: str,
        result: AnalysisResult,
        *,
        mem_limit_note: str | None = None,
        worker_pid: int | None = None,
        finished_at: datetime | None = None,
        expected_status: str | None = None,
        expected_claim_generation: int | None = None,
    ) -> AnalysisRow:
        """Atomically persist *result* as ``result_json`` and rebuild derived child indexes.

        When *expected_status* or *expected_claim_generation* is supplied, the
        update is guarded by ``UPDATE ... WHERE`` before touching child rows so
        stale workers cannot overwrite recovered or reassigned jobs.
        """
        tx = session.begin_nested() if session.in_transaction() else session.begin()
        with tx:
            effective_finished_at = finished_at or utcnow()
            update_values: dict[str, Any] = {
                "status": result.status,
                "stage": "completed" if result.status != "failed" else "failed",
                "progress": 1.0,
                "config_json": result.config.model_dump_json(),
                "algorithm": result.config.model_spec.algorithm.value,
                "primary_metric": result.config.primary_metric.value,
                "schema_version": result.schema_version,
                "rule_set_version": result.rule_set_version,
                "reproducibility_hash": result.reproducibility_hash,
                "dataset_fingerprint": result.dataset_fingerprint,
                "split_fingerprint": result.split_fingerprint,
                "underperforming": result.assessment.underperforming,
                "headline": result.assessment.headline,
                "result_json": result.model_dump_json(),
                "error_code": None,
                "error_message": None,
                "finished_at": effective_finished_at,
            }
            if mem_limit_note is not None:
                update_values["mem_limit_note"] = mem_limit_note
            if worker_pid is not None:
                update_values["worker_pid"] = worker_pid

            if expected_status is not None or expected_claim_generation is not None:
                stmt = update(AnalysisRow).where(AnalysisRow.id == analysis_id)
                if expected_status is not None:
                    stmt = stmt.where(AnalysisRow.status == expected_status)
                if expected_claim_generation is not None:
                    stmt = stmt.where(AnalysisRow.claim_generation == expected_claim_generation)
                res = session.execute(stmt.values(**update_values))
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
                if row.started_at is None:
                    row.started_at = result.created_at
            else:
                row = session.get(AnalysisRow, analysis_id)
                if row is None:
                    row = AnalysisRow(
                        id=analysis_id,
                        status=result.status,
                        stage="completed" if result.status != "failed" else "failed",
                        progress=1.0,
                        config_json=update_values["config_json"],
                    )
                    session.add(row)
                for field_name, field_value in update_values.items():
                    setattr(row, field_name, field_value)
                if row.started_at is None:
                    row.started_at = result.created_at

            # Replace derived child rows idempotently within the same transaction.
            session.execute(
                delete(ExperimentResultRow).where(ExperimentResultRow.analysis_id == analysis_id)
            )
            session.execute(delete(ExperimentRow).where(ExperimentRow.analysis_id == analysis_id))
            session.execute(delete(HypothesisRow).where(HypothesisRow.analysis_id == analysis_id))
            session.execute(delete(EvidenceRow).where(EvidenceRow.analysis_id == analysis_id))
            session.execute(delete(ReportRow).where(ReportRow.analysis_id == analysis_id))
            session.flush()

            self._insert_derived_children(session, analysis_id, result)
            session.flush()
            return row

    def _insert_derived_children(
        self,
        session: Session,
        analysis_id: str,
        result: AnalysisResult,
    ) -> None:
        """Populate derived index tables from *result*."""
        spec_to_hypothesis: dict[str, str] = {}
        hyp_rows: list[HypothesisRow] = []
        for hyp in result.hypotheses:
            for spec_id in hyp.experiment_ids:
                spec_to_hypothesis.setdefault(spec_id, hyp.id)
            hyp_rows.append(
                HypothesisRow(
                    analysis_id=analysis_id,
                    hypothesis_id=hyp.id,
                    type=hyp.type.value,
                    subtype=hyp.subtype,
                    status=hyp.status.value,
                    evidence_strength=hyp.evidence_strength,
                    severity=hyp.severity.value if hyp.severity is not None else None,
                    priority_rank=hyp.priority_rank,
                    trigger_fired=hyp.trigger.fired,
                    rule_id=hyp.decision.rule_id,
                    effect_delta=hyp.effect.delta if hyp.effect is not None else None,
                    explanation_source=(
                        hyp.explanation.source if hyp.explanation is not None else None
                    ),
                )
            )
        session.add_all(hyp_rows)

        exp_rows: dict[str, ExperimentRow] = {}
        for exp in result.experiments:
            if exp.spec_id in exp_rows:
                continue
            exp_row = ExperimentRow(
                analysis_id=analysis_id,
                spec_id=exp.spec_id,
                hypothesis_id=spec_to_hypothesis.get(exp.spec_id),
                status=exp.status.value,
            )
            exp_rows[exp.spec_id] = exp_row
        session.add_all(exp_rows.values())
        session.flush()

        exp_result_rows: list[ExperimentResultRow] = []
        seen_specs: set[str] = set()
        for exp in result.experiments:
            if exp.spec_id in seen_specs:
                continue
            seen_specs.add(exp.spec_id)
            exp_result_rows.append(
                ExperimentResultRow(
                    analysis_id=analysis_id,
                    experiment_pk=exp_rows[exp.spec_id].pk,
                    spec_id=exp.spec_id,
                    status=exp.status.value,
                    baseline_metric=exp.baseline_metric,
                    intervention_metric=exp.intervention_metric,
                    delta=exp.delta,
                    ci_low=exp.ci_low,
                    ci_high=exp.ci_high,
                    n_eval=exp.n_eval,
                    n_valid_boot=exp.n_valid_boot,
                    consistency=exp.consistency,
                    nb_p_value=exp.nb.p if exp.nb is not None else None,
                    runtime_s=exp.runtime_s,
                    error=exp.error,
                )
            )
        session.add_all(exp_result_rows)

        ev_rows: list[EvidenceRow] = []
        seen_ev: set[str] = set()
        for ev in result.evidence:
            if ev.id in seen_ev:
                continue
            seen_ev.add(ev.id)
            ev_rows.append(
                EvidenceRow(
                    analysis_id=analysis_id,
                    evidence_id=ev.id,
                    kind=ev.kind.value,
                    name=ev.name,
                    value=ev.value,
                    ci_low=ev.ci_low,
                    ci_high=ev.ci_high,
                    n=ev.n,
                    method=ev.method,
                    experiment_id=ev.experiment_id,
                )
            )
        session.add_all(ev_rows)

    def save(
        self,
        session: Session,
        result: AnalysisResult,
        *,
        analysis_id: str | None = None,
        mem_limit_note: str | None = None,
        worker_pid: int | None = None,
        finished_at: datetime | None = None,
    ) -> AnalysisRow:
        """Persist *result* using ``analysis_id or result.analysis_id`` (interface alias)."""
        return self.save_result(
            session,
            analysis_id or result.analysis_id,
            result,
            mem_limit_note=mem_limit_note,
            worker_pid=worker_pid,
            finished_at=finished_at,
        )

    def load_result(self, session: Session, analysis_id: str) -> AnalysisResult:
        """Load and validate the authoritative ``AnalysisResult`` from ``analyses.result_json``."""
        row = session.get(AnalysisRow, analysis_id)
        if row is None:
            raise KeyError(f"Analysis {analysis_id!r} not found")
        if row.result_json is None:
            raise ValueError(f"Analysis {analysis_id!r} has no persisted result_json")
        return AnalysisResult.model_validate_json(row.result_json)

    def load(self, session: Session, analysis_id: str) -> AnalysisResult:
        """Load authoritative ``AnalysisResult`` for *analysis_id* (interface alias)."""
        return self.load_result(session, analysis_id)

    def query_hypotheses(
        self,
        session: Session,
        analysis_id: str,
        *,
        status: str | None = None,
        hypothesis_type: str | None = None,
    ) -> Sequence[HypothesisRow]:
        """Query indexed hypothesis rows for *analysis_id*."""
        stmt = select(HypothesisRow).where(HypothesisRow.analysis_id == analysis_id)
        if status is not None:
            stmt = stmt.where(HypothesisRow.status == status)
        if hypothesis_type is not None:
            stmt = stmt.where(HypothesisRow.type == hypothesis_type)
        stmt = stmt.order_by(HypothesisRow.priority_rank.asc().nulls_last(), HypothesisRow.pk.asc())
        return session.scalars(stmt).all()

    def query_evidence(
        self,
        session: Session,
        analysis_id: str,
        *,
        name: str | None = None,
        kind: str | None = None,
    ) -> Sequence[EvidenceRow]:
        """Query indexed evidence rows for *analysis_id*."""
        stmt = select(EvidenceRow).where(EvidenceRow.analysis_id == analysis_id)
        if name is not None:
            stmt = stmt.where(EvidenceRow.name == name)
        if kind is not None:
            stmt = stmt.where(EvidenceRow.kind == kind)
        stmt = stmt.order_by(EvidenceRow.pk.asc())
        return session.scalars(stmt).all()

    def list_analyses(
        self,
        session: Session,
        *,
        status: str | None = None,
        algorithm: str | None = None,
    ) -> Sequence[AnalysisRow]:
        """Query ``analyses`` rows ordered newest first."""
        stmt = select(AnalysisRow)
        if status is not None:
            stmt = stmt.where(AnalysisRow.status == status)
        if algorithm is not None:
            stmt = stmt.where(AnalysisRow.algorithm == algorithm)
        stmt = stmt.order_by(AnalysisRow.created_at.desc(), AnalysisRow.id.asc())
        return session.scalars(stmt).all()

    def get_or_render_report(
        self,
        session: Session,
        analysis_id: str,
        fmt: str = "html",
    ) -> ReportRow:
        """Return a cached rendered report or render it on demand using M26 ``render_report``."""
        fmt_key = fmt.strip().lower()
        if fmt_key not in _VALID_REPORT_FORMATS:
            expected = sorted(_VALID_REPORT_FORMATS)
            raise ValueError(f"Unsupported report format {fmt!r}; expected one of {expected}.")

        existing = session.scalar(
            select(ReportRow).where(
                ReportRow.analysis_id == analysis_id,
                ReportRow.format == fmt_key,
            )
        )
        if existing is not None:
            return existing

        result = self.load_result(session, analysis_id)
        content = render_report(result, fmt=fmt_key)
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        report_row = ReportRow(
            analysis_id=analysis_id,
            format=fmt_key,
            content=content,
            content_sha256=digest,
        )
        try:
            tx = session.begin_nested() if session.in_transaction() else session.begin()
            with tx:
                session.add(report_row)
                session.flush()
            return report_row
        except IntegrityError:
            raced = session.scalar(
                select(ReportRow).where(
                    ReportRow.analysis_id == analysis_id,
                    ReportRow.format == fmt_key,
                )
            )
            if raced is None:
                raise
            return raced
