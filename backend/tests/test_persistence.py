"""Persistence, schema migration, round-trip, transaction, and report tests (M27)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy import inspect, text
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import (
    AnalysisRow,
    EvidenceRow,
    ExperimentResultRow,
    ExperimentRow,
    HypothesisRow,
    ReportRow,
)
from app.services.job_service import JobService
from app.services.result_mapper import ResultMapper
from app.services.storage import StorageService
from modelroot.engine.pipeline import diagnose
from modelroot.schemas.config import AnalysisConfig
from modelroot.schemas.result import AnalysisResult


def test_migrations_create_expected_tables_and_pragmas(
    session_factory: sessionmaker[Session],
) -> None:
    with session_factory() as session:
        bind = session.get_bind()
        tables = set(inspect(bind).get_table_names())
        expected = {
            "datasets",
            "analyses",
            "hypotheses",
            "experiments",
            "experiment_results",
            "evidence",
            "reports",
            "alembic_version",
        }
        assert expected.issubset(tables)

        fk_on = session.execute(text("PRAGMA foreign_keys")).scalar()
        journal_mode = session.execute(text("PRAGMA journal_mode")).scalar()
        assert fk_on == 1
        assert str(journal_mode).lower() == "wal"


def test_analysis_result_roundtrip_and_derived_indexes(
    session_factory: sessionmaker[Session],
    sample_config: AnalysisConfig,
    result_mapper: ResultMapper,
    job_service: JobService,
) -> None:
    result = diagnose(sample_config)
    with session_factory() as session:
        job = job_service.enqueue(session, sample_config)
        result_mapper.save(session, result, analysis_id=job.id)

    with session_factory() as session:
        loaded = result_mapper.load_result(session, job.id)
        assert loaded.model_dump() == result.model_dump()
        assert result_mapper.load(session, job.id).model_dump() == result.model_dump()
        assert loaded.reproducibility_hash == result.reproducibility_hash

        row = session.get(AnalysisRow, job.id)
        assert row is not None
        assert row.status == result.status
        assert row.algorithm == sample_config.model_spec.algorithm.value
        assert row.primary_metric == sample_config.primary_metric.value
        assert row.reproducibility_hash == result.reproducibility_hash
        assert row.underperforming == result.assessment.underperforming

        hyps = result_mapper.query_hypotheses(session, job.id)
        assert len(hyps) == len(result.hypotheses)
        assert {h.hypothesis_id for h in hyps} == {h.id for h in result.hypotheses}

        evs = result_mapper.query_evidence(session, job.id)
        assert len(evs) == len({e.id for e in result.evidence})

        exp_rows = session.query(ExperimentRow).filter_by(analysis_id=job.id).all()
        exp_res_rows = session.query(ExperimentResultRow).filter_by(analysis_id=job.id).all()
        assert len(exp_rows) == len({e.spec_id for e in result.experiments})
        assert len(exp_res_rows) == len({e.spec_id for e in result.experiments})


def test_backward_compatible_load_without_explanations(
    session_factory: sessionmaker[Session],
    sample_config: AnalysisConfig,
    result_mapper: ResultMapper,
    job_service: JobService,
) -> None:
    result = diagnose(sample_config)
    legacy_payload = result.model_dump(mode="json")
    for hyp in legacy_payload["hypotheses"]:
        hyp.pop("explanation", None)
    legacy_payload["evidence"] = []

    with session_factory() as session:
        job = job_service.enqueue(session, sample_config)
        row = session.get(AnalysisRow, job.id)
        assert row is not None
        row.status = "completed"
        row.result_json = json.dumps(legacy_payload)
        session.commit()

    with session_factory() as session:
        loaded = result_mapper.load_result(session, job.id)
        assert isinstance(loaded, AnalysisResult)
        assert all(h.explanation is None for h in loaded.hypotheses)
        assert loaded.reproducibility_hash == result.reproducibility_hash


def test_failed_child_insert_rolls_back_authoritative_save(
    session_factory: sessionmaker[Session],
    sample_config: AnalysisConfig,
    result_mapper: ResultMapper,
    job_service: JobService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = diagnose(sample_config)
    with session_factory() as session:
        job = job_service.enqueue(session, sample_config)
        analysis_id = job.id

    def _boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("Simulated child index failure")

    monkeypatch.setattr(result_mapper, "_insert_derived_children", _boom)

    with (
        session_factory() as session,
        pytest.raises(RuntimeError, match="Simulated child index failure"),
    ):
        result_mapper.save_result(session, analysis_id, result)

    with session_factory() as session:
        row = session.get(AnalysisRow, analysis_id)
        assert row is not None
        assert row.status == "queued"
        assert row.result_json is None
        assert row.reproducibility_hash is None
        assert session.query(HypothesisRow).filter_by(analysis_id=analysis_id).count() == 0
        assert session.query(ExperimentRow).filter_by(analysis_id=analysis_id).count() == 0
        assert session.query(EvidenceRow).filter_by(analysis_id=analysis_id).count() == 0


def test_reports_table_on_demand_render_and_cascades(
    session_factory: sessionmaker[Session],
    sample_config: AnalysisConfig,
    sample_csv_path: Path,
    storage_service: StorageService,
    result_mapper: ResultMapper,
    job_service: JobService,
) -> None:
    result = diagnose(sample_config)
    with session_factory() as session:
        ds = storage_service.save_and_register(
            session,
            sample_csv_path.read_bytes(),
            "sample.csv",
        )
        job = job_service.enqueue(session, sample_config, dataset_id=ds.id)
        result_mapper.save_result(session, job.id, result)

    with session_factory() as session:
        html_rep = result_mapper.get_or_render_report(session, job.id, "html")
        md_rep = result_mapper.get_or_render_report(session, job.id, "md")
        json_rep = result_mapper.get_or_render_report(session, job.id, "json")
        cached_html = result_mapper.get_or_render_report(session, job.id, "html")

        assert html_rep.pk == cached_html.pk
        assert "<html" in html_rep.content.lower()
        assert "#" in md_rep.content
        parsed_json = json.loads(json_rep.content)
        assert parsed_json["analysis_id"] == result.analysis_id
        assert session.query(ReportRow).filter_by(analysis_id=job.id).count() == 3

        with pytest.raises(ValueError, match="Unsupported report format"):
            result_mapper.get_or_render_report(session, job.id, "pdf")

    # Deleting dataset sets analyses.dataset_id to NULL rather than deleting analysis.
    with session_factory() as session:
        assert storage_service.delete_dataset(session, ds.id) is True

    with session_factory() as session:
        row = session.get(AnalysisRow, job.id)
        assert row is not None
        assert row.dataset_id is None
        session.delete(row)
        session.commit()

    with session_factory() as session:
        assert session.query(HypothesisRow).filter_by(analysis_id=job.id).count() == 0
        assert session.query(ReportRow).filter_by(analysis_id=job.id).count() == 0
