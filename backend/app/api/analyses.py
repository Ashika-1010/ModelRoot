"""Analysis job creation, status, result sub-resources, explanations, and reports (M28)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import AnalysisRow, DatasetRow
from app.deps import AppState, enforce_rate_limit, get_app_state, get_db
from app.schemas import (
    AnalysisStatusResponse,
    AnalysisSummary,
    CreateAnalysisRequest,
    CreateAnalysisResponse,
    DeleteResponse,
    ExplanationRequest,
    ExplanationsResponse,
)
from modelroot.explain.template_explainer import TemplateExplainer
from modelroot.schemas.common import SplitMode
from modelroot.schemas.config import AnalysisConfig, SplitConfig
from modelroot.schemas.experiment import ExperimentResult
from modelroot.schemas.hypothesis import HypothesisResult
from modelroot.schemas.result import AnalysisResult

router = APIRouter(prefix="/api/v1", tags=["analyses"])

_FINISHED_STATUSES = frozenset({"completed", "partial"})
_REPORT_MEDIA_TYPES = {
    "html": "text/html; charset=utf-8",
    "md": "text/markdown; charset=utf-8",
    "json": "application/json",
}


def _get_analysis_row_or_404(db: Session, analysis_id: str) -> AnalysisRow:
    row = db.get(AnalysisRow, analysis_id)
    if row is None:
        raise HTTPException(
            status_code=404,
            detail={
                "code": "NOT_FOUND",
                "message": f"Analysis {analysis_id!r} not found.",
            },
        )
    return row


def _require_finished_result(db: Session, state: AppState, analysis_id: str) -> AnalysisResult:
    row = _get_analysis_row_or_404(db, analysis_id)
    if row.status not in _FINISHED_STATUSES or row.result_json is None:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "NOT_FINISHED",
                "message": (
                    f"Analysis {analysis_id!r} is not finished successfully "
                    f"(status={row.status!r})."
                ),
                "details": {"status": row.status},
            },
        )
    return state.result_mapper.load_result(db, analysis_id)


def _build_status_response(row: AnalysisRow) -> AnalysisStatusResponse:
    summary: AnalysisSummary | None = None
    if row.status in _FINISHED_STATUSES and row.result_json is not None:
        parsed = AnalysisResult.model_validate_json(row.result_json)
        summary = AnalysisSummary(
            schema_version=parsed.schema_version,
            rule_set_version=parsed.rule_set_version,
            reproducibility_hash=parsed.reproducibility_hash,
            dataset_fingerprint=parsed.dataset_fingerprint,
            split_fingerprint=parsed.split_fingerprint,
            assessment=parsed.assessment,
            n_hypotheses=len(parsed.hypotheses),
            n_experiments=len(parsed.experiments),
            n_evidence=len(parsed.evidence),
            warnings=list(parsed.warnings),
        )
    return AnalysisStatusResponse(
        analysis_id=row.id,
        dataset_id=row.dataset_id,
        status=row.status,
        stage=row.stage,
        progress=row.progress,
        algorithm=row.algorithm,
        primary_metric=row.primary_metric,
        reproducibility_hash=row.reproducibility_hash,
        underperforming=row.underperforming,
        headline=row.headline,
        error_code=row.error_code,
        error_message=row.error_message,
        mem_limit_note=row.mem_limit_note,
        created_at=row.created_at,
        started_at=row.started_at,
        finished_at=row.finished_at,
        summary=summary,
    )


@router.post(
    "/analyses",
    response_model=CreateAnalysisResponse,
    status_code=202,
    dependencies=[Depends(enforce_rate_limit)],
)
def create_analysis(
    payload: CreateAnalysisRequest,
    db: Session = Depends(get_db),
    state: AppState = Depends(get_app_state),
) -> CreateAnalysisResponse:
    """Validate dataset references, enforce concurrency cap, and enqueue a job."""
    active_count = int(
        db.scalar(
            select(func.count())
            .select_from(AnalysisRow)
            .where(AnalysisRow.status.in_(("queued", "running")))
        )
        or 0
    )
    if active_count >= state.max_concurrent_jobs:
        raise HTTPException(
            status_code=429,
            detail={
                "code": "TOO_MANY_CONCURRENT_JOBS",
                "message": (
                    f"Maximum of {state.max_concurrent_jobs} active jobs "
                    "(queued + running) reached."
                ),
                "details": {"active_jobs": active_count, "limit": state.max_concurrent_jobs},
            },
        )

    dataset_row = db.get(DatasetRow, payload.dataset_id)
    if dataset_row is None:
        raise HTTPException(
            status_code=404,
            detail={
                "code": "NOT_FOUND",
                "message": f"Dataset {payload.dataset_id!r} not found.",
            },
        )
    data_path = state.storage.resolve_dataset_path(dataset_row)
    if not data_path.is_file():
        raise HTTPException(
            status_code=404,
            detail={
                "code": "NOT_FOUND",
                "message": f"Stored dataset file for {payload.dataset_id!r} is missing.",
            },
        )

    current_path = None
    if payload.current_dataset_id is not None:
        current_row = db.get(DatasetRow, payload.current_dataset_id)
        if current_row is None:
            raise HTTPException(
                status_code=404,
                detail={
                    "code": "NOT_FOUND",
                    "message": f"Current dataset {payload.current_dataset_id!r} not found.",
                },
            )
        current_path = state.storage.resolve_dataset_path(current_row)
        if not current_path.is_file():
            raise HTTPException(
                status_code=404,
                detail={
                    "code": "NOT_FOUND",
                    "message": (
                        f"Stored dataset file for {payload.current_dataset_id!r} is missing."
                    ),
                },
            )

    config = AnalysisConfig(
        data_path=data_path,
        target=payload.target,
        positive_class=payload.positive_class,
        split=SplitConfig(mode=SplitMode.single_file, test_size=payload.test_size),
        current_path=current_path,
        model_spec=payload.model_spec,
        primary_metric=payload.primary_metric,
        metadata=payload.metadata,
        seed=payload.seed,
        budget_s=payload.budget_s,
        run_experiments=payload.run_experiments,
        rules_profile=payload.rules_profile,
        ablation=payload.ablation,
        explain=payload.explain,
    )
    row = state.job_service.enqueue(db, config, dataset_id=dataset_row.id)
    return CreateAnalysisResponse(
        analysis_id=row.id,
        status=row.status,
        dataset_id=row.dataset_id,
        created_at=row.created_at,
    )


@router.get("/analyses/{analysis_id}", response_model=AnalysisStatusResponse)
def get_analysis(
    analysis_id: str,
    db: Session = Depends(get_db),
) -> AnalysisStatusResponse:
    """Return job lifecycle metadata and compact summary (when finished)."""
    row = _get_analysis_row_or_404(db, analysis_id)
    return _build_status_response(row)


@router.delete("/analyses/{analysis_id}", response_model=DeleteResponse)
def delete_analysis(
    analysis_id: str,
    db: Session = Depends(get_db),
    state: AppState = Depends(get_app_state),
) -> DeleteResponse:
    """Delete an analysis unless it is currently queued or running."""
    row = _get_analysis_row_or_404(db, analysis_id)
    if row.status in {"queued", "running"}:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "ANALYSIS_ACTIVE",
                "message": (
                    f"Analysis {analysis_id!r} is currently {row.status!r} and cannot be deleted."
                ),
                "details": {"status": row.status},
            },
        )
    db.delete(row)
    db.commit()
    state.storage.cleanup_job_workdir(analysis_id)
    return DeleteResponse(deleted=True, id=analysis_id)


@router.get("/analyses/{analysis_id}/hypotheses", response_model=list[HypothesisResult])
def list_hypotheses(
    analysis_id: str,
    db: Session = Depends(get_db),
    state: AppState = Depends(get_app_state),
) -> list[HypothesisResult]:
    """Return ranked ``HypothesisResult`` items from authoritative ``result_json``."""
    result = _require_finished_result(db, state, analysis_id)
    return list(result.hypotheses)


@router.get("/analyses/{analysis_id}/hypotheses/{hypothesis_id}", response_model=HypothesisResult)
def get_hypothesis(
    analysis_id: str,
    hypothesis_id: str,
    db: Session = Depends(get_db),
    state: AppState = Depends(get_app_state),
) -> HypothesisResult:
    """Return one ``HypothesisResult`` by ID from authoritative ``result_json``."""
    result = _require_finished_result(db, state, analysis_id)
    for hyp in result.hypotheses:
        if hyp.id == hypothesis_id:
            return hyp
    raise HTTPException(
        status_code=404,
        detail={
            "code": "NOT_FOUND",
            "message": f"Hypothesis {hypothesis_id!r} not found in analysis {analysis_id!r}.",
        },
    )


@router.get("/analyses/{analysis_id}/experiments/{experiment_id}", response_model=ExperimentResult)
def get_experiment(
    analysis_id: str,
    experiment_id: str,
    db: Session = Depends(get_db),
    state: AppState = Depends(get_app_state),
) -> ExperimentResult:
    """Return one ``ExperimentResult`` by ``spec_id`` from authoritative ``result_json``."""
    result = _require_finished_result(db, state, analysis_id)
    for exp in result.experiments:
        if exp.spec_id == experiment_id:
            return exp
    raise HTTPException(
        status_code=404,
        detail={
            "code": "NOT_FOUND",
            "message": f"Experiment {experiment_id!r} not found in analysis {analysis_id!r}.",
        },
    )


@router.post("/analyses/{analysis_id}/explanations", response_model=ExplanationsResponse)
def generate_explanations(
    analysis_id: str,
    payload: ExplanationRequest,
    db: Session = Depends(get_db),
    state: AppState = Depends(get_app_state),
) -> ExplanationsResponse:
    """Reuse existing template explanations or generate missing ones without altering verdicts."""
    if payload.provider == "llm":
        raise HTTPException(
            status_code=422,
            detail={
                "code": "LLM_NOT_ENABLED",
                "message": "LLM explanations are not enabled until M34.",
            },
        )

    result = _require_finished_result(db, state, analysis_id)
    reused_count = sum(1 for h in result.hypotheses if h.explanation is not None)
    missing_before = len(result.hypotheses) - reused_count
    new_warnings: list[str] = []

    if missing_before == 0:
        return ExplanationsResponse(
            analysis_id=analysis_id,
            provider="template",
            generated_count=0,
            reused_count=reused_count,
            warnings=[],
            hypotheses=list(result.hypotheses),
        )

    updated_hyps = TemplateExplainer().explain_all(
        result.hypotheses,
        evidence=result.evidence,
        warnings=new_warnings,
    )
    generated_count = sum(
        1
        for before, after in zip(result.hypotheses, updated_hyps, strict=True)
        if before.explanation is None and after.explanation is not None
    )

    if generated_count > 0 or new_warnings:
        updated_result = result.model_copy(
            update={
                "hypotheses": updated_hyps,
                "warnings": [*result.warnings, *new_warnings],
            }
        )
        state.result_mapper.save_result(db, analysis_id, updated_result)

    return ExplanationsResponse(
        analysis_id=analysis_id,
        provider="template",
        generated_count=generated_count,
        reused_count=reused_count,
        warnings=new_warnings,
        hypotheses=updated_hyps,
    )


@router.get("/analyses/{analysis_id}/report")
def get_analysis_report(
    analysis_id: str,
    format: str = Query(default="html", description="Report format: html, md, or json."),
    db: Session = Depends(get_db),
    state: AppState = Depends(get_app_state),
) -> Response:
    """Render (or fetch cached) raw HTML, Markdown, or JSON report for a finished analysis."""
    fmt_key = format.strip().lower()
    if fmt_key not in _REPORT_MEDIA_TYPES:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "INVALID_FORMAT",
                "message": f"Unsupported report format {format!r}; expected html, md, or json.",
            },
        )

    _require_finished_result(db, state, analysis_id)
    report_row = state.result_mapper.get_or_render_report(db, analysis_id, fmt=fmt_key)
    return Response(
        content=report_row.content,
        media_type=_REPORT_MEDIA_TYPES[fmt_key],
    )
