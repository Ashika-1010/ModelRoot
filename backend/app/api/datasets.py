"""Dataset upload, retrieval, and deletion endpoints (M28)."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import AnalysisRow, DatasetRow
from app.deps import AppState, enforce_rate_limit, get_app_state, get_db
from app.schemas import DatasetResponse, DeleteResponse
from app.security.upload_checks import stream_and_store_csv
from modelroot.data.errors import ContractViolation
from modelroot.data.loader import load_csv
from modelroot.data.profile import profile as build_profile
from modelroot.schemas.result import DatasetProfile

router = APIRouter(prefix="/api/v1", tags=["datasets"])


def _row_to_dataset_response(row: DatasetRow) -> DatasetResponse:
    parsed_profile: DatasetProfile | None = None
    if row.profile_json:
        parsed_profile = DatasetProfile.model_validate_json(row.profile_json)
    return DatasetResponse(
        dataset_id=row.id,
        original_filename=row.original_filename,
        sha256=row.sha256,
        size_bytes=row.size_bytes,
        n_rows=row.n_rows,
        n_cols=row.n_cols,
        profile=parsed_profile,
        created_at=row.created_at,
    )


@router.post(
    "/datasets",
    response_model=DatasetResponse,
    status_code=201,
    dependencies=[Depends(enforce_rate_limit)],
)
async def upload_dataset(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    state: AppState = Depends(get_app_state),
) -> DatasetResponse:
    """Validate, stream-store, and profile an uploaded CSV dataset."""
    stored = await stream_and_store_csv(
        file,
        state.storage,
        limits=state.upload_limits,
    )
    try:
        df = load_csv(stored.storage_path, limits=state.upload_limits)
        ds_profile = build_profile(df, column_types={})
    except ContractViolation:
        stored.storage_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        stored.storage_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=422,
            detail={
                "code": "INVALID_CSV",
                "message": f"Failed to parse uploaded CSV: {exc}",
            },
        ) from exc

    row = DatasetRow(
        id=stored.dataset_id,
        original_filename=stored.original_filename,
        stored_filename=stored.stored_filename,
        storage_path=str(stored.storage_path),
        sha256=stored.sha256,
        size_bytes=stored.size_bytes,
        n_rows=int(df.shape[0]),
        n_cols=int(df.shape[1]),
        profile_json=ds_profile.model_dump_json(),
    )
    try:
        with db.begin():
            db.add(row)
            db.flush()
    except Exception:
        stored.storage_path.unlink(missing_ok=True)
        raise

    return _row_to_dataset_response(row)


@router.get("/datasets/{dataset_id}", response_model=DatasetResponse)
def get_dataset(
    dataset_id: str,
    db: Session = Depends(get_db),
) -> DatasetResponse:
    """Fetch metadata and profile for an uploaded dataset."""
    row = db.get(DatasetRow, dataset_id)
    if row is None:
        raise HTTPException(
            status_code=404,
            detail={
                "code": "NOT_FOUND",
                "message": f"Dataset {dataset_id!r} not found.",
            },
        )
    return _row_to_dataset_response(row)


@router.delete("/datasets/{dataset_id}", response_model=DeleteResponse)
def delete_dataset(
    dataset_id: str,
    db: Session = Depends(get_db),
    state: AppState = Depends(get_app_state),
) -> DeleteResponse:
    """Delete a dataset unless it is referenced by a queued or running analysis."""
    row = db.get(DatasetRow, dataset_id)
    if row is None:
        raise HTTPException(
            status_code=404,
            detail={
                "code": "NOT_FOUND",
                "message": f"Dataset {dataset_id!r} not found.",
            },
        )

    active_id = db.scalar(
        select(AnalysisRow.id)
        .where(
            AnalysisRow.dataset_id == dataset_id,
            AnalysisRow.status.in_(("queued", "running")),
        )
        .limit(1)
    )
    if active_id is not None:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "DATASET_IN_USE",
                "message": (
                    f"Dataset {dataset_id!r} is in use by active analysis {active_id!r} "
                    "and cannot be deleted."
                ),
                "details": {"analysis_id": active_id},
            },
        )

    # Also guard datasets referenced as current_dataset_id inside active job configs.
    active_rows = db.scalars(
        select(AnalysisRow).where(AnalysisRow.status.in_(("queued", "running")))
    ).all()
    stored_path = state.storage.resolve_dataset_path(row).resolve()
    for active in active_rows:
        try:
            cfg_data = json.loads(active.config_json)
        except json.JSONDecodeError:
            continue
        raw_current = cfg_data.get("current_path")
        raw_data = cfg_data.get("data_path")
        for raw_ref in (raw_data, raw_current):
            if raw_ref and Path(str(raw_ref)).resolve() == stored_path:
                raise HTTPException(
                    status_code=409,
                    detail={
                        "code": "DATASET_IN_USE",
                        "message": (
                            f"Dataset {dataset_id!r} is in use by active analysis {active.id!r} "
                            "and cannot be deleted."
                        ),
                        "details": {"analysis_id": active.id},
                    },
                )

    deleted = state.storage.delete_dataset(db, dataset_id)
    if not deleted:
        raise HTTPException(
            status_code=404,
            detail={
                "code": "NOT_FOUND",
                "message": f"Dataset {dataset_id!r} not found.",
            },
        )
    return DeleteResponse(deleted=True, id=dataset_id)
