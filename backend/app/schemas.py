"""HTTP request/response schemas for the ModelRoot FastAPI wrapper (M28).

Core §3.2 contracts (``DatasetProfile``, ``HypothesisResult``, ``ExperimentResult``,
``ModelSpec``, ``SplitConfig``, ``Metadata``, ``AblationConfig``) are reused directly.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from modelroot.schemas.common import PrimaryMetric, RulesProfile
from modelroot.schemas.config import AblationConfig, Metadata, ModelSpec
from modelroot.schemas.hypothesis import HypothesisResult
from modelroot.schemas.result import AssessmentResult, DatasetProfile

# ---------------------------------------------------------------------------
# Error envelope
# ---------------------------------------------------------------------------


class ErrorDetail(BaseModel):
    """Structured error payload inside ``ErrorEnvelope``."""

    model_config = ConfigDict(extra="forbid")

    code: str
    message: str
    details: Any | None = None


class ErrorEnvelope(BaseModel):
    """Uniform JSON error body returned by all HTTP error responses."""

    model_config = ConfigDict(extra="forbid")

    error: ErrorDetail


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


class HealthResponse(BaseModel):
    """Response body for ``GET /health``."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"]
    database: Literal["ok"]
    version: str


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


class DatasetResponse(BaseModel):
    """Metadata and optional profile for an uploaded CSV dataset."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    original_filename: str
    sha256: str
    size_bytes: int
    n_rows: int | None = None
    n_cols: int | None = None
    profile: DatasetProfile | None = None
    created_at: datetime


class DeleteResponse(BaseModel):
    """Confirmation body for DELETE operations."""

    model_config = ConfigDict(extra="forbid")

    deleted: bool
    id: str


# ---------------------------------------------------------------------------
# Analyses / Jobs
# ---------------------------------------------------------------------------


class CreateAnalysisRequest(BaseModel):
    """Request body for ``POST /api/v1/analyses``.

    Accepts opaque server-issued ``dataset_id`` values only; raw filesystem paths
    are intentionally excluded.
    """

    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(..., min_length=1, max_length=128)
    current_dataset_id: str | None = Field(default=None, min_length=1, max_length=128)
    target: str = Field(..., min_length=1)
    positive_class: str = Field(..., min_length=1)
    test_size: float = Field(default=0.2, gt=0.0, lt=1.0)
    model_spec: ModelSpec
    primary_metric: PrimaryMetric = PrimaryMetric.macro_f1
    metadata: Metadata = Field(default_factory=Metadata)
    seed: int = Field(default=0, ge=0)
    budget_s: float = Field(default=300.0, gt=0.0)
    run_experiments: bool = True
    rules_profile: RulesProfile = RulesProfile.full
    ablation: AblationConfig = Field(default_factory=AblationConfig)
    explain: bool = True


class AnalysisSummary(BaseModel):
    """Compact summary extracted from a completed/partial ``AnalysisResult``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str
    rule_set_version: str
    reproducibility_hash: str
    dataset_fingerprint: str
    split_fingerprint: str
    assessment: AssessmentResult
    n_hypotheses: int
    n_experiments: int
    n_evidence: int
    warnings: list[str] = Field(default_factory=list)


class AnalysisStatusResponse(BaseModel):
    """Job status, progress, errors, and optional compact summary."""

    model_config = ConfigDict(extra="forbid")

    analysis_id: str
    dataset_id: str | None = None
    status: str
    stage: str | None = None
    progress: float
    algorithm: str | None = None
    primary_metric: str | None = None
    reproducibility_hash: str | None = None
    underperforming: bool | None = None
    headline: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    mem_limit_note: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    summary: AnalysisSummary | None = None


class CreateAnalysisResponse(BaseModel):
    """Response body for ``POST /api/v1/analyses`` (HTTP 202)."""

    model_config = ConfigDict(extra="forbid")

    analysis_id: str
    status: str
    dataset_id: str | None = None
    created_at: datetime


class ExplanationRequest(BaseModel):
    """Request body for ``POST /api/v1/analyses/{id}/explanations``."""

    model_config = ConfigDict(extra="forbid")

    provider: Literal["template", "llm"] = "template"


class ExplanationsResponse(BaseModel):
    """Response body for ``POST /api/v1/analyses/{id}/explanations``."""

    model_config = ConfigDict(extra="forbid")

    analysis_id: str
    provider: Literal["template"]
    generated_count: int
    reused_count: int
    warnings: list[str] = Field(default_factory=list)
    hypotheses: list[HypothesisResult]


# ---------------------------------------------------------------------------
# Metadata & Benchmark
# ---------------------------------------------------------------------------


class ModelSpecCatalogItem(BaseModel):
    """Single model specification entry exposed by ``GET /api/v1/model-specs``."""

    model_config = ConfigDict(extra="forbid")

    algorithm: str
    defaults: dict[str, Any]
    param_schema: dict[str, dict[str, Any]]


class MethodologyResponse(BaseModel):
    """Rules registry snapshot exposed by ``GET /api/v1/methodology``."""

    model_config = ConfigDict(extra="forbid")

    rule_set_version: str
    rules: dict[str, dict[str, Any]]


class BenchmarkResultsResponse(BaseModel):
    """Benchmark results response with explicit empty state when unavailable."""

    model_config = ConfigDict(extra="forbid")

    available: bool
    source: str | None = None
    results: dict[str, Any] | None = None
