"""SQLAlchemy 2.0 ORM schema for ModelRoot persistence (M27).

Architectural contract:
- ``analyses.result_json`` is the single authoritative persisted representation
  of a completed/partial ``AnalysisResult``.
- Child tables (``hypotheses``, ``experiments``, ``experiment_results``,
  ``evidence``) contain minimal typed query/index columns derived from §3.2
  contracts and are replaced atomically inside the same database transaction as
  ``analyses.result_json``.
- ``datasets`` tracks uploaded CSV artifacts via server-generated random
  filenames and SHA-256 digests (never trusting user-supplied paths).
- ``reports`` stores on-demand rendered HTML/Markdown/JSON report snapshots.
"""

from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(tz=UTC)


class Base(DeclarativeBase):
    """Base declarative class for ModelRoot backend ORM models."""


class DatasetRow(Base):
    """Uploaded or registered CSV dataset stored under server-controlled naming."""

    __tablename__ = "datasets"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_filename: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    storage_path: Mapped[str] = mapped_column(Text, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    n_rows: Mapped[int | None] = mapped_column(Integer, nullable=True)
    n_cols: Mapped[int | None] = mapped_column(Integer, nullable=True)
    profile_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    analyses: Mapped[list[AnalysisRow]] = relationship(
        back_populates="dataset",
        passive_deletes=True,
    )


class AnalysisRow(Base):
    """Job state and authoritative ``AnalysisResult`` store (``result_json``)."""

    __tablename__ = "analyses"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    dataset_id: Mapped[str | None] = mapped_column(
        String(64),
        ForeignKey("datasets.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="queued", index=True)
    stage: Mapped[str | None] = mapped_column(String(64), nullable=True)
    progress: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    config_json: Mapped[str] = mapped_column(Text, nullable=False)

    # Derived query/index columns from AnalysisResult / AnalysisConfig (§3.2)
    algorithm: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    primary_metric: Mapped[str | None] = mapped_column(String(64), nullable=True)
    schema_version: Mapped[str | None] = mapped_column(String(16), nullable=True)
    rule_set_version: Mapped[str | None] = mapped_column(String(16), nullable=True)
    reproducibility_hash: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    dataset_fingerprint: Mapped[str | None] = mapped_column(String(128), nullable=True)
    split_fingerprint: Mapped[str | None] = mapped_column(String(128), nullable=True)
    underperforming: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    headline: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Authoritative serialized AnalysisResult JSON
    result_json: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Execution lifecycle & diagnostics
    error_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    worker_pid: Mapped[int | None] = mapped_column(Integer, nullable=True)
    claim_generation: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    mem_limit_note: Mapped[str | None] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, index=True
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    dataset: Mapped[DatasetRow | None] = relationship(back_populates="analyses")
    hypotheses: Mapped[list[HypothesisRow]] = relationship(
        back_populates="analysis",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    experiments: Mapped[list[ExperimentRow]] = relationship(
        back_populates="analysis",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    experiment_results: Mapped[list[ExperimentResultRow]] = relationship(
        back_populates="analysis",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    evidence_items: Mapped[list[EvidenceRow]] = relationship(
        back_populates="analysis",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )
    reports: Mapped[list[ReportRow]] = relationship(
        back_populates="analysis",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class HypothesisRow(Base):
    """Derived index table for ``HypothesisResult`` records."""

    __tablename__ = "hypotheses"
    __table_args__ = (UniqueConstraint("analysis_id", "hypothesis_id", name="uq_hyp_analysis_id"),)

    pk: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("analyses.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    hypothesis_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    subtype: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    evidence_strength: Mapped[float] = mapped_column(Float, nullable=False)
    severity: Mapped[str | None] = mapped_column(String(16), nullable=True)
    priority_rank: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    trigger_fired: Mapped[bool] = mapped_column(Boolean, nullable=False)
    rule_id: Mapped[str] = mapped_column(String(32), nullable=False)
    effect_delta: Mapped[float | None] = mapped_column(Float, nullable=True)
    explanation_source: Mapped[str | None] = mapped_column(String(32), nullable=True)

    analysis: Mapped[AnalysisRow] = relationship(back_populates="hypotheses")


class ExperimentRow(Base):
    """Derived index table linking ``ExperimentSpec`` IDs to their parent analysis/hypothesis."""

    __tablename__ = "experiments"
    __table_args__ = (UniqueConstraint("analysis_id", "spec_id", name="uq_exp_analysis_spec"),)

    pk: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("analyses.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    spec_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    hypothesis_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False)

    analysis: Mapped[AnalysisRow] = relationship(back_populates="experiments")
    result: Mapped[ExperimentResultRow | None] = relationship(
        back_populates="experiment",
        cascade="all, delete-orphan",
        passive_deletes=True,
        uselist=False,
    )


class ExperimentResultRow(Base):
    """Derived index table for ``ExperimentResult`` numeric summaries."""

    __tablename__ = "experiment_results"
    __table_args__ = (UniqueConstraint("analysis_id", "spec_id", name="uq_expres_analysis_spec"),)

    pk: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("analyses.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    experiment_pk: Mapped[int | None] = mapped_column(
        Integer,
        ForeignKey("experiments.pk", ondelete="CASCADE"),
        nullable=True,
    )
    spec_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    baseline_metric: Mapped[float] = mapped_column(Float, nullable=False)
    intervention_metric: Mapped[float] = mapped_column(Float, nullable=False)
    delta: Mapped[float] = mapped_column(Float, nullable=False)
    ci_low: Mapped[float] = mapped_column(Float, nullable=False)
    ci_high: Mapped[float] = mapped_column(Float, nullable=False)
    n_eval: Mapped[int] = mapped_column(Integer, nullable=False)
    n_valid_boot: Mapped[int] = mapped_column(Integer, nullable=False)
    consistency: Mapped[float | None] = mapped_column(Float, nullable=True)
    nb_p_value: Mapped[float | None] = mapped_column(Float, nullable=True)
    runtime_s: Mapped[float] = mapped_column(Float, nullable=False)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)

    analysis: Mapped[AnalysisRow] = relationship(back_populates="experiment_results")
    experiment: Mapped[ExperimentRow | None] = relationship(back_populates="result")


class EvidenceRow(Base):
    """Derived index table for atomic ``Evidence`` items."""

    __tablename__ = "evidence"
    __table_args__ = (UniqueConstraint("analysis_id", "evidence_id", name="uq_ev_analysis_id"),)

    pk: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("analyses.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    evidence_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    name: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    value: Mapped[float] = mapped_column(Float, nullable=False)
    ci_low: Mapped[float | None] = mapped_column(Float, nullable=True)
    ci_high: Mapped[float | None] = mapped_column(Float, nullable=True)
    n: Mapped[int | None] = mapped_column(Integer, nullable=True)
    method: Mapped[str] = mapped_column(String(64), nullable=False)
    experiment_id: Mapped[str | None] = mapped_column(String(64), nullable=True)

    analysis: Mapped[AnalysisRow] = relationship(back_populates="evidence_items")


class ReportRow(Base):
    """On-demand rendered report snapshots (HTML, Markdown, JSON) keyed by format."""

    __tablename__ = "reports"
    __table_args__ = (UniqueConstraint("analysis_id", "format", name="uq_report_analysis_fmt"),)

    pk: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    analysis_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("analyses.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    format: Mapped[str] = mapped_column(String(16), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    content_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow
    )

    analysis: Mapped[AnalysisRow] = relationship(back_populates="reports")
