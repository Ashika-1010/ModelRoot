"""Initial ModelRoot M27 SQLite schema.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-22
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa

from alembic import op

revision: str = "0001_initial_schema"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "datasets",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("original_filename", sa.String(length=255), nullable=False),
        sa.Column("stored_filename", sa.String(length=255), nullable=False),
        sa.Column("storage_path", sa.Text(), nullable=False),
        sa.Column("sha256", sa.String(length=64), nullable=False),
        sa.Column("size_bytes", sa.Integer(), nullable=False),
        sa.Column("n_rows", sa.Integer(), nullable=True),
        sa.Column("n_cols", sa.Integer(), nullable=True),
        sa.Column("profile_json", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("stored_filename"),
    )
    op.create_index("ix_datasets_sha256", "datasets", ["sha256"], unique=False)

    op.create_table(
        "analyses",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("dataset_id", sa.String(length=64), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("stage", sa.String(length=64), nullable=True),
        sa.Column("progress", sa.Float(), nullable=False),
        sa.Column("config_json", sa.Text(), nullable=False),
        sa.Column("algorithm", sa.String(length=64), nullable=True),
        sa.Column("primary_metric", sa.String(length=64), nullable=True),
        sa.Column("schema_version", sa.String(length=16), nullable=True),
        sa.Column("rule_set_version", sa.String(length=16), nullable=True),
        sa.Column("reproducibility_hash", sa.String(length=128), nullable=True),
        sa.Column("dataset_fingerprint", sa.String(length=128), nullable=True),
        sa.Column("split_fingerprint", sa.String(length=128), nullable=True),
        sa.Column("underperforming", sa.Boolean(), nullable=True),
        sa.Column("headline", sa.Text(), nullable=True),
        sa.Column("result_json", sa.Text(), nullable=True),
        sa.Column("error_code", sa.String(length=64), nullable=True),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("worker_pid", sa.Integer(), nullable=True),
        sa.Column(
            "claim_generation",
            sa.Integer(),
            nullable=False,
            server_default="0",
        ),
        sa.Column("mem_limit_note", sa.String(length=128), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(["dataset_id"], ["datasets.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_analyses_algorithm", "analyses", ["algorithm"], unique=False)
    op.create_index("ix_analyses_created_at", "analyses", ["created_at"], unique=False)
    op.create_index("ix_analyses_dataset_id", "analyses", ["dataset_id"], unique=False)
    op.create_index(
        "ix_analyses_reproducibility_hash", "analyses", ["reproducibility_hash"], unique=False
    )
    op.create_index("ix_analyses_status", "analyses", ["status"], unique=False)

    op.create_table(
        "hypotheses",
        sa.Column("pk", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("analysis_id", sa.String(length=64), nullable=False),
        sa.Column("hypothesis_id", sa.String(length=64), nullable=False),
        sa.Column("type", sa.String(length=32), nullable=False),
        sa.Column("subtype", sa.String(length=64), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("evidence_strength", sa.Float(), nullable=False),
        sa.Column("severity", sa.String(length=16), nullable=True),
        sa.Column("priority_rank", sa.Integer(), nullable=True),
        sa.Column("trigger_fired", sa.Boolean(), nullable=False),
        sa.Column("rule_id", sa.String(length=32), nullable=False),
        sa.Column("effect_delta", sa.Float(), nullable=True),
        sa.Column("explanation_source", sa.String(length=32), nullable=True),
        sa.ForeignKeyConstraint(["analysis_id"], ["analyses.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("pk"),
        sa.UniqueConstraint("analysis_id", "hypothesis_id", name="uq_hyp_analysis_id"),
    )
    op.create_index("ix_hypotheses_analysis_id", "hypotheses", ["analysis_id"], unique=False)
    op.create_index("ix_hypotheses_hypothesis_id", "hypotheses", ["hypothesis_id"], unique=False)
    op.create_index("ix_hypotheses_priority_rank", "hypotheses", ["priority_rank"], unique=False)
    op.create_index("ix_hypotheses_status", "hypotheses", ["status"], unique=False)
    op.create_index("ix_hypotheses_type", "hypotheses", ["type"], unique=False)

    op.create_table(
        "experiments",
        sa.Column("pk", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("analysis_id", sa.String(length=64), nullable=False),
        sa.Column("spec_id", sa.String(length=64), nullable=False),
        sa.Column("hypothesis_id", sa.String(length=64), nullable=True),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.ForeignKeyConstraint(["analysis_id"], ["analyses.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("pk"),
        sa.UniqueConstraint("analysis_id", "spec_id", name="uq_exp_analysis_spec"),
    )
    op.create_index("ix_experiments_analysis_id", "experiments", ["analysis_id"], unique=False)
    op.create_index("ix_experiments_hypothesis_id", "experiments", ["hypothesis_id"], unique=False)
    op.create_index("ix_experiments_spec_id", "experiments", ["spec_id"], unique=False)

    op.create_table(
        "experiment_results",
        sa.Column("pk", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("analysis_id", sa.String(length=64), nullable=False),
        sa.Column("experiment_pk", sa.Integer(), nullable=True),
        sa.Column("spec_id", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("baseline_metric", sa.Float(), nullable=False),
        sa.Column("intervention_metric", sa.Float(), nullable=False),
        sa.Column("delta", sa.Float(), nullable=False),
        sa.Column("ci_low", sa.Float(), nullable=False),
        sa.Column("ci_high", sa.Float(), nullable=False),
        sa.Column("n_eval", sa.Integer(), nullable=False),
        sa.Column("n_valid_boot", sa.Integer(), nullable=False),
        sa.Column("consistency", sa.Float(), nullable=True),
        sa.Column("nb_p_value", sa.Float(), nullable=True),
        sa.Column("runtime_s", sa.Float(), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.ForeignKeyConstraint(["analysis_id"], ["analyses.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["experiment_pk"], ["experiments.pk"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("pk"),
        sa.UniqueConstraint("analysis_id", "spec_id", name="uq_expres_analysis_spec"),
    )
    op.create_index(
        "ix_experiment_results_analysis_id", "experiment_results", ["analysis_id"], unique=False
    )
    op.create_index(
        "ix_experiment_results_spec_id", "experiment_results", ["spec_id"], unique=False
    )

    op.create_table(
        "evidence",
        sa.Column("pk", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("analysis_id", sa.String(length=64), nullable=False),
        sa.Column("evidence_id", sa.String(length=64), nullable=False),
        sa.Column("kind", sa.String(length=32), nullable=False),
        sa.Column("name", sa.String(length=128), nullable=False),
        sa.Column("value", sa.Float(), nullable=False),
        sa.Column("ci_low", sa.Float(), nullable=True),
        sa.Column("ci_high", sa.Float(), nullable=True),
        sa.Column("n", sa.Integer(), nullable=True),
        sa.Column("method", sa.String(length=64), nullable=False),
        sa.Column("experiment_id", sa.String(length=64), nullable=True),
        sa.ForeignKeyConstraint(["analysis_id"], ["analyses.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("pk"),
        sa.UniqueConstraint("analysis_id", "evidence_id", name="uq_ev_analysis_id"),
    )
    op.create_index("ix_evidence_analysis_id", "evidence", ["analysis_id"], unique=False)
    op.create_index("ix_evidence_evidence_id", "evidence", ["evidence_id"], unique=False)
    op.create_index("ix_evidence_name", "evidence", ["name"], unique=False)

    op.create_table(
        "reports",
        sa.Column("pk", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("analysis_id", sa.String(length=64), nullable=False),
        sa.Column("format", sa.String(length=16), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("content_sha256", sa.String(length=64), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["analysis_id"], ["analyses.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("pk"),
        sa.UniqueConstraint("analysis_id", "format", name="uq_report_analysis_fmt"),
    )
    op.create_index("ix_reports_analysis_id", "reports", ["analysis_id"], unique=False)


def downgrade() -> None:
    op.drop_index("ix_reports_analysis_id", table_name="reports")
    op.drop_table("reports")

    op.drop_index("ix_evidence_name", table_name="evidence")
    op.drop_index("ix_evidence_evidence_id", table_name="evidence")
    op.drop_index("ix_evidence_analysis_id", table_name="evidence")
    op.drop_table("evidence")

    op.drop_index("ix_experiment_results_spec_id", table_name="experiment_results")
    op.drop_index("ix_experiment_results_analysis_id", table_name="experiment_results")
    op.drop_table("experiment_results")

    op.drop_index("ix_experiments_spec_id", table_name="experiments")
    op.drop_index("ix_experiments_hypothesis_id", table_name="experiments")
    op.drop_index("ix_experiments_analysis_id", table_name="experiments")
    op.drop_table("experiments")

    op.drop_index("ix_hypotheses_type", table_name="hypotheses")
    op.drop_index("ix_hypotheses_status", table_name="hypotheses")
    op.drop_index("ix_hypotheses_priority_rank", table_name="hypotheses")
    op.drop_index("ix_hypotheses_hypothesis_id", table_name="hypotheses")
    op.drop_index("ix_hypotheses_analysis_id", table_name="hypotheses")
    op.drop_table("hypotheses")

    op.drop_index("ix_analyses_status", table_name="analyses")
    op.drop_index("ix_analyses_reproducibility_hash", table_name="analyses")
    op.drop_index("ix_analyses_dataset_id", table_name="analyses")
    op.drop_index("ix_analyses_created_at", table_name="analyses")
    op.drop_index("ix_analyses_algorithm", table_name="analyses")
    op.drop_table("analyses")

    op.drop_index("ix_datasets_sha256", table_name="datasets")
    op.drop_table("datasets")
