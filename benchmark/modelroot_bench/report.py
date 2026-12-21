"""Deterministic M24 benchmark final report generator (RESULTS.md & RESULTS.json)."""

from __future__ import annotations

import os
import tempfile
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from modelroot.schemas.result import AnalysisResult
from pydantic import BaseModel, ConfigDict, Field

from modelroot_bench.freeze import FrozenThresholds, load_and_verify_freeze
from modelroot_bench.guard import verify_heldout_provenance
from modelroot_bench.io import read_benchmark_records
from modelroot_bench.manifest import (
    BenchmarkManifest,
    compute_results_sha256,
    compute_thresholds_sha256,
    read_manifest,
)
from modelroot_bench.scenario import BenchmarkRecord, ScenarioResult
from modelroot_bench.scoring import (
    ScoreReport,
    _aggregate_statuses,
    _canonicalize_label,
    _is_detected,
    score,
)

FIXED_LIMITATIONS: tuple[str, ...] = (
    "Programmatic failure injections simulate controlled fault mechanisms and may not "
    "reflect all nuances of organic production failures.",
    "Limited dataset coverage (2 development datasets and 2 held-out binary tabular datasets) "
    "bounds external empirical scope.",
    "Ground-truth labels, expected subtypes, and injector configurations are self-defined "
    "within the benchmark suite rather than independently curated external labels.",
    "Effect-conditioning excludes silent injections (oracle impact < 0.02) from recall "
    "denominators, conditioning recall estimates on measurable baseline harm.",
    "Evaluation supports generalization of diagnostic thresholds across datasets for known "
    "failure types rather than generalization across unseen novel failure mechanisms.",
)


class ClusterBootstrapCI(BaseModel):
    """Dataset/seed cluster bootstrap 95% intervals for headline metrics."""

    model_config = ConfigDict(extra="forbid")

    n_clusters: int
    n_boot: int
    seed: int
    coarse_interval_note: str
    macro_lenient_precision: tuple[float, float] | None = None
    macro_lenient_recall: tuple[float, float] | None = None
    macro_lenient_f1: tuple[float, float] | None = None
    macro_strict_precision: tuple[float, float] | None = None
    macro_strict_recall: tuple[float, float] | None = None
    macro_strict_f1: tuple[float, float] | None = None
    clean_control_fpr: tuple[float, float] | None = None
    distractor_fpr: tuple[float, float] | None = None


class PerDatasetSummary(BaseModel):
    """Per-dataset aggregate evaluation metrics."""

    model_config = ConfigDict(extra="forbid")

    dataset: str
    n_scenarios: int
    n_completed: int
    n_errors: int
    n_no_effect: int
    macro_lenient_precision: float | None = None
    macro_lenient_recall: float | None = None
    macro_lenient_f1: float | None = None
    macro_strict_precision: float | None = None
    macro_strict_recall: float | None = None
    macro_strict_f1: float | None = None
    clean_control_raw_fpr: float | None = None
    distractor_raw_fpr: float | None = None


class ExperimentTelemetrySummary(BaseModel):
    """Experiment execution success and timing summary from optional AnalysisResult artifacts."""

    model_config = ConfigDict(extra="forbid")

    available: bool
    message: str
    n_analyses_loaded: int = 0
    total_experiments: int = 0
    completed_experiments: int = 0
    timeout_experiments: int = 0
    error_experiments: int = 0
    experiment_success_rate: float | None = None
    mean_stage_timings_s: dict[str, float] = Field(default_factory=dict)


class GuardProvenance(BaseModel):
    """Cryptographic and guard-log provenance verification summary."""

    model_config = ConfigDict(extra="forbid")

    verified_heldout: bool
    classification_label: str
    provenance_reason: str
    guard_run_id: str | None = None
    freeze_version: str
    frozen_hash: str
    code_fingerprint: str
    assignment_sha256: str
    seed_set: str
    seeds: list[int] = Field(default_factory=list)
    rule_set_version: str
    manifest_hash: str
    results_sha256: str


class ReportDocument(BaseModel):
    """Complete deterministic M24 evaluation report written to RESULTS.json."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    provenance: GuardProvenance
    versions: dict[str, str] = Field(default_factory=dict)
    score_report: ScoreReport
    cluster_bootstrap: ClusterBootstrapCI
    per_dataset: list[PerDatasetSummary] = Field(default_factory=list)
    confusion_matrix_lenient: dict[str, dict[str, int]] = Field(default_factory=dict)
    confusion_matrix_strict: dict[str, dict[str, int]] = Field(default_factory=dict)
    silent_no_effect_count: int = 0
    silent_no_effect_by_label: dict[str, int] = Field(default_factory=dict)
    silent_no_effect_by_dataset: dict[str, int] = Field(default_factory=dict)
    error_scenarios: list[dict[str, str]] = Field(default_factory=list)
    skipped_scenarios: list[str] = Field(default_factory=list)
    experiment_telemetry: ExperimentTelemetrySummary
    small_sample_warnings: list[str] = Field(default_factory=list)
    fixed_limitations: list[str] = Field(default_factory=list)
    artifact_hashes: dict[str, str] = Field(default_factory=dict)
    scenario_hashes: list[dict[str, str]] = Field(default_factory=list)


def _atomic_write_text(text: str, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=out_path.parent,
            prefix=f".{out_path.name}.tmp.",
            delete=False,
        ) as f:
            tmp_path = Path(f.name)
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def compute_cluster_bootstrap(
    records: Sequence[BenchmarkRecord],
    *,
    n_boot: int = 500,
    seed: int = 42,
) -> ClusterBootstrapCI:
    """Compute deterministic dataset/seed cluster bootstrap 95% intervals."""
    clusters: dict[tuple[str, int], list[BenchmarkRecord]] = defaultdict(list)
    for rec in sorted(records, key=lambda r: r.spec.id):
        clusters[(rec.spec.dataset, rec.spec.seed)].append(rec)

    cluster_keys = sorted(clusters.keys())
    n_clusters = len(cluster_keys)
    coarse_note = (
        f"Dataset/seed cluster count is small (n_clusters={n_clusters}); "
        "cluster bootstrap intervals are coarse and should be interpreted alongside exact counts."
    )
    if n_clusters == 0:
        return ClusterBootstrapCI(
            n_clusters=0,
            n_boot=n_boot,
            seed=seed,
            coarse_interval_note=coarse_note,
        )

    rng = np.random.default_rng(seed)
    metrics: dict[str, list[float]] = {
        "len_p": [],
        "len_r": [],
        "len_f1": [],
        "str_p": [],
        "str_r": [],
        "str_f1": [],
        "cc_fpr": [],
        "dist_fpr": [],
    }

    for _ in range(n_boot):
        idx = rng.integers(0, n_clusters, size=n_clusters)
        sampled_records: list[BenchmarkRecord] = []
        for k_idx in idx:
            sampled_records.extend(clusters[cluster_keys[int(k_idx)]])

        rep = score(sampled_records, bootstrap=False)
        if rep.macro_lenient.precision is not None:
            metrics["len_p"].append(rep.macro_lenient.precision)
        if rep.macro_lenient.recall is not None:
            metrics["len_r"].append(rep.macro_lenient.recall)
        if rep.macro_lenient.f1 is not None:
            metrics["len_f1"].append(rep.macro_lenient.f1)
        if rep.macro_strict.precision is not None:
            metrics["str_p"].append(rep.macro_strict.precision)
        if rep.macro_strict.recall is not None:
            metrics["str_r"].append(rep.macro_strict.recall)
        if rep.macro_strict.f1 is not None:
            metrics["str_f1"].append(rep.macro_strict.f1)
        cc = rep.fpr_by_class.get("clean_control")
        if cc and cc.n_scenarios > 0:
            metrics["cc_fpr"].append(cc.raw_fpr)
        dist = rep.fpr_by_class.get("distractor")
        if dist and dist.n_scenarios > 0:
            metrics["dist_fpr"].append(dist.raw_fpr)

    def _ci(vals: list[float]) -> tuple[float, float] | None:
        if not vals:
            return None
        return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))

    return ClusterBootstrapCI(
        n_clusters=n_clusters,
        n_boot=n_boot,
        seed=seed,
        coarse_interval_note=coarse_note,
        macro_lenient_precision=_ci(metrics["len_p"]),
        macro_lenient_recall=_ci(metrics["len_r"]),
        macro_lenient_f1=_ci(metrics["len_f1"]),
        macro_strict_precision=_ci(metrics["str_p"]),
        macro_strict_recall=_ci(metrics["str_r"]),
        macro_strict_f1=_ci(metrics["str_f1"]),
        clean_control_fpr=_ci(metrics["cc_fpr"]),
        distractor_fpr=_ci(metrics["dist_fpr"]),
    )


def _compute_confusion_matrix(
    records: Sequence[BenchmarkRecord],
    *,
    strict: bool,
) -> dict[str, dict[str, int]]:
    """Build deterministic injected-label x flagged-label confusion counts."""
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    all_cols: set[str] = {"none"}
    for rec in sorted(records, key=lambda r: r.spec.id):
        gt_labels = sorted({_canonicalize_label(i.label) for i in rec.ground_truth.injected}) or [
            "none"
        ]
        res = rec.result or ScenarioResult(scenario_id=rec.spec.id)
        flagged = sorted(
            lbl
            for lbl, st in _aggregate_statuses(res.statuses).items()
            if _is_detected(st, strict=strict)
        )
        col_labels = flagged or ["none"]
        all_cols.update(col_labels)
        for g_lbl in gt_labels:
            for c_lbl in col_labels:
                counts[g_lbl][c_lbl] += 1

    ordered_cols = sorted(all_cols)
    return {
        row_lbl: {col_lbl: counts[row_lbl].get(col_lbl, 0) for col_lbl in ordered_cols}
        for row_lbl in sorted(counts.keys())
    }


def _collect_experiment_telemetry(
    records: Sequence[BenchmarkRecord],
    analyses_dir: Path | None,
) -> ExperimentTelemetrySummary:
    if analyses_dir is None or not analyses_dir.is_dir():
        return ExperimentTelemetrySummary(
            available=False,
            message="Experiment telemetry unavailable (no --analyses directory provided).",
        )

    loaded = 0
    total_exp = 0
    comp_exp = 0
    tmo_exp = 0
    err_exp = 0
    stage_timings: dict[str, list[float]] = defaultdict(list)

    for rec in sorted(records, key=lambda r: r.spec.id):
        cand = analyses_dir / f"{rec.spec.id}.json"
        if not cand.is_file():
            continue
        analysis = AnalysisResult.model_validate_json(cand.read_text(encoding="utf-8"))
        loaded += 1
        for exp in analysis.experiments:
            total_exp += 1
            st = exp.status.value
            if st == "completed":
                comp_exp += 1
            elif st == "timeout":
                tmo_exp += 1
            else:
                err_exp += 1
        for k, v in analysis.timings.items():
            stage_timings[k].append(float(v))

    if loaded == 0:
        return ExperimentTelemetrySummary(
            available=False,
            message=f"Experiment telemetry unavailable (no matching files in {analyses_dir}).",
        )

    rate = (comp_exp / total_exp) if total_exp > 0 else None
    mean_timings = {k: float(np.mean(vs)) for k, vs in sorted(stage_timings.items()) if vs}
    return ExperimentTelemetrySummary(
        available=True,
        message=f"Loaded {loaded} analysis artifact(s) from {analyses_dir}.",
        n_analyses_loaded=loaded,
        total_experiments=total_exp,
        completed_experiments=comp_exp,
        timeout_experiments=tmo_exp,
        error_experiments=err_exp,
        experiment_success_rate=rate,
        mean_stage_timings_s=mean_timings,
    )


def _format_ci(ci: tuple[float, float] | None) -> str:
    if ci is None:
        return "N/A"
    return f"[{ci[0]:.4f}, {ci[1]:.4f}]"


def _fmt_opt(val: float | None) -> str:
    return f"{val:.4f}" if val is not None else "N/A"


def _render_results_markdown(doc: ReportDocument) -> str:
    rep = doc.score_report
    prov = doc.provenance
    cb = doc.cluster_bootstrap
    lines = [
        f"# ModelRoot Evaluation Report ({prov.classification_label})",
        "",
        f"> **Provenance Status:** `{prov.classification_label}` — {prov.provenance_reason}",
        "",
        "## 1. Provenance, Versions & Artifact Hashes",
        "",
        f"- **Freeze version:** `{prov.freeze_version}`",
        f"- **Frozen hash:** `{prov.frozen_hash}`",
        f"- **Code fingerprint (`core/src/modelroot/**/*.py`):** `{prov.code_fingerprint}`",
        f"- **Dataset assignment SHA-256:** `{prov.assignment_sha256}`",
        f"- **Seed set:** `{prov.seed_set}` (`{prov.seeds}`)",
        f"- **Rule set version:** `{prov.rule_set_version}`",
        f"- **Manifest hash:** `{prov.manifest_hash}`",
        f"- **Results SHA-256:** `{prov.results_sha256}`",
        f"- **Guard run ID:** `{prov.guard_run_id or 'N/A'}`",
        "",
        "### Library Versions",
        "",
        "| Package | Version |",
        "|---|---|",
    ]
    for pkg, ver in sorted(doc.versions.items()):
        lines.append(f"| `{pkg}` | `{ver}` |")
    lines.extend(
        [
            "",
            "## 2. Headline Metrics & Bootstrap Intervals",
            "",
            f"- **Total scenarios (`n`):** `{rep.n_scenarios}` | "
            f"**Errors:** `{len(doc.error_scenarios)}` | "
            f"**Silent `no_effect` injections:** `{doc.silent_no_effect_count}`",
            f"- **Cluster bootstrap:** `{cb.n_clusters}` `(dataset, seed)` clusters "
            f"(`n_boot={cb.n_boot}`, `seed={cb.seed}`). *{cb.coarse_interval_note}*",
            "",
            "| Metric | Lenient | Lenient Scenario 95% CI | Lenient Cluster 95% CI "
            "| Strict | Strict Cluster 95% CI |",
            "|---|---:|---|---|---:|---|",
            f"| Macro Precision | {_fmt_opt(rep.macro_lenient.precision)} | "
            f"{_format_ci(rep.bootstrap_ci.macro_precision if rep.bootstrap_ci else None)} | "
            f"{_format_ci(cb.macro_lenient_precision)} | "
            f"{_fmt_opt(rep.macro_strict.precision)} | {_format_ci(cb.macro_strict_precision)} |",
            f"| Macro Recall | {_fmt_opt(rep.macro_lenient.recall)} | "
            f"{_format_ci(rep.bootstrap_ci.macro_recall if rep.bootstrap_ci else None)} | "
            f"{_format_ci(cb.macro_lenient_recall)} | "
            f"{_fmt_opt(rep.macro_strict.recall)} | {_format_ci(cb.macro_strict_recall)} |",
            f"| Macro F1 | {_fmt_opt(rep.macro_lenient.f1)} | "
            f"{_format_ci(rep.bootstrap_ci.macro_f1 if rep.bootstrap_ci else None)} | "
            f"{_format_ci(cb.macro_lenient_f1)} | "
            f"{_fmt_opt(rep.macro_strict.f1)} | {_format_ci(cb.macro_strict_f1)} |",
            "",
            "## 3. Per-Label & Per-Type Precision, Recall, F1 (Leakage Subtypes Separate)",
            "",
            "| Target | Support (TP+FN) | Lenient P / R / F1 "
            "| Strict P / R / F1 | Raw FP / Adj FP |",
            "|---|---:|---|---|---|",
        ]
    )
    for tgt in sorted(set(rep.lenient_metrics.keys()) | set(rep.strict_metrics.keys())):
        lm = rep.lenient_metrics.get(tgt)
        sm = rep.strict_metrics.get(tgt)
        supp = (lm.tp + lm.fn) if lm else ((sm.tp + sm.fn) if sm else 0)
        l_str = (
            f"{_fmt_opt(lm.precision)} / {_fmt_opt(lm.recall)} / {_fmt_opt(lm.f1)}" if lm else "N/A"
        )
        s_str = (
            f"{_fmt_opt(sm.precision)} / {_fmt_opt(sm.recall)} / {_fmt_opt(sm.f1)}" if sm else "N/A"
        )
        fp_str = (
            f"len={lm.fp}/{lm.adjusted_fp}, str={sm.fp}/{sm.adjusted_fp}" if lm and sm else "N/A"
        )
        lines.append(f"| `{tgt}` | {supp} | {l_str} | {s_str} | {fp_str} |")

    lines.extend(
        [
            "",
            "## 4. False Positive Rates by Scenario Class & Attribution",
            "",
            "| Class | n | Raw FP | Raw FPR | Adjusted FP | Adjusted FPR |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for cls_name, fpr in sorted(rep.fpr_by_class.items()):
        lines.append(
            f"| `{cls_name}` | {fpr.n_scenarios} | {fpr.n_false_positive_scenarios} | "
            f"{fpr.raw_fpr:.4f} | {fpr.n_adjusted_fp_scenarios} | {fpr.adjusted_fpr:.4f} |"
        )
    lines.extend(
        [
            "",
            f"- **Single-failure Top-1 Accuracy / MRR (`n={rep.attribution.n_single_failure}`):** "
            f"{_fmt_opt(rep.attribution.top1_accuracy)} / {_fmt_opt(rep.attribution.mrr)}",
            f"- **Multi-failure Strict Jaccard (`n={rep.attribution.n_multi_failure}`):** "
            f"{_fmt_opt(rep.attribution.jaccard_strict)}",
            "",
            "## 5. Per-Dataset Results",
            "",
            "| Dataset | n | Completed | Errors | Silent `no_effect` "
            "| Lenient F1 | Strict F1 | Clean Raw FPR |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for ds in doc.per_dataset:
        lines.append(
            f"| `{ds.dataset}` | {ds.n_scenarios} | {ds.n_completed} | {ds.n_errors} | "
            f"{ds.n_no_effect} | {_fmt_opt(ds.macro_lenient_f1)} | "
            f"{_fmt_opt(ds.macro_strict_f1)} | {_fmt_opt(ds.clean_control_raw_fpr)} |"
        )

    lines.extend(
        [
            "",
            "## 6. Reliability & Severity-Response Tables",
            "",
            "| Status | Assigned | Truly Injected | Precision |",
            "|---|---:|---:|---:|",
        ]
    )
    for st_name, rel in sorted(rep.reliability_table.items()):
        lines.append(
            f"| `{st_name}` | {rel.total_assigned} | {rel.truly_injected} | "
            f"{_fmt_opt(rel.precision)} |"
        )
    lines.extend(
        [
            "",
            "| Severity | n | Lenient Detection | Strict Detection |",
            "|---|---:|---:|---:|",
        ]
    )
    for sev, entry in sorted(rep.severity_response.items()):
        lines.append(
            f"| `{sev}` | {entry.n_scenarios} | "
            f"{entry.lenient_detection_rate:.4f} | {entry.strict_detection_rate:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 7. Injected-Label x Flagged-Label Confusion Matrix (Strict)",
            "",
        ]
    )
    if doc.confusion_matrix_strict:
        cols = sorted({c for row in doc.confusion_matrix_strict.values() for c in row})
        lines.append("| Injected \\ Flagged | " + " | ".join(f"`{c}`" for c in cols) + " |")
        lines.append("|---|" + "|".join(["---:"] * len(cols)) + "|")
        for r_lbl, row in sorted(doc.confusion_matrix_strict.items()):
            lines.append(f"| `{r_lbl}` | " + " | ".join(str(row.get(c, 0)) for c in cols) + " |")
    else:
        lines.append("*No records available.*")

    lines.extend(
        [
            "",
            "## 8. Runtime, Experiment Telemetry, Errors & Warnings",
            "",
            f"- **Scenario runtime (`s`):** mean={rep.timing.mean_s:.3f}, "
            f"median={rep.timing.median_s:.3f}, min={rep.timing.min_s:.3f}, "
            f"max={rep.timing.max_s:.3f}, total={rep.timing.total_s:.3f}",
            f"- **Experiment telemetry:** {doc.experiment_telemetry.message}",
        ]
    )
    if doc.experiment_telemetry.available:
        et = doc.experiment_telemetry
        lines.append(
            f"  - Completed `{et.completed_experiments}/{et.total_experiments}` "
            f"(success rate={_fmt_opt(et.experiment_success_rate)}, "
            f"timeouts={et.timeout_experiments}, errors={et.error_experiments})"
        )
    if doc.small_sample_warnings:
        lines.append("- **Small-sample warnings:**")
        for w in doc.small_sample_warnings:
            lines.append(f"  - {w}")

    lines.extend(
        [
            "",
            "## 9. Fixed Limitations",
            "",
        ]
    )
    for lim in doc.fixed_limitations:
        lines.append(f"- {lim}")

    lines.extend(
        [
            "",
            "## 10. Traceability Artifact Hashes",
            "",
        ]
    )
    for k, v in sorted(doc.artifact_hashes.items()):
        lines.append(f"- `{k}`: `{v}`")
    lines.append("")
    return "\n".join(lines)


def generate_report(
    *,
    in_path: str | Path,
    frozen_path: str | Path,
    manifest_path: str | Path,
    out_dir: str | Path,
    analyses_dir: str | Path | None = None,
    guard_log_path: str | Path | None = None,
    n_boot: int = 500,
    seed: int = 42,
) -> tuple[ReportDocument, Path, Path]:
    """Generate deterministic ``RESULTS.json`` and ``RESULTS.md`` in *out_dir*."""
    records = read_benchmark_records(in_path)
    frozen: FrozenThresholds = load_and_verify_freeze(frozen_path)
    manifest: BenchmarkManifest = read_manifest(manifest_path)

    computed_results_sha = compute_results_sha256(records)
    expected_thresholds_sha = compute_thresholds_sha256(frozen.thresholds)

    guard_ok, guard_run_id, guard_msg = verify_heldout_provenance(
        frozen=frozen,
        manifest_hash=manifest.manifest_hash,
        guard_log_path=guard_log_path,
    )

    reasons: list[str] = []
    all_heldout_role = bool(records) and all(r.spec.role == "heldout" for r in records)
    if not all_heldout_role:
        reasons.append("input records include non-heldout scenarios or are empty")
    if manifest.results_sha256 is not None and manifest.results_sha256 != computed_results_sha:
        reasons.append("manifest results_sha256 mismatch")
    if manifest.assignment_sha256 != frozen.assignment_sha256:
        reasons.append("manifest assignment_sha256 differs from freeze")
    if manifest.thresholds_sha256 != expected_thresholds_sha:
        reasons.append("manifest thresholds_sha256 differs from frozen thresholds")
    if not guard_ok:
        reasons.append(guard_msg)

    verified_heldout = guard_ok and not reasons
    prov_label = "HELD-OUT VERIFIED" if verified_heldout else "UNVERIFIED / NON-HELDOUT"
    prov_reason = guard_msg if verified_heldout else "; ".join(reasons)

    provenance = GuardProvenance(
        verified_heldout=verified_heldout,
        classification_label=prov_label,
        provenance_reason=prov_reason,
        guard_run_id=guard_run_id,
        freeze_version=frozen.freeze_version,
        frozen_hash=frozen.frozen_hash,
        code_fingerprint=frozen.code_fingerprint,
        assignment_sha256=frozen.assignment_sha256,
        seed_set=frozen.seed_set,
        seeds=list(frozen.seeds),
        rule_set_version=frozen.rule_set_version,
        manifest_hash=manifest.manifest_hash,
        results_sha256=computed_results_sha,
    )

    sorted_records = sorted(records, key=lambda r: r.spec.id)
    score_rep = score(sorted_records, bootstrap=True, n_boot=n_boot, seed=seed)
    cluster_ci = compute_cluster_bootstrap(sorted_records, n_boot=n_boot, seed=seed)

    # Per-dataset summaries
    by_ds: dict[str, list[BenchmarkRecord]] = defaultdict(list)
    for rec in sorted_records:
        by_ds[rec.spec.dataset].append(rec)

    per_dataset: list[PerDatasetSummary] = []
    for ds_name in sorted(by_ds.keys()):
        ds_recs = by_ds[ds_name]
        ds_rep = score(ds_recs, bootstrap=False)
        n_comp = sum(1 for r in ds_recs if r.result is not None and r.result.status == "completed")
        n_err = sum(1 for r in ds_recs if r.result is not None and r.result.status == "error")
        n_ne = sum(1 for r in ds_recs if r.ground_truth.injected and r.ground_truth.no_effect)
        cc_fpr = ds_rep.fpr_by_class.get("clean_control")
        d_fpr = ds_rep.fpr_by_class.get("distractor")
        per_dataset.append(
            PerDatasetSummary(
                dataset=ds_name,
                n_scenarios=len(ds_recs),
                n_completed=n_comp,
                n_errors=n_err,
                n_no_effect=n_ne,
                macro_lenient_precision=ds_rep.macro_lenient.precision,
                macro_lenient_recall=ds_rep.macro_lenient.recall,
                macro_lenient_f1=ds_rep.macro_lenient.f1,
                macro_strict_precision=ds_rep.macro_strict.precision,
                macro_strict_recall=ds_rep.macro_strict.recall,
                macro_strict_f1=ds_rep.macro_strict.f1,
                clean_control_raw_fpr=(
                    cc_fpr.raw_fpr if cc_fpr and cc_fpr.n_scenarios > 0 else None
                ),
                distractor_raw_fpr=(d_fpr.raw_fpr if d_fpr and d_fpr.n_scenarios > 0 else None),
            )
        )

    silent_no_effect_count = 0
    silent_by_lbl: dict[str, int] = defaultdict(int)
    silent_by_ds: dict[str, int] = defaultdict(int)
    error_scenarios: list[dict[str, str]] = []
    skipped_scenarios: list[str] = []
    scenario_hashes: list[dict[str, str]] = []

    for rec in sorted_records:
        if rec.ground_truth.injected and rec.ground_truth.no_effect:
            silent_no_effect_count += 1
            silent_by_ds[rec.spec.dataset] += 1
            for inj in rec.ground_truth.injected:
                silent_by_lbl[_canonicalize_label(inj.label)] += 1

        if rec.result is None:
            skipped_scenarios.append(rec.spec.id)
            scenario_hashes.append(
                {"scenario_id": rec.spec.id, "status": "skipped", "analysis_hash": ""}
            )
        elif rec.result.status == "error":
            error_scenarios.append(
                {"scenario_id": rec.spec.id, "error": str(rec.result.error or "error")}
            )
            scenario_hashes.append(
                {
                    "scenario_id": rec.spec.id,
                    "status": "error",
                    "analysis_hash": rec.result.analysis_hash,
                }
            )
        else:
            scenario_hashes.append(
                {
                    "scenario_id": rec.spec.id,
                    "status": rec.result.status,
                    "analysis_hash": rec.result.analysis_hash,
                }
            )

    small_warnings: list[str] = []
    if len(sorted_records) < 20:
        small_warnings.append(f"Small total scenario sample size (n={len(sorted_records)} < 20).")
    if cluster_ci.n_clusters < 10:
        small_warnings.append(
            "Small cluster count for (dataset, seed) bootstrap "
            f"(n_clusters={cluster_ci.n_clusters} < 10); intervals are coarse."
        )
    for ds_item in per_dataset:
        if ds_item.n_scenarios < 10:
            small_warnings.append(
                f"Dataset '{ds_item.dataset}' has small sample count "
                f"(n={ds_item.n_scenarios} < 10)."
            )

    telemetry = _collect_experiment_telemetry(
        sorted_records,
        Path(analyses_dir) if analyses_dir is not None else None,
    )

    merged_versions = dict(sorted({**frozen.versions, **manifest.versions}.items()))
    artifact_hashes = {
        "assignment_sha256": frozen.assignment_sha256,
        "code_fingerprint": frozen.code_fingerprint,
        "frozen_hash": frozen.frozen_hash,
        "grid_sha256": manifest.grid_sha256,
        "manifest_hash": manifest.manifest_hash,
        "results_sha256": computed_results_sha,
        "thresholds_sha256": manifest.thresholds_sha256,
    }
    if frozen.tuning_report_hash:
        artifact_hashes["tuning_report_hash"] = frozen.tuning_report_hash

    doc = ReportDocument(
        provenance=provenance,
        versions=merged_versions,
        score_report=score_rep,
        cluster_bootstrap=cluster_ci,
        per_dataset=per_dataset,
        confusion_matrix_lenient=_compute_confusion_matrix(sorted_records, strict=False),
        confusion_matrix_strict=_compute_confusion_matrix(sorted_records, strict=True),
        silent_no_effect_count=silent_no_effect_count,
        silent_no_effect_by_label=dict(sorted(silent_by_lbl.items())),
        silent_no_effect_by_dataset=dict(sorted(silent_by_ds.items())),
        error_scenarios=error_scenarios,
        skipped_scenarios=skipped_scenarios,
        experiment_telemetry=telemetry,
        small_sample_warnings=small_warnings,
        fixed_limitations=list(FIXED_LIMITATIONS),
        artifact_hashes=dict(sorted(artifact_hashes.items())),
        scenario_hashes=scenario_hashes,
    )

    out_dir_path = Path(out_dir)
    json_path = out_dir_path / "RESULTS.json"
    md_path = out_dir_path / "RESULTS.md"
    _atomic_write_text(doc.model_dump_json(indent=2) + "\n", json_path)
    _atomic_write_text(_render_results_markdown(doc), md_path)
    return doc, json_path, md_path
