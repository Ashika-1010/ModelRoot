"""Benchmark command-line interface (M13).

Provides ``run`` and ``score`` subcommands for the ModelRoot benchmark suite:
    python -m modelroot_bench run --grid mini --out results/mini.jsonl
    python -m modelroot_bench score --in results/mini.jsonl --out report.json
"""

from __future__ import annotations

import argparse
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

from modelroot_bench.fpfn import build_fpfn_report
from modelroot_bench.freeze import FreezeValidationError, create_freeze
from modelroot_bench.grid import build_grid, load_grid_config, remap_specs_seed_set
from modelroot_bench.guard import (
    HeldoutGuardError,
    HeldoutRunAuthorization,
    authorize_heldout_run,
    record_heldout_completion,
    record_heldout_failure,
)
from modelroot_bench.io import load_resumable_records, read_benchmark_records
from modelroot_bench.manifest import build_manifest, write_manifest
from modelroot_bench.report import generate_report
from modelroot_bench.runner import execute_grid
from modelroot_bench.scenario import BenchmarkRecord
from modelroot_bench.scoring import score
from modelroot_bench.tune import (
    TuningConfirmationRequired,
    TuningDryRunSummary,
    TuningError,
    TuningInfeasible,
    TuningReport,
    run_tuning,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="modelroot-bench",
        description="ModelRoot Failure Injection Benchmark CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # run subcommand
    run_p = sub.add_parser("run", help="Execute benchmark scenarios across a grid.")
    run_p.add_argument(
        "--grid",
        required=True,
        help="Grid name ('mini') or path to a grid JSON configuration file.",
    )
    run_p.add_argument(
        "--out",
        required=True,
        help="Destination path for output JSONL records (e.g. results/mini.jsonl).",
    )
    run_p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of scenarios to execute.",
    )
    run_p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel worker processes (default: 1).",
    )
    run_p.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="Per-scenario wall-clock timeout in seconds (<= 0 disables timeout; default: 600.0).",
    )
    run_p.add_argument(
        "--no-resume",
        action="store_true",
        default=False,
        help="Overwrite existing output JSONL instead of resuming from completed scenarios.",
    )
    run_p.add_argument(
        "--manifest",
        default=None,
        help=(
            "Optional path to write reproducibility manifest JSON "
            "(defaults to <out>.manifest.json)."
        ),
    )
    run_p.add_argument(
        "--role",
        choices=["dev", "heldout"],
        default=None,
        help="Optional scenario role filter (e.g. 'dev').",
    )
    run_p.add_argument(
        "--frozen",
        default=None,
        help="Path to frozen thresholds JSON artifact (required for held-out execution).",
    )
    run_p.add_argument(
        "--confirm-final",
        action="store_true",
        default=False,
        help="Explicit confirmation required to execute final held-out evaluation.",
    )
    run_p.add_argument(
        "--run-id",
        default=None,
        help="Optional existing guard run_id to resume an interrupted held-out run.",
    )
    run_p.add_argument(
        "--analyses",
        default=None,
        help="Optional directory to persist full AnalysisResult JSON artifacts.",
    )
    run_p.add_argument(
        "--guard-log",
        default=None,
        help="Optional override path for held-out guard log JSONL.",
    )

    # score subcommand
    score_p = sub.add_parser("score", help="Score completed benchmark JSONL records.")
    score_p.add_argument(
        "--in",
        dest="in_path",
        required=True,
        help="Path to input benchmark JSONL file.",
    )
    score_p.add_argument(
        "--out",
        default=None,
        help="Optional path to write JSON score report.",
    )
    score_p.add_argument(
        "--no-bootstrap",
        action="store_true",
        default=False,
        help="Skip bootstrap confidence interval calculation.",
    )
    score_p.add_argument(
        "--seed",
        type=int,
        default=42,
        help="RNG seed for bootstrap resampling.",
    )

    # tune subcommand (M24)
    tune_p = sub.add_parser("tune", help="Dev-only coordinate-wise threshold tuning (M24).")
    tune_p.add_argument("--grid", required=True, help="Dev grid name or JSON path.")
    tune_p.add_argument("--out", required=True, help="Output directory for tuning artifacts.")
    tune_p.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Estimate evaluation count and runtime via 5-scenario probe without tuning.",
    )
    tune_p.add_argument(
        "--yes",
        action="store_true",
        default=False,
        help="Confirm proceeding when estimated runtime exceeds threshold.",
    )
    tune_p.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Number of parallel worker processes for tuning (default: 2).",
    )
    tune_p.add_argument(
        "--timeout",
        type=float,
        default=600.0,
        help="Per-scenario timeout in seconds for parallel tuning (<= 0 disables; default: 600.0).",
    )

    # freeze subcommand (M24)
    freeze_p = sub.add_parser("freeze", help="Create immutable threshold freeze artifact (M24).")
    freeze_src = freeze_p.add_mutually_exclusive_group(required=True)
    freeze_src.add_argument("--tuning", default=None, help="Directory with tuning_report.json.")
    freeze_src.add_argument(
        "--defaults",
        action="store_true",
        default=False,
        help="Freeze un-tuned default Thresholds.",
    )
    freeze_p.add_argument("--version", required=True, help="Freeze version identifier (e.g. v1).")
    freeze_p.add_argument(
        "--seed-set",
        required=True,
        help="Held-out seed set name (e.g. A).",
    )
    freeze_p.add_argument(
        "--out-dir",
        default=None,
        help="Optional output directory (defaults to benchmark/frozen).",
    )

    # report subcommand (M24)
    rep_p = sub.add_parser(
        "report", help="Generate deterministic RESULTS.md and RESULTS.json (M24)."
    )
    rep_p.add_argument("--in", dest="in_path", required=True, help="Input benchmark JSONL file.")
    rep_p.add_argument("--frozen", required=True, help="Path to frozen thresholds JSON.")
    rep_p.add_argument("--manifest", required=True, help="Path to run manifest JSON.")
    rep_p.add_argument("--analyses", default=None, help="Optional AnalysisResult JSON directory.")
    rep_p.add_argument("--out-dir", required=True, help="Output directory for RESULTS.md/.json.")
    rep_p.add_argument("--guard-log", default=None, help="Optional heldout_runs.jsonl path.")
    rep_p.add_argument(
        "--n-boot", type=int, default=500, help="Bootstrap resamples (default: 500)."
    )
    rep_p.add_argument("--seed", type=int, default=42, help="Bootstrap RNG seed (default: 42).")

    # fpfn subcommand (M24)
    fpfn_p = sub.add_parser("fpfn", help="List every FP and FN once per scenario-label (M24).")
    fpfn_p.add_argument("--in", dest="in_path", required=True, help="Input benchmark JSONL file.")
    fpfn_p.add_argument("--analyses", default=None, help="Optional AnalysisResult JSON directory.")
    fpfn_p.add_argument("--out", required=True, help="Destination JSON file.")

    return parser


def _default_manifest_path(out_path: Path) -> Path:
    if out_path.suffix == ".jsonl":
        return out_path.with_suffix(".manifest.json")
    return Path(f"{out_path}.manifest.json")


def run_command(args: argparse.Namespace) -> int:
    """Execute the 'run' subcommand."""
    if args.workers < 1:
        print(f"Error: --workers must be >= 1, got {args.workers}.", file=sys.stderr)
        return 2

    grid_cfg = load_grid_config(args.grid)
    specs = build_grid(grid_cfg)

    if args.role is not None:
        specs = [s for s in specs if s.role == args.role]

    if args.limit is not None and args.limit > 0:
        specs = specs[: args.limit]

    out_path = Path(args.out)
    timeout_s = float(args.timeout) if (args.timeout is not None and args.timeout > 0) else None
    resume = not args.no_resume

    is_heldout_requested = (
        str(args.grid) == "heldout"
        or args.frozen is not None
        or bool(args.confirm_final)
        or args.run_id is not None
        or any(s.role == "heldout" for s in specs)
    )
    auth: HeldoutRunAuthorization | None = None
    active_thresholds = None
    if is_heldout_requested:
        try:
            auth = authorize_heldout_run(
                specs=specs,
                frozen_path=args.frozen,
                confirm_final=bool(args.confirm_final),
                out_path=out_path,
                resume_run_id=args.run_id,
                guard_log_path=args.guard_log,
            )
        except HeldoutGuardError as exc:
            print(f"GUARD REFUSED: {exc}", file=sys.stderr)
            return 2
        active_thresholds = auth.frozen.thresholds
        specs = remap_specs_seed_set(specs, auth.frozen.seeds)
        print(
            f"Held-out guard authorized: run_id={auth.run_id}, "
            f"freeze={auth.frozen.freeze_version}, seed_set={auth.frozen.seed_set}, "
            f"resumed={auth.resumed}."
        )

    analyses_dir = args.analyses
    if analyses_dir is None and auth is not None:
        analyses_dir = str(out_path.parent / f"{out_path.stem}_analyses")

    print(
        f"Loaded grid '{args.grid}' with {len(specs)} scenario(s) "
        f"(workers={args.workers}, timeout={f'{timeout_s:.1f}s' if timeout_s else 'disabled'})."
    )
    print(f"Writing outputs to: {args.out}")

    if resume and out_path.exists():
        existing_recs, discarded = load_resumable_records(out_path)
        spec_ids = {s.id for s in specs}
        skipped_n = sum(1 for r in existing_recs if r.spec.id in spec_ids)
        remaining_n = max(0, len(spec_ids) - skipped_n)
        print(
            f"Resuming from existing JSONL: {skipped_n} completed skipped, "
            f"{remaining_n} remaining"
            + (f" (cleaned {discarded} incomplete/error/duplicate entries)." if discarded else ".")
        )

    t_start = time.monotonic()

    def _on_progress(done_n: int, total_n: int, rec: BenchmarkRecord) -> None:
        res = rec.result
        if res is not None and res.status == "error":
            print(
                f"[{done_n}/{total_n}] {rec.spec.id} ... "
                f"ERROR ({res.runtime_s:.2f}s) -> {res.error}",
                flush=True,
            )
            return
        st_dict = res.statuses if res else {}
        st_summary = ", ".join(f"{k}={v}" for k, v in st_dict.items())
        dt = res.runtime_s if res else 0.0
        print(
            f"[{done_n}/{total_n}] {rec.spec.id} ... completed ({dt:.2f}s) -> {st_summary}",
            flush=True,
        )

    prev_sigterm: Any = None
    install_sigterm = (
        hasattr(signal, "SIGTERM") and threading.current_thread() is threading.main_thread()
    )
    if install_sigterm:

        def _handle_sigterm(signum: int, _frame: Any) -> None:
            raise SystemExit(128 + signum)

        prev_sigterm = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        records = execute_grid(
            specs,
            out_path=out_path,
            workers=args.workers,
            timeout_s=timeout_s,
            resume=resume,
            progress_callback=_on_progress,
            thresholds=active_thresholds,
            analyses_dir=analyses_dir,
            _heldout_authorized=(auth is not None),
        )
    except Exception as exc:
        if auth is not None:
            record_heldout_failure(auth, f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if install_sigterm and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)

    total_time = time.monotonic() - t_start
    n_completed = sum(1 for r in records if r.result is not None and r.result.status == "completed")
    n_errors = sum(1 for r in records if r.result is not None and r.result.status == "error")
    print(
        f"Finished {len(records)}/{len(specs)} scenario(s) "
        f"({n_completed} completed, {n_errors} error(s)) in {total_time:.2f}s."
    )

    manifest_path = Path(args.manifest) if args.manifest else _default_manifest_path(out_path)
    grid_name = str(grid_cfg.get("name") or Path(args.grid).stem)
    manifest = build_manifest(
        grid_name=grid_name,
        specs=specs,
        records=records,
        workers=args.workers,
        timeout_s=timeout_s,
        thresholds=active_thresholds,
        freeze_version=auth.frozen.freeze_version if auth is not None else None,
        frozen_hash=auth.frozen.frozen_hash if auth is not None else None,
        seed_set=auth.frozen.seed_set if auth is not None else None,
        run_id=auth.run_id if auth is not None else None,
    )
    write_manifest(manifest, manifest_path)
    if auth is not None:
        record_heldout_completion(
            auth,
            n_scenarios=len(specs),
            n_completed=n_completed,
            n_errors=n_errors,
            manifest_hash=manifest.manifest_hash,
        )
    print(f"Saved manifest (hash={manifest.manifest_hash[:12]}...) to: {manifest_path}")
    return 0


def score_command(args: argparse.Namespace) -> int:
    """Execute the 'score' subcommand."""
    records = read_benchmark_records(args.in_path)
    print(f"Read {len(records)} benchmark record(s) from {args.in_path}.")

    rep = score(
        records,
        bootstrap=not args.no_bootstrap,
        seed=args.seed,
    )

    print()
    print(rep.summary_table())

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as f:
            f.write(rep.model_dump_json(indent=2))
        print(f"\nSaved structured score report to: {args.out}")

    return 0


def tune_command(args: argparse.Namespace) -> int:
    """Execute the 'tune' subcommand (M24)."""
    if args.workers < 1:
        print(f"Error: --workers must be >= 1, got {args.workers}.", file=sys.stderr)
        return 2
    timeout_s = float(args.timeout) if (args.timeout is not None and args.timeout > 0) else None
    try:
        result = run_tuning(
            grid=args.grid,
            out_dir=args.out,
            dry_run=bool(args.dry_run),
            yes=bool(args.yes),
            workers=int(args.workers),
            timeout_s=timeout_s,
        )
    except (ValueError, TuningError, TuningConfirmationRequired, TuningInfeasible) as exc:
        print(f"Tuning halted: {exc}", file=sys.stderr)
        return 2

    if isinstance(result, TuningDryRunSummary):
        print(f"Dry-run tuning summary for grid '{result.grid_name}':")
        print(f"  Development datasets: {result.dev_datasets}")
        print(f"  First dev seed: {result.dev_seed} ({result.n_tuning_scenarios} scenarios)")
        print(f"  Planned isolated evaluations: {result.evaluation_count}")
        print(
            f"  Probe ({result.probe_count} scenario(s)): {result.probe_runtime_s:.2f}s "
            f"(prep={result.probe_prep_runtime_s:.2f}s, eval={result.probe_eval_runtime_s:.2f}s) "
            f"-> serial est: {result.serial_estimated_runtime_s:.1f}s | "
            f"estimated ({result.workers} worker(s)): {result.estimated_runtime_s:.1f}s "
            f"(threshold={result.confirm_threshold_s:.1f}s, requires --yes={result.requires_yes})"
        )
        if result.probe_scenario_ids:
            print(f"  Probe scenarios: {result.probe_scenario_ids}")
        return 0

    assert isinstance(result, TuningReport)
    print(f"Tuning complete (feasible={result.feasible}, report_hash={result.report_hash[:12]}...)")
    print(f"Wrote outputs to: {args.out}")
    return 0


def freeze_command(args: argparse.Namespace) -> int:
    """Execute the 'freeze' subcommand (M24)."""
    try:
        frozen, out_path, tag_cmd = create_freeze(
            version=args.version,
            seed_set=args.seed_set,
            tuning_dir=args.tuning,
            defaults=bool(args.defaults),
            out_dir=args.out_dir,
        )
    except (FreezeValidationError, FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"Freeze error: {exc}", file=sys.stderr)
        return 2

    print(
        f"Created freeze {frozen.freeze_version} (tuned={frozen.tuned}, "
        f"seed_set={frozen.seed_set}, frozen_hash={frozen.frozen_hash[:12]}...) at: {out_path}"
    )
    print(f"Suggested manual git tag command:\n  {tag_cmd}")
    return 0


def report_command(args: argparse.Namespace) -> int:
    """Execute the 'report' subcommand (M24)."""
    try:
        doc, json_path, md_path = generate_report(
            in_path=args.in_path,
            frozen_path=args.frozen,
            manifest_path=args.manifest,
            analyses_dir=args.analyses,
            out_dir=args.out_dir,
            guard_log_path=args.guard_log,
            n_boot=args.n_boot,
            seed=args.seed,
        )
    except (FileNotFoundError, ValueError, FreezeValidationError) as exc:
        print(f"Report error: {exc}", file=sys.stderr)
        return 2

    print(f"Provenance: {doc.provenance.classification_label}")
    print(f"Wrote {json_path} and {md_path}.")
    return 0


def fpfn_command(args: argparse.Namespace) -> int:
    """Execute the 'fpfn' subcommand (M24)."""
    rep = build_fpfn_report(
        in_path=args.in_path,
        analyses_dir=args.analyses,
        out_path=args.out,
    )
    print(
        f"Wrote {rep.total_entries} FP/FN entries "
        f"(lenient FP={rep.lenient_fp}, FN={rep.lenient_fn}; "
        f"strict FP={rep.strict_fp}, FN={rep.strict_fn}) to: {args.out}"
    )
    return 0


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for modelroot-bench."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        code = run_command(args)
    elif args.command == "score":
        code = score_command(args)
    elif args.command == "tune":
        code = tune_command(args)
    elif args.command == "freeze":
        code = freeze_command(args)
    elif args.command == "report":
        code = report_command(args)
    elif args.command == "fpfn":
        code = fpfn_command(args)
    else:
        parser.print_help()
        code = 1

    sys.exit(code)


if __name__ == "__main__":
    main()
