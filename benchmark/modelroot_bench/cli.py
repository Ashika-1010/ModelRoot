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

from modelroot_bench.grid import build_grid, load_grid_config
from modelroot_bench.io import load_resumable_records, read_benchmark_records
from modelroot_bench.manifest import build_manifest, write_manifest
from modelroot_bench.runner import execute_grid
from modelroot_bench.scenario import BenchmarkRecord
from modelroot_bench.scoring import score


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
        )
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
    )
    write_manifest(manifest, manifest_path)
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


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for modelroot-bench."""
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "run":
        code = run_command(args)
    elif args.command == "score":
        code = score_command(args)
    else:
        parser.print_help()
        code = 1

    sys.exit(code)


if __name__ == "__main__":
    main()
