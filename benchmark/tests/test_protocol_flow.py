"""End-to-end offline M24 protocol flow test (group 7)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from modelroot_bench.datasets.registry import _DATASETS, DatasetSpec, Role
from modelroot_bench.fpfn import build_fpfn_report
from modelroot_bench.freeze import SEED_SETS, create_freeze
from modelroot_bench.grid import build_grid, remap_specs_seed_set
from modelroot_bench.guard import (
    HeldoutGuardError,
    authorize_heldout_run,
    record_heldout_completion,
)
from modelroot_bench.manifest import build_manifest, write_manifest
from modelroot_bench.report import generate_report
from modelroot_bench.runner import execute_grid
from modelroot_bench.scoring import score
from modelroot_bench.tune import TuningReport, run_tuning


def _register_synth(
    monkeypatch: pytest.MonkeyPatch, name: str, seed_offset: int, *, role: Role = "dev"
) -> str:
    def _loader() -> pd.DataFrame:
        rng = np.random.default_rng(1000 + seed_offset)
        x1 = rng.normal(0.0, 1.0, size=240)
        x2 = rng.normal(0.0, 1.0, size=240)
        x3 = rng.uniform(0.0, 1.0, size=240)
        y = (1.5 * x1 - 0.8 * x2 + rng.normal(0.0, 0.4, size=240) > 0).astype(int)
        return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "target": y})

    monkeypatch.setitem(
        _DATASETS,
        name,
        DatasetSpec(
            name=name,
            load=_loader,
            target="target",
            positive="1",
            role=role,
            description=f"Synthetic offline dataset {name}",
        ),
    )
    return name


def test_mini_protocol_flow_tune_freeze_guard_report_fpfn_and_block(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Group 7: Offline end-to-end tune -> freeze -> guarded heldout -> report -> fpfn -> block."""
    dev_ds = _register_synth(monkeypatch, "flow_dev_synth", 1, role="dev")
    held_ds = _register_synth(monkeypatch, "flow_held_synth", 2, role="heldout")

    variants = [
        {"id": "clean_control", "scenario_class": "clean_control", "injections": []},
        {
            "id": "overfitting_S2",
            "scenario_class": "single_failure",
            "injections": [{"label": "overfitting", "severity": "S2"}],
        },
        {
            "id": "leak_proxy_S2",
            "scenario_class": "single_failure",
            "injections": [{"label": "leakage:target_proxy", "severity": "S2"}],
        },
    ]

    def _make_scenarios(ds: str, seeds: list[int], role: Role) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for s in seeds:
            for v in variants:
                out.append(
                    {
                        "id": f"{ds}_{v['id']}_rf_s{s}",
                        "dataset": ds,
                        "model": "random_forest",
                        "params": {"n_estimators": 8, "max_depth": 4},
                        "scenario_class": v["scenario_class"],
                        "injections": v["injections"],
                        "seed": s,
                        "role": role,
                    }
                )
        return out

    dev_grid: dict[str, Any] = {
        "name": "flow_dev_grid",
        "scenarios": _make_scenarios(dev_ds, [42, 43], "dev"),
    }
    dev_grid_path = tmp_path / "flow_dev.json"
    dev_grid_path.write_text(json.dumps(dev_grid, indent=2), encoding="utf-8")

    # Compact fast coordinate-wise tuning config covering both global delta_min & trigger param
    t_cfg_path = tmp_path / "flow_tune_cfg.json"
    t_cfg_path.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "dev_seed_index": 0,
                "dry_run_probe_count": 3,
                "confirm_runtime_threshold_s": 120.0,
                "max_strict_unadjusted_fpr": 0.05,
                "stages": [
                    {
                        "name": "delta_min",
                        "param": "delta_min",
                        "alias": "delta_min",
                        "scope": "global",
                        "values": [0.02],
                        "hypotheses": ["overfitting"],
                    },
                    {
                        "name": "leakage_target_proxy_sf_auc",
                        "param": "sf_auc",
                        "alias": "sf_auc",
                        "scope": "trigger",
                        "values": [0.90],
                        "hypotheses": ["leakage:target_proxy"],
                    },
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 1. Tune on dev first seed
    tune_dir = tmp_path / "tune_out"
    tune_rep = run_tuning(
        grid=dev_grid_path,
        out_dir=tune_dir,
        tuning_config_path=t_cfg_path,
        yes=True,
    )
    assert isinstance(tune_rep, TuningReport)
    assert tune_rep.feasible is True
    assert tune_rep.dev_seed == 42

    # 2. Freeze v1 with seed set A
    frozen_dir = tmp_path / "frozen"
    frozen, frozen_path, _ = create_freeze(
        version="v1",
        seed_set="A",
        tuning_dir=tune_dir,
        out_dir=frozen_dir,
    )

    # 3. Held-out grid remapped to Seed Set A (synthetic offline heldout data)
    held_grid_cfg: dict[str, Any] = {
        "name": "flow_held_grid",
        "scenarios": _make_scenarios(held_ds, [42], "heldout"),
    }
    held_specs = remap_specs_seed_set(build_grid(held_grid_cfg), SEED_SETS["A"][:1])
    assert [s.seed for s in held_specs] == [100, 100, 100]

    guard_log = frozen_dir / "heldout_runs.jsonl"
    out_jsonl = tmp_path / "heldout_results.jsonl"
    analyses_dir = tmp_path / "analyses"

    auth = authorize_heldout_run(
        specs=held_specs,
        frozen_path=frozen_path,
        confirm_final=True,
        out_path=out_jsonl,
        guard_log_path=guard_log,
    )
    records = execute_grid(
        held_specs,
        out_path=out_jsonl,
        workers=1,
        thresholds=frozen.thresholds,
        analyses_dir=analyses_dir,
        _heldout_authorized=True,
    )
    assert len(records) == 3

    manifest = build_manifest(
        grid_name="flow_held_grid",
        specs=held_specs,
        records=records,
        thresholds=frozen.thresholds,
        freeze_version=frozen.freeze_version,
        frozen_hash=frozen.frozen_hash,
        seed_set=frozen.seed_set,
        run_id=auth.run_id,
    )
    manifest_path = tmp_path / "heldout_results.jsonl.manifest.json"
    write_manifest(manifest, manifest_path)
    record_heldout_completion(
        auth,
        n_scenarios=len(held_specs),
        n_completed=len(records),
        n_errors=0,
        manifest_hash=manifest.manifest_hash,
    )

    # 4. Generate RESULTS report and verify guard provenance & telemetry
    rep_dir = tmp_path / "report_out"
    report_doc, md_path, js_path = generate_report(
        in_path=out_jsonl,
        frozen_path=frozen_path,
        manifest_path=manifest_path,
        analyses_dir=analyses_dir,
        out_dir=rep_dir,
        guard_log_path=guard_log,
    )
    assert md_path.is_file() and js_path.is_file()
    assert report_doc.provenance.verified_heldout is True
    assert report_doc.provenance.classification_label == "HELD-OUT VERIFIED"
    assert report_doc.experiment_telemetry.available is True
    assert report_doc.experiment_telemetry.n_analyses_loaded == 3

    # 5. Generate FP/FN list and verify exact parity with score()
    fpfn_path = tmp_path / "fpfn.json"
    fpfn_rep = build_fpfn_report(in_path=out_jsonl, analyses_dir=analyses_dir, out_path=fpfn_path)
    assert fpfn_path.is_file()
    sc = score(records)
    assert fpfn_rep.lenient_fp == sum(m.fp for m in sc.lenient_metrics.values())
    assert fpfn_rep.strict_fn == sum(m.fn for m in sc.strict_metrics.values())

    # 6. Confirm second fresh held-out run with same freeze/seed-set is BLOCKED!
    with pytest.raises(HeldoutGuardError, match="already records"):
        authorize_heldout_run(
            specs=held_specs,
            frozen_path=frozen_path,
            confirm_final=True,
            out_path=tmp_path / "second.jsonl",
            guard_log_path=guard_log,
        )
