"""Tests for M24 held-out guard refusals, execution, and crash resume (group 4)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from modelroot_bench import cli
from modelroot_bench.datasets.registry import _DATASETS, DatasetSpec
from modelroot_bench.freeze import SEED_SETS, compute_code_fingerprint, create_freeze
from modelroot_bench.guard import (
    HeldoutGuardError,
    authorize_heldout_run,
    load_heldout_run_log,
    record_heldout_completion,
)
from modelroot_bench.runner import execute_grid
from modelroot_bench.scenario import ScenarioSpec


def _register_fake_heldout_dataset(
    monkeypatch: pytest.MonkeyPatch, name: str = "fake_heldout_synth"
) -> str:
    def _loader() -> pd.DataFrame:
        rng = np.random.default_rng(7)
        x1 = rng.normal(0.0, 1.0, size=240)
        x2 = rng.normal(0.0, 1.0, size=240)
        y = (x1 + 0.4 * x2 + rng.normal(0.0, 0.3, size=240) > 0).astype(int)
        return pd.DataFrame({"x1": x1, "x2": x2, "target": y})

    spec = DatasetSpec(
        name=name,
        load=_loader,
        target="target",
        positive="1",
        role="heldout",
        description="Offline synthetic heldout test fixture (never real heldout data).",
    )
    monkeypatch.setitem(_DATASETS, name, spec)
    return name


def _heldout_specs(dataset: str = "fake_heldout_synth") -> list[ScenarioSpec]:
    return [
        ScenarioSpec(
            id=f"{dataset}__rf__clean_control__s100",
            dataset=dataset,
            model_spec={"algorithm": "random_forest", "params": {"n_estimators": 8}},
            scenario_class="clean_control",
            injections=[],
            seed=100,
            role="heldout",
        ),
        ScenarioSpec(
            id=f"{dataset}__rf__overfitting_S2__s101",
            dataset=dataset,
            model_spec={"algorithm": "random_forest", "params": {"n_estimators": 8}},
            scenario_class="single_failure",
            injections=[{"label": "overfitting", "severity": "S2"}],
            seed=101,
            role="heldout",
        ),
    ]


def test_guard_all_six_refusal_cases_execute_zero_analyses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Group 4: Refusal cases (a)-(f) fail BEFORE any scenario execution."""
    ds_name = _register_fake_heldout_dataset(monkeypatch)
    specs = _heldout_specs(ds_name)

    frozen_dir = tmp_path / "frozen"
    _, frozen_path, _ = create_freeze(version="v1", seed_set="A", defaults=True, out_dir=frozen_dir)
    guard_log = frozen_dir / "heldout_runs.jsonl"
    out_file = tmp_path / "results.jsonl"

    # (a) Freeze missing -> HeldoutGuardError
    with pytest.raises(HeldoutGuardError, match="freeze file missing"):
        authorize_heldout_run(
            specs=specs,
            frozen_path=tmp_path / "missing_freeze.json",
            confirm_final=True,
            out_path=out_file,
            guard_log_path=guard_log,
        )

    # (b) Tampered frozen hash -> HeldoutGuardError
    tampered = tmp_path / "tampered_freeze.json"
    raw = json.loads(frozen_path.read_text(encoding="utf-8"))
    raw["thresholds"]["gap"] = 0.99
    tampered.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    with pytest.raises(HeldoutGuardError, match="invalid freeze file"):
        authorize_heldout_run(
            specs=specs,
            frozen_path=tampered,
            confirm_final=True,
            out_path=out_file,
            guard_log_path=guard_log,
        )

    # (c) Missing --confirm-final -> HeldoutGuardError
    with pytest.raises(HeldoutGuardError, match="--confirm-final"):
        authorize_heldout_run(
            specs=specs,
            frozen_path=frozen_path,
            confirm_final=False,
            out_path=out_file,
            guard_log_path=guard_log,
        )

    # Execute 0 scenarios directly via runner without guard authorization -> HeldoutGuardError
    executed_count = 0

    def spy_diagnose(*args: object, **kwargs: object) -> object:
        nonlocal executed_count
        executed_count += 1
        raise AssertionError("Should never execute diagnose when guard refuses!")

    import modelroot.engine.pipeline as pipe

    monkeypatch.setattr(pipe, "diagnose", spy_diagnose)
    with pytest.raises(HeldoutGuardError, match="unguarded held-out execution"):
        execute_grid(specs, out_path=out_file, workers=1, _heldout_authorized=False)
    assert executed_count == 0

    # (d) Already executed freeze_version or seed_set in guard log
    auth = authorize_heldout_run(
        specs=specs,
        frozen_path=frozen_path,
        confirm_final=True,
        out_path=out_file,
        guard_log_path=guard_log,
    )
    record_heldout_completion(auth, n_scenarios=2, n_completed=2, n_errors=0, manifest_hash="m1")
    with pytest.raises(HeldoutGuardError, match="already records"):
        authorize_heldout_run(
            specs=specs,
            frozen_path=frozen_path,
            confirm_final=True,
            out_path=out_file,
            guard_log_path=guard_log,
        )

    # New freeze version v1b reusing Seed Set A is also blocked!
    _, f_reuse_seed, _ = create_freeze(
        version="v1b", seed_set="A", defaults=True, out_dir=frozen_dir
    )
    with pytest.raises(HeldoutGuardError, match="already records"):
        authorize_heldout_run(
            specs=specs,
            frozen_path=f_reuse_seed,
            confirm_final=True,
            out_path=out_file,
            guard_log_path=guard_log,
        )

    # (e) Recorded assignment hash or code fingerprint mismatch
    fake_core = tmp_path / "core_changed"
    real_core = Path(__file__).resolve().parents[2] / "core" / "src" / "modelroot"
    shutil.copytree(real_core, fake_core)
    p = fake_core / "config" / "thresholds.py"
    p.write_text(p.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
    _, f_v2, _ = create_freeze(version="v2", seed_set="B", defaults=True, out_dir=frozen_dir)
    with pytest.raises(HeldoutGuardError, match="code_fingerprint mismatch"):
        authorize_heldout_run(
            specs=specs,
            frozen_path=f_v2,
            confirm_final=True,
            out_path=out_file,
            guard_log_path=tmp_path / "fresh_log.jsonl",
            core_package_dir=fake_core,
        )
    assert compute_code_fingerprint(fake_core) != compute_code_fingerprint(real_core)

    # (f) Scenario not role='heldout' OR pointing to dev dataset
    dev_role_spec = [specs[0].model_copy(update={"role": "dev"})]
    with pytest.raises(HeldoutGuardError, match="expected 'heldout'"):
        authorize_heldout_run(
            specs=dev_role_spec,
            frozen_path=f_v2,
            confirm_final=True,
            out_path=out_file,
            guard_log_path=tmp_path / "fresh_log2.jsonl",
        )
    dev_ds_spec = [specs[0].model_copy(update={"dataset": "default_credit"})]
    with pytest.raises(HeldoutGuardError, match="assigned to role='dev'"):
        authorize_heldout_run(
            specs=dev_ds_spec,
            frozen_path=f_v2,
            confirm_final=True,
            out_path=out_file,
            guard_log_path=tmp_path / "fresh_log3.jsonl",
        )


def test_guard_interrupted_resume_truncated_log_and_second_seed_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Group 4: Interrupted run resumes only with matching run_id+hash; v2+B allowed later."""
    ds_name = _register_fake_heldout_dataset(monkeypatch)
    specs = _heldout_specs(ds_name)
    frozen_dir = tmp_path / "frozen"
    f1, f1_path, _ = create_freeze(version="v1", seed_set="A", defaults=True, out_dir=frozen_dir)
    guard_log = frozen_dir / "heldout_runs.jsonl"
    out_file = tmp_path / "heldout.jsonl"

    # Start a run (leaves state='started'), then append a partial truncated JSON line crash
    auth1 = authorize_heldout_run(
        specs=specs,
        frozen_path=f1_path,
        confirm_final=True,
        out_path=out_file,
        guard_log_path=guard_log,
        run_id_factory=lambda: "run_test_001",
    )
    assert auth1.resumed is False
    with guard_log.open("a", encoding="utf-8") as f:
        f.write('{"schema_version":"1.0","run_id":"crash')

    loaded_entries = load_heldout_run_log(guard_log)
    assert len(loaded_entries) == 1
    assert loaded_entries[0].run_id == "run_test_001"

    # Fresh run without resume_run_id is refused!
    with pytest.raises(HeldoutGuardError, match="interrupted run_id='run_test_001'"):
        authorize_heldout_run(
            specs=specs,
            frozen_path=f1_path,
            confirm_final=True,
            out_path=out_file,
            guard_log_path=guard_log,
        )

    # Wrong run_id is refused!
    with pytest.raises(HeldoutGuardError, match="interrupted run_id='run_test_001'"):
        authorize_heldout_run(
            specs=specs,
            frozen_path=f1_path,
            confirm_final=True,
            out_path=out_file,
            resume_run_id="wrong_id",
            guard_log_path=guard_log,
        )

    # Resume with exact run_id and identical freeze succeeds
    resumed = authorize_heldout_run(
        specs=specs,
        frozen_path=f1_path,
        confirm_final=True,
        out_path=out_file,
        resume_run_id="run_test_001",
        guard_log_path=guard_log,
    )
    assert resumed.resumed is True
    assert resumed.run_id == "run_test_001"

    # Complete the run
    results = execute_grid(
        specs,
        out_path=out_file,
        workers=1,
        thresholds=f1.thresholds,
        _heldout_authorized=True,
    )
    assert len(results) == 2
    record_heldout_completion(auth1, n_scenarios=2, n_completed=2, n_errors=0, manifest_hash="m1")

    # Now create v2 with unused seed_set B -> authorized cleanly while v1 remains completed
    f2, f2_path, _ = create_freeze(version="v2", seed_set="B", defaults=True, out_dir=frozen_dir)
    specs_b = [s.model_copy(update={"seed": SEED_SETS["B"][0]}) for s in specs[:1]]
    auth2 = authorize_heldout_run(
        specs=specs_b,
        frozen_path=f2_path,
        confirm_final=True,
        out_path=tmp_path / "heldout_v2.jsonl",
        guard_log_path=guard_log,
    )
    assert auth2.frozen.seed_set == "B"
    assert auth2.frozen.seeds == list(SEED_SETS["B"])


def test_cli_refuses_heldout_run_without_confirm_final(tmp_path: Path) -> None:
    """Group 4: CLI `run --grid heldout` passes through guard and blocks zero-analysis."""
    out_dir = tmp_path / "cli_g"
    _, f_path, _ = create_freeze(version="v1", seed_set="A", defaults=True, out_dir=out_dir)
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "run",
                "--grid",
                "heldout",
                "--frozen",
                str(f_path),
                "--guard-log",
                str(out_dir / "heldout_runs.jsonl"),
                "--out",
                str(tmp_path / "should_not_exist.jsonl"),
            ]
        )
    assert exc.value.code == 2
    assert not (tmp_path / "should_not_exist.jsonl").exists()
