"""Tests for M24 threshold freezing, code fingerprint, and tamper detection (group 3)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from modelroot.config.thresholds import Thresholds
from modelroot.evidence.rules import RULE_SET_VERSION

from modelroot_bench import cli
from modelroot_bench.freeze import (
    SEED_SETS,
    FreezeTamperError,
    FreezeValidationError,
    compute_code_fingerprint,
    create_freeze,
    load_and_verify_freeze,
    suggested_git_tag_command,
)
from modelroot_bench.manifest import _canonical_sha256
from modelroot_bench.tune import TuningReport


def _write_fake_tuning_dir(tuning_dir: Path, *, feasible: bool = True) -> Path:
    tuning_dir.mkdir(parents=True, exist_ok=True)
    best = Thresholds(delta_min=0.03, gap=0.12).model_dump(mode="json")
    default = Thresholds().model_dump(mode="json")
    rep = TuningReport(
        grid_name="dev_real_m22",
        dev_seed=42,
        dev_datasets=["default_credit", "magic_gamma"],
        n_tuning_scenarios=10,
        evaluation_count=20,
        max_strict_unadjusted_fpr=0.05,
        feasible=feasible,
        best_thresholds=best,
        default_thresholds=default,
        stages=[],
    )
    payload = rep.model_dump(mode="json")
    payload.pop("report_hash", None)
    rep.report_hash = _canonical_sha256(payload)
    rep_path = tuning_dir / "tuning_report.json"
    rep_path.write_text(rep.model_dump_json(indent=2), encoding="utf-8")
    return tuning_dir


def test_freeze_from_tuning_and_verify_all_fields(tmp_path: Path) -> None:
    """Group 3: Tuned freeze populates all contract fields and passes hash verification."""
    t_dir = _write_fake_tuning_dir(tmp_path / "tuning", feasible=True)
    frozen_dir = tmp_path / "frozen"

    frozen, out_path, tag_cmd = create_freeze(
        version="v1",
        seed_set="A",
        tuning_dir=t_dir,
        out_dir=frozen_dir,
    )
    assert out_path == frozen_dir / "thresholds_v1.json"
    assert out_path.is_file()
    assert frozen.freeze_version == "v1"
    assert frozen.rule_set_version == RULE_SET_VERSION
    assert frozen.tuned is True
    assert frozen.thresholds.delta_min == pytest.approx(0.03)
    assert frozen.thresholds.gap == pytest.approx(0.12)
    assert frozen.tuning_report_hash is not None and len(frozen.tuning_report_hash) == 64
    assert len(frozen.assignment_sha256) == 64
    assert frozen.seed_set == "A"
    assert frozen.seeds == list(SEED_SETS["A"])
    assert len(frozen.code_fingerprint) == 64
    assert len(frozen.frozen_hash) == 64
    assert "modelroot" in frozen.versions
    assert tag_cmd == suggested_git_tag_command("v1")
    assert "git tag -a" in tag_cmd

    loaded = load_and_verify_freeze(out_path)
    assert loaded.frozen_hash == frozen.frozen_hash


def test_freeze_defaults_path_and_code_fingerprint_sensitivity(tmp_path: Path) -> None:
    """Group 3: Defaults freeze works cleanly and core code change changes code_fingerprint."""
    frozen_dir = tmp_path / "frozen_defaults"
    frozen, out_path, _ = create_freeze(
        version="v1",
        seed_set="A",
        defaults=True,
        out_dir=frozen_dir,
    )
    assert frozen.tuned is False
    assert frozen.tuning_report_hash is None
    assert frozen.thresholds == Thresholds()

    # Copy real core/src/modelroot into tmp_path to verify fingerprint reacts to .py edit
    fake_core = tmp_path / "core_copy"
    real_core = Path(__file__).resolve().parents[2] / "core" / "src" / "modelroot"
    shutil.copytree(real_core, fake_core)
    fp1 = compute_code_fingerprint(fake_core)
    target_py = fake_core / "config" / "thresholds.py"
    target_py.write_text(target_py.read_text(encoding="utf-8") + "\n# bump\n", encoding="utf-8")
    fp2 = compute_code_fingerprint(fake_core)
    assert fp1 != fp2


def test_freeze_tamper_detection_infeasible_and_overwrite_guard(tmp_path: Path) -> None:
    """Group 3: Tampering with freeze or tuning report is detected; infeasible tuning refused."""
    infeasible_dir = _write_fake_tuning_dir(tmp_path / "bad_tune", feasible=False)
    with pytest.raises(FreezeValidationError, match="infeasible"):
        create_freeze(
            version="v1",
            seed_set="A",
            tuning_dir=infeasible_dir,
            out_dir=tmp_path / "f_bad",
        )

    good_dir = _write_fake_tuning_dir(tmp_path / "good_tune", feasible=True)
    frozen_dir = tmp_path / "frozen"
    _, out_path, _ = create_freeze(
        version="v1", seed_set="A", tuning_dir=good_dir, out_dir=frozen_dir
    )

    # Cannot overwrite an existing freeze file
    with pytest.raises(FileExistsError):
        create_freeze(version="v1", seed_set="B", tuning_dir=good_dir, out_dir=frozen_dir)

    # Tamper thresholds in frozen JSON -> FreezeTamperError
    raw = json.loads(out_path.read_text(encoding="utf-8"))
    raw["thresholds"]["gap"] = 0.01
    tampered_path = tmp_path / "tampered.json"
    tampered_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    with pytest.raises(FreezeTamperError, match="hash mismatch"):
        load_and_verify_freeze(tampered_path)

    # Tamper tuning_report.json after tuning -> create_freeze rejects tampered report
    rep_file = good_dir / "tuning_report.json"
    rep_raw = json.loads(rep_file.read_text(encoding="utf-8"))
    rep_raw["best_thresholds"]["gap"] = 0.50
    rep_file.write_text(json.dumps(rep_raw, indent=2), encoding="utf-8")
    with pytest.raises(FreezeTamperError, match="Tuning report hash mismatch"):
        create_freeze(version="v2", seed_set="B", tuning_dir=good_dir, out_dir=frozen_dir)


def test_freeze_cli_prints_git_tag_without_executing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Group 3: CLI freeze prints suggested git tag command without executing git tag."""
    import modelroot_bench.freeze as freeze_mod

    def spy_git_commit() -> str | None:
        return "deadbeef1234"

    monkeypatch.setattr(freeze_mod, "_get_git_commit_safe", spy_git_commit)
    # Fail if subprocess.run is ever called with `git tag`
    real_run = freeze_mod.subprocess.run

    def checked_run(cmd: list[str], *args: object, **kwargs: object) -> object:
        assert not (len(cmd) >= 2 and cmd[0] == "git" and cmd[1] == "tag")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(freeze_mod.subprocess, "run", checked_run)

    out_dir = tmp_path / "cli_frozen"
    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "freeze",
                "--defaults",
                "--version",
                "v1",
                "--seed-set",
                "A",
                "--out-dir",
                str(out_dir),
            ]
        )
    assert exc.value.code == 0
    captured = capsys.readouterr()
    assert "git tag -a" in captured.out
    assert (out_dir / "thresholds_v1.json").is_file()
