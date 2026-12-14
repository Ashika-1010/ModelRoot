"""Tests for JSONL benchmark I/O (M12)."""

from __future__ import annotations

import pathlib

import pytest

from modelroot_bench.io import (
    append_jsonl_record,
    load_resumable_records,
    read_benchmark_records,
    read_jsonl,
    rewrite_jsonl_atomic,
    write_jsonl,
)
from modelroot_bench.scenario import (
    BenchmarkRecord,
    GroundTruth,
    ScenarioResult,
    ScenarioSpec,
)


def test_jsonl_roundtrip_benchmark_record(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "test.jsonl"
    spec = ScenarioSpec(
        id="s1",
        dataset="synthetic",
        model_spec={"algorithm": "logistic_regression", "params": {}},
        scenario_class="clean_control",
        injections=[],
        seed=10,
        role="dev",
    )
    gt = GroundTruth(injected=[], impact=0.0, no_effect=False)
    res = ScenarioResult(
        scenario_id="s1",
        statuses={"overfitting": "not_triggered"},
        runtime_s=0.5,
    )
    record = BenchmarkRecord(spec=spec, ground_truth=gt, result=res)

    write_jsonl([record], p)
    loaded = read_benchmark_records(p)
    assert len(loaded) == 1
    assert loaded[0].spec.id == "s1"
    assert loaded[0].ground_truth.injected == []
    assert loaded[0].result is not None
    assert loaded[0].result.statuses["overfitting"] == "not_triggered"


def test_read_jsonl_missing_file_raises(tmp_path: pathlib.Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_jsonl(tmp_path / "nonexistent.jsonl")


def test_read_jsonl_invalid_json_raises(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "bad.jsonl"
    p.write_text("{bad json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid JSON"):
        read_jsonl(p)


def _sample_record(
    scen_id: str,
    status: str = "completed",
    error: str | None = None,
    overfit_status: str = "supported",
) -> BenchmarkRecord:
    spec = ScenarioSpec(
        id=scen_id,
        dataset="synthetic",
        model_spec={"algorithm": "decision_tree", "params": {}},
        scenario_class="single_failure",
        injections=[],
        seed=1,
        role="dev",
    )
    gt = GroundTruth(injected=[], impact=0.05, no_effect=False)
    res = ScenarioResult(
        scenario_id=scen_id,
        statuses={"overfitting": overfit_status} if status == "completed" else {},
        status="error" if status == "error" else "completed",
        error=error,
        runtime_s=0.1,
    )
    return BenchmarkRecord(spec=spec, ground_truth=gt, result=res)


def test_resumable_jsonl_handles_partial_trailing_line_and_repeated_ids(
    tmp_path: pathlib.Path,
) -> None:
    p = tmp_path / "resume.jsonl"
    r1 = _sample_record("s1", overfit_status="rejected")
    r1_dup = _sample_record("s1", overfit_status="supported")
    r2_err = _sample_record("s2", status="error", error="timeout")

    append_jsonl_record(r1, p)
    append_jsonl_record(r1_dup, p)
    append_jsonl_record(r2_err, p)
    # Simulate abrupt kill mid-write at trailing line
    with p.open("a", encoding="utf-8") as f:
        f.write('{"spec":{"id":"s3"')

    with pytest.warns(UserWarning, match="Discarding incomplete trailing line"):
        completed, discarded = load_resumable_records(p)

    # s1 kept once (latest), s2 error discarded for retry, trailing partial discarded
    assert [r.spec.id for r in completed] == ["s1"]
    assert completed[0].result is not None
    assert completed[0].result.statuses["overfitting"] == "supported"
    assert discarded == 3

    rewrite_jsonl_atomic(completed, p)
    reloaded = read_benchmark_records(p)
    assert [r.spec.id for r in reloaded] == ["s1"]


def test_resumable_jsonl_rejects_corrupt_interior_line(tmp_path: pathlib.Path) -> None:
    p = tmp_path / "bad_mid.jsonl"
    r1 = _sample_record("s1")
    r2 = _sample_record("s2")
    p.write_text(
        r1.model_dump_json() + "\n{corrupt interior\n" + r2.model_dump_json() + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid record on line 2"):
        load_resumable_records(p)


def test_resumable_jsonl_rejects_complete_invalid_record_on_last_line(
    tmp_path: pathlib.Path,
) -> None:
    p = tmp_path / "bad_schema_last.jsonl"
    r1 = _sample_record("s1")
    # Valid JSON object missing required BenchmarkRecord fields
    p.write_text(
        r1.model_dump_json() + '\n{"unexpected": "schema"}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid record on line 2"):
        load_resumable_records(p)

    # Complete JSON scalar literal on last line is also invalid schema, not truncation
    p_scalar = tmp_path / "bad_scalar_last.jsonl"
    p_scalar.write_text(r1.model_dump_json() + "\n123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid record on line 2"):
        load_resumable_records(p_scalar)


def test_resumable_jsonl_rejects_malformed_complete_trailing_json_and_recovers_truncated(
    tmp_path: pathlib.Path,
) -> None:
    r1 = _sample_record("s1")

    # Malformed complete JSON lines (both newline-terminated and syntactically invalid at EOF)
    for bad_tail in (
        "{bad json}\n",
        "{bad json}",
        '{"spec": {"id": "s2",}',
        '{"spec": {"id": "s2"}\n',
        "not json at all",
    ):
        p_bad = tmp_path / "malformed_last.jsonl"
        p_bad.write_text(r1.model_dump_json() + "\n" + bad_tail, encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid record on line 2"):
            load_resumable_records(p_bad)

    # Genuinely truncated JSON object prefixes at EOF recover clean preceding records
    full_line = r1.model_dump_json()
    for cut in (1, 10, len(full_line) - 1):
        p_trunc = tmp_path / f"trunc_{cut}.jsonl"
        p_trunc.write_text(full_line + "\n" + full_line[:cut], encoding="utf-8")
        with pytest.warns(UserWarning, match="Discarding incomplete trailing line"):
            completed, discarded = load_resumable_records(p_trunc)
        assert [r.spec.id for r in completed] == ["s1"]
        assert discarded == 1
