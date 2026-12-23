"""Integration tests for ModelRoot FastAPI endpoints (M28)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.db.models import AnalysisRow
from app.main import create_app
from app.security.rate_limit import TokenBucketRateLimiter
from app.worker import Worker
from modelroot.data.loader import Limits


@pytest.fixture()
def api_client(tmp_path: Path) -> Iterator[TestClient]:
    """Yield a ``TestClient`` backed by an isolated SQLite DB and storage dir."""
    db_url = f"sqlite:///{(tmp_path / 'api_test.db').resolve().as_posix()}"
    app = create_app(
        database_url=db_url,
        storage_dir=tmp_path / "storage",
        run_db_migrations=True,
        upload_limits=Limits(max_file_bytes=200_000, max_rows=5000, max_cols=30, min_rows=10),
        rate_limiter=TokenBucketRateLimiter(capacity=100.0, refill_per_second=10.0),
        max_concurrent_jobs=2,
        benchmark_results_path=tmp_path / "nonexistent_results.json",
    )
    with TestClient(app) as client:
        yield client


def _assert_error_envelope(resp: Any, expected_status: int, expected_code: str) -> dict[str, Any]:
    assert resp.status_code == expected_status, resp.text
    body = resp.json()
    assert "error" in body
    assert body["error"]["code"] == expected_code
    assert isinstance(body["error"]["message"], str) and body["error"]["message"]
    return body


def _upload_sample(client: TestClient, sample_csv_path: Path, name: str = "sample.csv") -> str:
    resp = client.post(
        "/api/v1/datasets",
        files={"file": (name, sample_csv_path.read_bytes(), "text/csv")},
    )
    assert resp.status_code == 201, resp.text
    data = resp.json()
    assert data["dataset_id"]
    assert data["n_rows"] == 120
    assert data["n_cols"] == 5
    assert data["profile"] is not None
    return str(data["dataset_id"])


def test_health_and_meta_endpoints(api_client: TestClient, tmp_path: Path) -> None:
    health = api_client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["database"] == "ok"

    # CORS is disabled by default.
    assert "access-control-allow-origin" not in {k.lower() for k in health.headers}

    specs = api_client.get("/api/v1/model-specs")
    assert specs.status_code == 200
    algos = {item["algorithm"] for item in specs.json()}
    assert {"logistic_regression", "decision_tree", "random_forest"}.issubset(algos)

    meth = api_client.get("/api/v1/methodology")
    assert meth.status_code == 200
    meth_body = meth.json()
    assert meth_body["rule_set_version"] == "1.0"
    assert "IM-D1" in meth_body["rules"]

    # Missing benchmark results returns explicit empty state (never thresholds).
    bench_empty = api_client.get("/api/v1/benchmark/results")
    assert bench_empty.status_code == 200
    assert bench_empty.json() == {"available": False, "source": None, "results": None}

    # Explicit thresholds artifact must never be served as benchmark results.
    thresholds_file = tmp_path / "thresholds_v2.json"
    thresholds_file.write_text(
        json.dumps({"frozen_hash": "abc", "thresholds": {"delta_min": 0.02}}),
        encoding="utf-8",
    )
    api_client.app.state.modelroot.benchmark_results_path = thresholds_file  # type: ignore[attr-defined]
    bench_skip = api_client.get("/api/v1/benchmark/results")
    assert bench_skip.status_code == 200
    assert bench_skip.json()["available"] is False

    # Valid RESULTS.json artifact is served cleanly.
    results_file = tmp_path / "RESULTS.json"
    results_file.write_text(json.dumps({"headline": {"f1": 0.85}}), encoding="utf-8")
    api_client.app.state.modelroot.benchmark_results_path = results_file  # type: ignore[attr-defined]
    bench_ok = api_client.get("/api/v1/benchmark/results")
    assert bench_ok.status_code == 200
    assert bench_ok.json() == {
        "available": True,
        "source": "RESULTS.json",
        "results": {"headline": {"f1": 0.85}},
    }


def test_cors_enabled_only_when_configured(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'cors.db').resolve().as_posix()}"
    app = create_app(
        database_url=db_url,
        storage_dir=tmp_path / "storage",
        run_db_migrations=True,
        cors_origins=["http://localhost:5173"],
    )
    with TestClient(app) as client:
        resp = client.get("/health", headers={"Origin": "http://localhost:5173"})
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_dataset_crud_and_active_delete_guard(
    api_client: TestClient,
    sample_csv_path: Path,
) -> None:
    _assert_error_envelope(api_client.get("/api/v1/datasets/missing-id"), 404, "NOT_FOUND")
    _assert_error_envelope(api_client.delete("/api/v1/datasets/missing-id"), 404, "NOT_FOUND")

    ds_id = _upload_sample(api_client, sample_csv_path)
    cur_ds_id = _upload_sample(api_client, sample_csv_path, name="current.csv")

    fetched = api_client.get(f"/api/v1/datasets/{ds_id}")
    assert fetched.status_code == 200
    assert fetched.json()["dataset_id"] == ds_id

    # Enqueue job referencing both ds_id and cur_ds_id.
    create_resp = api_client.post(
        "/api/v1/analyses",
        json={
            "dataset_id": ds_id,
            "current_dataset_id": cur_ds_id,
            "target": "target",
            "positive_class": "1",
            "model_spec": {"algorithm": "logistic_regression", "params": {"max_iter": 200}},
            "primary_metric": "roc_auc",
        },
    )
    assert create_resp.status_code == 202, create_resp.text
    analysis_id = create_resp.json()["analysis_id"]

    # Both primary and current dataset deletion must be rejected while active.
    _assert_error_envelope(api_client.delete(f"/api/v1/datasets/{ds_id}"), 409, "DATASET_IN_USE")
    _assert_error_envelope(
        api_client.delete(f"/api/v1/datasets/{cur_ds_id}"),
        409,
        "DATASET_IN_USE",
    )
    # Active analysis cannot be deleted while queued/running.
    _assert_error_envelope(
        api_client.delete(f"/api/v1/analyses/{analysis_id}"),
        409,
        "ANALYSIS_ACTIVE",
    )


def test_analysis_rejects_raw_data_path_and_enforces_concurrency_cap(
    api_client: TestClient,
    sample_csv_path: Path,
) -> None:
    ds_id = _upload_sample(api_client, sample_csv_path)

    # Raw filesystem path field must be rejected (extra="forbid").
    bad_req = api_client.post(
        "/api/v1/analyses",
        json={
            "dataset_id": ds_id,
            "data_path": str(sample_csv_path),
            "target": "target",
            "positive_class": "1",
            "model_spec": {"algorithm": "logistic_regression", "params": {}},
        },
    )
    _assert_error_envelope(bad_req, 422, "VALIDATION_ERROR")

    _assert_error_envelope(
        api_client.post(
            "/api/v1/analyses",
            json={
                "dataset_id": "nonexistent",
                "target": "target",
                "positive_class": "1",
                "model_spec": {"algorithm": "logistic_regression", "params": {}},
            },
        ),
        404,
        "NOT_FOUND",
    )

    body = {
        "dataset_id": ds_id,
        "target": "target",
        "positive_class": "1",
        "model_spec": {"algorithm": "logistic_regression", "params": {"max_iter": 200}},
        "primary_metric": "roc_auc",
    }
    assert api_client.post("/api/v1/analyses", json=body).status_code == 202
    assert api_client.post("/api/v1/analyses", json=body).status_code == 202
    third = api_client.post("/api/v1/analyses", json=body)
    _assert_error_envelope(third, 429, "TOO_MANY_CONCURRENT_JOBS")


def test_analysis_lifecycle_subresources_explanations_reports_and_errors(
    api_client: TestClient,
    sample_csv_path: Path,
) -> None:
    ds_id = _upload_sample(api_client, sample_csv_path)

    create_resp = api_client.post(
        "/api/v1/analyses",
        json={
            "dataset_id": ds_id,
            "target": "target",
            "positive_class": "1",
            "model_spec": {"algorithm": "logistic_regression", "params": {"max_iter": 200}},
            "primary_metric": "roc_auc",
            "seed": 42,
            "explain": False,
        },
    )
    assert create_resp.status_code == 202
    analysis_id = create_resp.json()["analysis_id"]

    # Before completion: all sub-resources return 409 NOT_FINISHED.
    _assert_error_envelope(
        api_client.get(f"/api/v1/analyses/{analysis_id}/hypotheses"),
        409,
        "NOT_FINISHED",
    )
    _assert_error_envelope(
        api_client.get(f"/api/v1/analyses/{analysis_id}/hypotheses/h1-overfitting"),
        409,
        "NOT_FINISHED",
    )
    _assert_error_envelope(
        api_client.get(f"/api/v1/analyses/{analysis_id}/experiments/exp-1"),
        409,
        "NOT_FINISHED",
    )
    _assert_error_envelope(
        api_client.post(
            f"/api/v1/analyses/{analysis_id}/explanations",
            json={"provider": "template"},
        ),
        409,
        "NOT_FINISHED",
    )
    _assert_error_envelope(
        api_client.get(f"/api/v1/analyses/{analysis_id}/report?format=html"),
        409,
        "NOT_FINISHED",
    )

    # Execute via M27 Worker.
    state = api_client.app.state.modelroot  # type: ignore[attr-defined]
    worker = Worker(state.session_factory, state.storage, job_timeout_s=120.0)
    assert worker.run_until_empty() == [analysis_id]

    status_resp = api_client.get(f"/api/v1/analyses/{analysis_id}")
    assert status_resp.status_code == 200
    status_body = status_resp.json()
    assert status_body["status"] == "completed"
    assert status_body["summary"] is not None
    orig_hash = status_body["summary"]["reproducibility_hash"]

    # Hypotheses & single hypothesis.
    hyps_resp = api_client.get(f"/api/v1/analyses/{analysis_id}/hypotheses")
    assert hyps_resp.status_code == 200
    hyps = hyps_resp.json()
    assert len(hyps) > 0
    first_hid = hyps[0]["id"]
    orig_verdicts = [(h["id"], h["status"], h["priority_rank"]) for h in hyps]

    one_hyp = api_client.get(f"/api/v1/analyses/{analysis_id}/hypotheses/{first_hid}")
    assert one_hyp.status_code == 200
    assert one_hyp.json()["id"] == first_hid
    _assert_error_envelope(
        api_client.get(f"/api/v1/analyses/{analysis_id}/hypotheses/does-not-exist"),
        404,
        "NOT_FOUND",
    )

    # Missing experiment returns 404.
    _assert_error_envelope(
        api_client.get(f"/api/v1/analyses/{analysis_id}/experiments/missing-exp"),
        404,
        "NOT_FOUND",
    )

    # LLM explanation provider returns 422 LLM_NOT_ENABLED.
    _assert_error_envelope(
        api_client.post(
            f"/api/v1/analyses/{analysis_id}/explanations",
            json={"provider": "llm"},
        ),
        422,
        "LLM_NOT_ENABLED",
    )

    # Template explanation generates missing ones without altering verdicts/hash.
    expl_gen = api_client.post(
        f"/api/v1/analyses/{analysis_id}/explanations",
        json={"provider": "template"},
    )
    assert expl_gen.status_code == 200
    gen_body = expl_gen.json()
    assert gen_body["provider"] == "template"
    assert gen_body["reused_count"] == 0
    assert gen_body["generated_count"] > 0
    assert [
        (h["id"], h["status"], h["priority_rank"]) for h in gen_body["hypotheses"]
    ] == orig_verdicts

    after_hash = api_client.get(f"/api/v1/analyses/{analysis_id}").json()["summary"][
        "reproducibility_hash"
    ]
    assert after_hash == orig_hash

    # Second call reuses existing explanations.
    expl_reuse = api_client.post(
        f"/api/v1/analyses/{analysis_id}/explanations",
        json={"provider": "template"},
    )
    assert expl_reuse.status_code == 200
    assert expl_reuse.json()["generated_count"] == 0
    assert expl_reuse.json()["reused_count"] == len(hyps)

    # Raw reports with proper Content-Type headers.
    r_html = api_client.get(f"/api/v1/analyses/{analysis_id}/report?format=html")
    assert r_html.status_code == 200
    assert "text/html" in r_html.headers["content-type"]
    assert "<html" in r_html.text.lower()

    r_md = api_client.get(f"/api/v1/analyses/{analysis_id}/report?format=md")
    assert r_md.status_code == 200
    assert "text/markdown" in r_md.headers["content-type"]
    assert "#" in r_md.text

    r_json = api_client.get(f"/api/v1/analyses/{analysis_id}/report?format=json")
    assert r_json.status_code == 200
    assert "application/json" in r_json.headers["content-type"]
    assert r_json.json()["reproducibility_hash"] == orig_hash

    _assert_error_envelope(
        api_client.get(f"/api/v1/analyses/{analysis_id}/report?format=pdf"),
        422,
        "INVALID_FORMAT",
    )

    # Verify completed analysis & dataset can now be deleted cleanly.
    assert api_client.delete(f"/api/v1/datasets/{ds_id}").status_code == 200
    assert api_client.delete(f"/api/v1/analyses/{analysis_id}").status_code == 200
    with state.session_factory() as session:
        assert session.get(AnalysisRow, analysis_id) is None
