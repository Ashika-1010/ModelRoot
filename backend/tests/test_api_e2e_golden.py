"""End-to-end HTTP flow test running the Golden Demo dataset via TestClient + Worker (M28)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.worker import Worker


@pytest.mark.e2e
def test_golden_demo_full_http_flow(tmp_path: Path) -> None:
    """Execute upload -> enqueue -> worker -> status -> hypotheses -> experiment -> report."""
    from modelroot_bench.golden_demo import generate_golden_demo_data

    golden = generate_golden_demo_data(seed=0)
    csv_path = tmp_path / "golden_demo.csv"
    golden.df_train.to_csv(csv_path, index=False)

    db_url = f"sqlite:///{(tmp_path / 'golden_e2e.db').resolve().as_posix()}"
    app = create_app(
        database_url=db_url,
        storage_dir=tmp_path / "storage",
        run_db_migrations=True,
    )
    with TestClient(app) as client:
        up = client.post(
            "/api/v1/datasets",
            files={"file": ("golden_demo.csv", csv_path.read_bytes(), "text/csv")},
        )
        assert up.status_code == 201, up.text
        ds_id = up.json()["dataset_id"]

        create = client.post(
            "/api/v1/analyses",
            json={
                "dataset_id": ds_id,
                "target": "churn",
                "positive_class": "1",
                "model_spec": {
                    "algorithm": "decision_tree",
                    "params": {"max_depth": 8},
                },
                "primary_metric": "roc_auc",
                "seed": 0,
                "budget_s": 120.0,
                "explain": True,
            },
        )
        assert create.status_code == 202, create.text
        analysis_id = create.json()["analysis_id"]

        state = app.state.modelroot
        worker = Worker(state.session_factory, state.storage, job_timeout_s=180.0)
        assert worker.run_until_empty() == [analysis_id]

        status = client.get(f"/api/v1/analyses/{analysis_id}")
        assert status.status_code == 200
        body = status.json()
        assert body["status"] == "completed"
        assert body["summary"] is not None

        hyps = client.get(f"/api/v1/analyses/{analysis_id}/hypotheses")
        assert hyps.status_code == 200
        hyp_list = hyps.json()
        assert len(hyp_list) >= 3

        report_json = client.get(f"/api/v1/analyses/{analysis_id}/report?format=json")
        assert report_json.status_code == 200
        full_result = report_json.json()
        assert full_result["experiments"], "Expected at least one experiment result"
        first_spec_id = full_result["experiments"][0]["spec_id"]

        exp_resp = client.get(f"/api/v1/analyses/{analysis_id}/experiments/{first_spec_id}")
        assert exp_resp.status_code == 200
        assert exp_resp.json()["spec_id"] == first_spec_id

        report_html = client.get(f"/api/v1/analyses/{analysis_id}/report?format=html")
        assert report_html.status_code == 200
        assert "text/html" in report_html.headers["content-type"]

        report_md = client.get(f"/api/v1/analyses/{analysis_id}/report?format=md")
        assert report_md.status_code == 200
        assert "text/markdown" in report_md.headers["content-type"]
