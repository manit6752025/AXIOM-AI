import hashlib
import io
import json

from axiom.evaluation.jsonl import evaluate_jsonl_stream
from axiom.evaluation.jsonl import create_output_manifest
from axiom.evaluation.store import EvaluationStore


def test_bounded_evaluator_computes_documented_metrics_without_values():
    payload = (
        b'{"prediction":"a b","reference":"a c","split":"test"}\n'
        b'{"prediction":"Answer","reference":"answer","split":"test"}\n'
        b'{"prediction":"ignored","reference":"ignored","split":"train"}\n'
    )

    report = evaluate_jsonl_stream(
        io.BytesIO(payload),
        path="eval.jsonl",
        file_name="eval.jsonl",
        file_size_bytes=len(payload),
        prediction_field="prediction",
        reference_field="reference",
        split_field="split",
        split_value="test",
    )

    assert report["counts"]["valid_samples"] == 2
    assert report["counts"]["filtered_split_rows"] == 1
    assert report["metrics"]["exact_match"] == 0
    assert report["metrics"]["normalized_exact_match"] == 0.5
    assert report["metrics"]["token_f1_micro"] == 2 / 3
    assert report["dataset_manifest"]["sha256"] == hashlib.sha256(payload).hexdigest()
    assert report["dataset_manifest"]["full_content_hashed"] is True
    interval = report["confidence_intervals"]["exact_match"]
    assert 0 <= interval["low"] <= report["metrics"]["exact_match"] <= interval["high"] <= 1
    assert report["confidence_intervals"]["confidence_level"] == 0.95
    assert len(create_output_manifest(report)["sha256"]) == 64
    assert "Answer" not in json.dumps(report)
    assert report["privacy"]["raw_values_persisted"] is False
    assert report["slices"]["coverage"] is None


def test_evaluator_reports_scan_limits_and_fully_hashes_discarded_long_rows():
    payload = b'{"prediction":"' + b"x" * 100 + b'","reference":"x"}\n'
    payload += b'{"prediction":"yes","reference":"yes"}\n'
    report = evaluate_jsonl_stream(
        io.BytesIO(payload),
        path="eval.jsonl",
        file_name="eval.jsonl",
        file_size_bytes=len(payload),
        prediction_field="prediction",
        reference_field="reference",
        max_line_bytes=64,
    )

    assert report["truncated"] is True
    assert report["truncation_reasons"] == ["max_line_bytes"]
    assert report["counts"]["overlong_rows"] == 1
    assert report["counts"]["valid_samples"] == 1
    assert report["dataset_manifest"]["full_content_hashed"] is True
    assert report["dataset_manifest"]["sha256"] == hashlib.sha256(payload).hexdigest()



def test_evaluator_aggregates_privacy_safe_categorical_slices():
    payload = (
        b'{"prediction":"same","reference":"same","segment":"private-cohort-one"}\n'
        b'{"prediction":"wrong","reference":"right","segment":"private-cohort-one"}\n'
        b'{"prediction":"ok","reference":"ok","segment":"private-cohort-two"}\n'
    )
    report = evaluate_jsonl_stream(
        io.BytesIO(payload),
        path="eval.jsonl",
        file_name="eval.jsonl",
        file_size_bytes=len(payload),
        prediction_field="prediction",
        reference_field="reference",
        slice_field="segment",
        min_slice_samples=1,
    )

    slices = report["slices"]
    assert slices["enabled"] is True
    assert slices["field"] == "segment"
    assert slices["max_groups"] == 20
    assert len(slices["groups"]) == 2
    assert all(group["id"].startswith("sha256:") for group in slices["groups"])
    assert all(group["samples"] >= 1 for group in slices["groups"])
    assert slices["identifiers_hashed"] is True
    assert slices["raw_values_returned"] is False
    assert report["counts"]["valid_samples"] == 3
    assert report["counts"]["slice_unavailable_rows"] == 0
    serialized = json.dumps(report)
    assert "private-cohort-one" not in serialized
    assert "private-cohort-two" not in serialized
    assert '"same"' not in serialized
    assert report["privacy"]["raw_values_persisted"] is False


def test_evaluator_bounds_slice_cardinality_and_skips_unsafe_categories():
    payload = (
        b'{"prediction":"a","reference":"a","group":"one"}\n'
        b'{"prediction":"b","reference":"b","group":"two"}\n'
        b'{"prediction":"c","reference":"c","group":"three"}\n'
        b'{"prediction":"d","reference":"d","group":null}\n'
        b'{"prediction":"e","reference":"e","group":["nested"]}\n'
        b'{"prediction":"f","reference":"f","group":"' + b"x" * 257 + b'"}\n'
    )
    report = evaluate_jsonl_stream(
        io.BytesIO(payload),
        path="eval.jsonl",
        file_name="eval.jsonl",
        file_size_bytes=len(payload),
        prediction_field="prediction",
        reference_field="reference",
        slice_field="group",
        max_slices=2,
        min_slice_samples=1,
    )

    assert report["counts"]["valid_samples"] == 6
    assert len(report["slices"]["groups"]) == 2
    assert report["counts"]["slice_overflow_rows"] == 1
    assert report["counts"]["slice_unavailable_rows"] == 3
    assert all(group["samples"] == 1 for group in report["slices"]["groups"])
    assert "nested" not in json.dumps(report)



def test_slice_group_selection_is_deterministic_across_row_order():
    rows = [
        b'{"prediction":"a","reference":"a","group":"one"}\n',
        b'{"prediction":"b","reference":"x","group":"two"}\n',
        b'{"prediction":"c","reference":"c","group":"three"}\n',
    ]
    reports = []
    for payload in (b"".join(rows), b"".join(reversed(rows))):
        reports.append(evaluate_jsonl_stream(
            io.BytesIO(payload),
            path="eval.jsonl",
            file_name="eval.jsonl",
            file_size_bytes=len(payload),
            prediction_field="prediction",
            reference_field="reference",
            slice_field="group",
            max_slices=2,
            min_slice_samples=1,
        ))

    first, reversed_report = reports
    assert first["slices"]["selection_method"] == "lowest_sha256_category_ids"
    assert [group["id"] for group in first["slices"]["groups"]] == [
        group["id"] for group in reversed_report["slices"]["groups"]
    ]
    assert [group["metrics"] for group in first["slices"]["groups"]] == [
        group["metrics"] for group in reversed_report["slices"]["groups"]
    ]
    assert first["counts"]["slice_overflow_rows"] == 1
    assert reversed_report["counts"]["slice_overflow_rows"] == 1


def test_evaluator_suppresses_small_groups_and_reports_disclosure_coverage():
    common_rows = [
        b'{"prediction":"yes","reference":"yes","cohort":"common"}\n'
        for _ in range(5)
    ]
    rare_row = b'{"prediction":"no","reference":"yes","cohort":"rare-private-label"}\n'
    unavailable_row = b'{"prediction":"yes","reference":"yes","cohort":null}\n'
    payload = b"".join(common_rows) + rare_row + unavailable_row

    report = evaluate_jsonl_stream(
        io.BytesIO(payload),
        path="eval.jsonl",
        file_name="eval.jsonl",
        file_size_bytes=len(payload),
        prediction_field="prediction",
        reference_field="reference",
        slice_field="cohort",
    )

    slices = report["slices"]
    assert slices["minimum_group_samples"] == 5
    assert len(slices["groups"]) == 1
    assert slices["groups"][0]["samples"] == 5
    assert slices["suppressed_groups"] == 1
    assert slices["suppressed_group_rows"] == 1
    assert slices["coverage"] == {
        "total_valid_rows": 7,
        "reported_group_rows": 5,
        "suppressed_group_rows": 1,
        "overflow_rows": 0,
        "unavailable_rows": 1,
        "reported_row_coverage": 5 / 7,
        "classified_row_coverage": 6 / 7,
        "source_scan_complete": True,
        "scope": "complete_file",
    }
    encoded = json.dumps(report)
    assert "rare-private-label" not in encoded


def test_slice_coverage_identifies_a_truncated_scan_scope():
    rows = [
        b'{"prediction":"yes","reference":"yes","cohort":"small"}\\n'
        for _ in range(6)
    ]
    payload = b"".join(rows)
    report = evaluate_jsonl_stream(
        io.BytesIO(payload),
        path="eval.jsonl",
        file_name="eval.jsonl",
        file_size_bytes=len(payload),
        prediction_field="prediction",
        reference_field="reference",
        slice_field="cohort",
        max_rows=3,
    )

    assert report["truncated"] is True
    assert report["counts"]["valid_samples"] == 3
    assert report["slices"]["suppressed_groups"] == 1
    assert report["slices"]["coverage"] == {
        "total_valid_rows": 3,
        "reported_group_rows": 0,
        "suppressed_group_rows": 3,
        "overflow_rows": 0,
        "unavailable_rows": 0,
        "reported_row_coverage": 0,
        "classified_row_coverage": 1,
        "source_scan_complete": False,
        "scope": "bounded_scan",
    }


def test_baseline_comparison_rejects_different_slice_disclosure_thresholds():
    from axiom.evaluation.jsonl import BaselineCorpusMismatchError, compare_to_baseline
    import pytest

    payload = b"".join(
        b'{"prediction":"yes","reference":"yes","cohort":"same"}\n'
        for _ in range(5)
    )

    def evaluate(minimum):
        return evaluate_jsonl_stream(
            io.BytesIO(payload),
            path="eval.jsonl",
            file_name="eval.jsonl",
            file_size_bytes=len(payload),
            prediction_field="prediction",
            reference_field="reference",
            slice_field="cohort",
            min_slice_samples=minimum,
        )

    baseline = evaluate(5)
    candidate = evaluate(4)
    with pytest.raises(BaselineCorpusMismatchError) as error:
        compare_to_baseline(
            candidate,
            {"id": "baseline-run", "report": baseline},
            baseline_run_id="baseline-run",
            metric="exact_match",
            regression_tolerance=0,
        )
    assert error.value.reason == "evaluation_configuration_mismatch"


def test_mcp_slice_policy_validates_minimum_group_size():
    import pytest

    from axiom.mcp.server import _validate_evaluation_slice_options

    assert _validate_evaluation_slice_options("cohort", 20, 5, "prediction", "reference") == "cohort"
    with pytest.raises(ValueError, match="Minimum evaluation slice samples"):
        _validate_evaluation_slice_options("cohort", 20, 0, "prediction", "reference")
    with pytest.raises(ValueError, match="Minimum evaluation slice samples"):
        _validate_evaluation_slice_options(None, 20, 10_001, "prediction", "reference")


def test_evaluator_rejects_unbounded_or_ambiguous_slice_configuration():
    payload = b'{"prediction":"a","reference":"a","group":"x"}\n'
    arguments = {
        "path": "eval.jsonl",
        "file_name": "eval.jsonl",
        "file_size_bytes": len(payload),
        "prediction_field": "prediction",
        "reference_field": "reference",
    }
    import pytest

    with pytest.raises(ValueError, match="Maximum evaluation slices"):
        evaluate_jsonl_stream(io.BytesIO(payload), **arguments, slice_field="group", max_slices=101)
    with pytest.raises(ValueError, match="Minimum evaluation slice samples"):
        evaluate_jsonl_stream(io.BytesIO(payload), **arguments, min_slice_samples=0)
    with pytest.raises(ValueError, match="Minimum evaluation slice samples"):
        evaluate_jsonl_stream(io.BytesIO(payload), **arguments, min_slice_samples=10_001)
    with pytest.raises(ValueError, match="distinct"):
        evaluate_jsonl_stream(io.BytesIO(payload), **arguments, slice_field="reference")


def test_evaluation_api_exposes_aggregate_only_slices(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from axiom.api.server import create_app

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "sliced.jsonl").write_text(
        '{"prediction":"good","reference":"good","cohort":"restricted-label"}\n'
        '{"prediction":"bad","reference":"good","cohort":"restricted-label"}\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    with TestClient(create_app()) as client:
        response = client.post("/api/evaluation/runs", json={
            "path": "sliced.jsonl",
            "prediction_field": "prediction",
            "reference_field": "reference",
            "slice_field": "cohort",
            "max_slices": 1,
            "min_slice_samples": 1,
        })
        assert response.status_code == 201, response.text
        report = response.json()["run"]["report"]
        assert report["slices"]["enabled"] is True
        assert report["slices"]["max_groups"] == 1
        assert report["slices"]["groups"][0]["samples"] == 2
        assert "restricted-label" not in json.dumps(response.json())

        invalid = client.post("/api/evaluation/runs", json={
            "path": "sliced.jsonl",
            "prediction_field": "prediction",
            "reference_field": "reference",
            "slice_field": "cohort",
            "max_slices": 101,
        })
        assert invalid.status_code == 422

        invalid_boolean_threshold = client.post("/api/evaluation/runs", json={
            "path": "sliced.jsonl",
            "prediction_field": "prediction",
            "reference_field": "reference",
            "slice_field": "cohort",
            "min_slice_samples": True,
        })
        assert invalid_boolean_threshold.status_code == 422


def test_evaluation_store_is_immutable_except_explicit_deletion(tmp_path):
    store = EvaluationStore(tmp_path)
    run = {"schema_version": 1, "id": "run-one", "report": {"metrics": {"exact_match": 1.0}}}
    store.add(run)
    assert store.get("run-one") == run
    assert store.list_page(limit=1)["runs"] == [run]
    deleted = store.delete("run-one")
    assert deleted == run
    assert store.get("run-one") is None


def test_evaluation_api_persists_runs_compares_baselines_and_deletes(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from axiom.api.server import create_app

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "predictions.jsonl").write_text(
        '{"reference":"yes","baseline":"yes","candidate":"no","split":"test"}\n'
        '{"reference":"same","baseline":"same","candidate":"same","split":"test"}\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    with TestClient(create_app()) as client:
        baseline_response = client.post("/api/evaluation/runs", json={
            "path": "predictions.jsonl",
            "prediction_field": "baseline",
            "reference_field": "reference",
            "split_field": "split",
            "split_value": "test",
            "baseline": True,
        })
        assert baseline_response.status_code == 201, baseline_response.text
        baseline = baseline_response.json()["run"]
        assert baseline["execution_status"] == "precomputed_outputs_only"
        assert baseline["report"]["metrics"]["exact_match"] == 1
        assert baseline["report"]["counts"]["valid_samples"] == 2

        candidate_response = client.post("/api/evaluation/runs", json={
            "path": "predictions.jsonl",
            "prediction_field": "candidate",
            "reference_field": "reference",
            "split_field": "split",
            "split_value": "test",
            "baseline_run_id": baseline["id"],
            "regression_metric": "exact_match",
            "regression_tolerance": 0,
        })
        assert candidate_response.status_code == 201, candidate_response.text
        candidate = candidate_response.json()["run"]
        assert candidate["comparison"]["status"] == "regression"
        assert candidate["comparison"]["delta"] == -0.5
        assert "yes" not in json.dumps(candidate)

        page = client.get("/api/evaluation/runs", params={"limit": 1})
        assert page.status_code == 200
        assert page.json()["total"] == 2
        assert page.json()["has_more"] is True
        assert client.get(f"/api/evaluation/runs/{candidate['id']}").status_code == 200

        traversal = client.post("/api/evaluation/runs", json={
            "path": "../outside.jsonl",
            "prediction_field": "prediction",
            "reference_field": "reference",
        })
        assert traversal.status_code == 400

        deleted = client.delete(f"/api/evaluation/runs/{baseline['id']}")
        assert deleted.status_code == 200
        assert deleted.json()["deleted"]["id"] == baseline["id"]
        assert client.get("/api/evaluation/runs").json()["total"] == 1
