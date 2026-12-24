from datetime import date, timedelta
from types import SimpleNamespace

import pytest

from app.ml.features import compute_features_from_statuses
from app.ml.predictor import (
    ModelNotAvailableError,
    clear_model_cache,
    load_model_bundle,
    predict_attendance_risk,
)
from app.ml.train import assign_risk_label, train_and_save
from tests.conftest import login_headers


@pytest.fixture(scope="module")
def trained_model_dir(tmp_path_factory):
    model_dir = tmp_path_factory.mktemp("ml_artifacts")
    metadata = train_and_save(output_dir=model_dir, n_students=600, seed=42)
    return model_dir, metadata


def _make_records(statuses: list[str]) -> list[SimpleNamespace]:
    start = date.today() - timedelta(days=len(statuses))
    return [
        SimpleNamespace(date=start + timedelta(days=i), status=s)
        for i, s in enumerate(statuses)
    ]


def test_risk_label_assignment():
    assert assign_risk_label(74.9) == "High"
    assert assign_risk_label(75.0) == "Medium"
    assert assign_risk_label(84.99) == "Medium"
    assert assign_risk_label(85.0) == "Low"
    assert assign_risk_label(100.0) == "Low"


def test_feature_computation_and_invalid_inputs():
    features = compute_features_from_statuses(
        ["present", "present", "absent", "absent", "absent"]
    )
    assert features["total_classes"] == 5.0
    assert features["classes_attended"] == 2.0
    assert features["classes_missed"] == 3.0
    assert features["attendance_percentage"] == 40.0
    assert features["consecutive_absences"] == 3.0
    assert features["max_consecutive_absences"] == 3.0

    with pytest.raises(ValueError):
        compute_features_from_statuses([])

    with pytest.raises(ValueError):
        compute_features_from_statuses(["present", "unknown_status"])


def test_model_loading_and_missing_model(trained_model_dir, tmp_path):
    model_dir, _ = trained_model_dir
    clear_model_cache()
    bundle = load_model_bundle(model_dir / "attendance_risk_model.joblib")
    assert bundle["is_synthetic_demo_model"] is True
    assert bundle["model_name"] in {"logistic_regression", "random_forest"}

    with pytest.raises(ModelNotAvailableError):
        load_model_bundle(tmp_path / "does_not_exist.joblib")


def test_prediction_valid_and_edge_cases(trained_model_dir):
    model_dir, _ = trained_model_dir
    model_path = model_dir / "attendance_risk_model.joblib"

    # Consistent high-attendance student (absences spread out, not trailing)
    high_attendance = _make_records(
        ["present"] * 10 + ["absent"] + ["present"] * 12 + ["absent"] + ["present"] * 6
    )
    low_risk = predict_attendance_risk(high_attendance, model_path=model_path)
    assert low_risk["risk_category"] == "Low"
    assert low_risk["confidence"] is not None
    assert 0.0 <= low_risk["risk_probability"] <= 1.0
    assert set(low_risk["class_probabilities"].keys()) == {"Low", "Medium", "High"}

    poor_attendance = _make_records(["present"] * 8 + ["absent"] * 12)
    high_risk = predict_attendance_risk(poor_attendance, model_path=model_path)
    assert high_risk["risk_category"] == "High"
    assert high_risk["consecutive_absences"] == 12
    assert high_risk["risk_probability"] > low_risk["risk_probability"]

    # Empty records
    empty = predict_attendance_risk([], model_path=model_path)
    assert empty["risk_category"] == "Insufficient Data"
    assert empty["risk_probability"] is None
    assert empty["confidence"] is None

    # All invalid statuses
    invalid_only = _make_records(["maybe", "", None])
    invalid_res = predict_attendance_risk(invalid_only, model_path=model_path)
    assert invalid_res["risk_category"] == "Insufficient Data"
    assert invalid_res["ignored_invalid_records"] == 3

    # Mixed valid and invalid statuses
    mixed = _make_records(["present"] * 10 + ["unknown_value", "absent"])
    mixed_res = predict_attendance_risk(mixed, model_path=model_path)
    assert mixed_res["total_classes"] == 11
    assert mixed_res["ignored_invalid_records"] == 1


def test_training_reproducibility(tmp_path):
    run1 = train_and_save(output_dir=tmp_path / "run1", n_students=300, seed=123)
    run2 = train_and_save(output_dir=tmp_path / "run2", n_students=300, seed=123)

    assert run1["selected_model"] == run2["selected_model"]
    assert run1["models"] == run2["models"]
    assert run1["dataset"] == run2["dataset"]


def test_analytics_endpoint_response_and_authorization(
    client, seeded_data, trained_model_dir, monkeypatch
):
    model_dir, _ = trained_model_dir
    import app.ml.predictor as predictor_module

    monkeypatch.setattr(
        predictor_module,
        "MODEL_PATH",
        model_dir / "attendance_risk_model.joblib",
    )
    # Also ensure default arg on predict_attendance_risk points to our temp model
    monkeypatch.setattr(
        "app.api.analytics.predict_attendance_risk",
        lambda records: predictor_module.predict_attendance_risk(
            records, model_path=model_dir / "attendance_risk_model.joblib"
        ),
    )

    own = seeded_data["student_with_records"]
    other = seeded_data["student_no_records"]
    pw = seeded_data["password"]

    # Unauthenticated -> 401
    assert client.get(f"/api/analytics/attendance-risk/{own.id}").status_code == 401

    # Student accessing self -> 200; accessing other -> 403
    student_headers = login_headers(client, "student_rahul", pw)
    res_self = client.get(
        f"/api/analytics/attendance-risk/{own.id}", headers=student_headers
    )
    assert res_self.status_code == 200
    body = res_self.json()
    for key in (
        "student_id",
        "student_name",
        "class_name",
        "attendance_percentage",
        "risk_category",
        "risk_probability",
        "confidence",
        "main_factors",
        "recommendation",
        "is_synthetic_demo_model",
    ):
        assert key in body
    assert body["student_id"] == own.id
    assert body["is_synthetic_demo_model"] is True
    assert (
        client.get(
            f"/api/analytics/attendance-risk/{other.id}", headers=student_headers
        ).status_code
        == 403
    )

    # Parent accessing own child -> 200; accessing other child -> 403
    parent_headers = login_headers(client, "parent_rahul", pw)
    assert (
        client.get(
            f"/api/analytics/attendance-risk/{own.id}", headers=parent_headers
        ).status_code
        == 200
    )
    assert (
        client.get(
            f"/api/analytics/attendance-risk/{other.id}", headers=parent_headers
        ).status_code
        == 403
    )

    # Teacher / Principal -> 200 on both, 404 on missing student
    teacher_headers = login_headers(client, "teacher_sharma", pw)
    res_no_data = client.get(
        f"/api/analytics/attendance-risk/{other.id}", headers=teacher_headers
    )
    assert res_no_data.status_code == 200
    assert res_no_data.json()["risk_category"] == "Insufficient Data"

    principal_headers = login_headers(client, "principal_mehta", pw)
    assert (
        client.get(
            "/api/analytics/attendance-risk/99999", headers=principal_headers
        ).status_code
        == 404
    )
