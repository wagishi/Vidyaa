from collections.abc import Sequence
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from app.ml.features import (
    AttendanceLike,
    FEATURE_NAMES,
    extract_features_from_records,
    feature_dict_to_vector,
)
from app.ml.train import MODEL_PATH


_MODEL_CACHE: dict[str, Any] = {}


class ModelNotAvailableError(RuntimeError):
    """Raised when the trained ML model artifact cannot be loaded safely."""


def load_model_bundle(model_path: Path = MODEL_PATH) -> dict[str, Any]:
    """Load and cache the saved scikit-learn pipeline bundle safely."""
    resolved = str(model_path.resolve())
    if resolved in _MODEL_CACHE:
        return _MODEL_CACHE[resolved]

    if not model_path.exists():
        raise ModelNotAvailableError(
            f"Attendance risk model not found at {model_path}. "
            "Run `python -m app.ml.train` first."
        )

    try:
        bundle = joblib.load(model_path)
    except Exception as exc:
        raise ModelNotAvailableError(
            f"Failed to load attendance risk model from {model_path}: {exc}"
        ) from exc

    required_keys = {"model", "model_name", "feature_names", "class_labels"}
    if not isinstance(bundle, dict) or not required_keys.issubset(bundle.keys()):
        raise ModelNotAvailableError("Saved model bundle is missing required metadata.")

    _MODEL_CACHE[resolved] = bundle
    return bundle


def clear_model_cache() -> None:
    """Clear the in-memory model cache (useful in tests)."""
    _MODEL_CACHE.clear()


def _identify_main_factors(features: dict[str, float]) -> list[str]:
    factors: list[str] = []
    pct = features["attendance_percentage"]
    trend = features["recent_trend"]
    streak = int(features["consecutive_absences"])
    max_streak = int(features["max_consecutive_absences"])
    missed = int(features["classes_missed"])
    total = int(features["total_classes"])

    if pct < 75.0:
        factors.append(f"Overall attendance ({pct:.1f}%) is below the 75% threshold.")
    elif pct < 85.0:
        factors.append(f"Overall attendance ({pct:.1f}%) is in the borderline 75–85% range.")
    else:
        factors.append(f"Overall attendance ({pct:.1f}%) is consistently above 85%.")

    if trend <= -10.0:
        factors.append(
            f"Recent 7-class attendance dropped by {abs(trend):.1f} points compared to overall average."
        )
    elif trend >= 10.0:
        factors.append(
            f"Recent 7-class attendance improved by {trend:.1f} points compared to overall average."
        )

    if streak >= 2:
        factors.append(f"Currently on a streak of {streak} consecutive absences.")
    elif max_streak >= 3:
        factors.append(f"Had a previous streak of {max_streak} consecutive absences.")

    if missed > 0 and total > 0:
        factors.append(f"Missed {missed} out of {total} recorded classes.")

    return factors


def _build_recommendation(risk_category: str, features: dict[str, float]) -> str:
    if risk_category == "High":
        return (
            "Schedule a check-in with the student and parent/guardian, review reasons "
            "for recent absences, and create a weekly attendance recovery plan to stay "
            "above 75%."
        )
    if risk_category == "Medium":
        if features["recent_trend"] < 0:
            return (
                "Monitor attendance closely over the next two weeks and send a gentle "
                "reminder before the recent decline pushes attendance below 75%."
            )
        return (
            "Keep tracking weekly attendance and encourage consistent participation to "
            "move comfortably into the Low-risk range (85%+)."
        )
    return (
        "Maintain current attendance habits; no intervention needed right now."
    )


def predict_attendance_risk(
    records: Sequence[AttendanceLike],
    model_path: Path = MODEL_PATH,
) -> dict[str, Any]:
    """
    Compute attendance features from DB records and predict risk category.

    Handles empty or wholly invalid attendance data safely without fabricating
    predictions.
    """
    features, ignored_invalid_count = extract_features_from_records(records)

    if features is None:
        reason = (
            "No valid attendance records available yet."
            if ignored_invalid_count == 0
            else f"All {ignored_invalid_count} attendance record(s) had invalid status values."
        )
        return {
            "attendance_percentage": 0.0,
            "total_classes": 0,
            "classes_attended": 0,
            "classes_missed": 0,
            "recent_attendance_percentage": 0.0,
            "recent_trend": 0.0,
            "consecutive_absences": 0,
            "max_consecutive_absences": 0,
            "ignored_invalid_records": ignored_invalid_count,
            "risk_category": "Insufficient Data",
            "risk_probability": None,
            "confidence": None,
            "class_probabilities": None,
            "main_factors": [reason],
            "recommendation": "Record at least a few valid class sessions before assessing risk.",
            "model_name": None,
            "is_synthetic_demo_model": True,
        }

    bundle = load_model_bundle(model_path)
    model = bundle["model"]
    vector = feature_dict_to_vector(features)
    X_input = pd.DataFrame([vector], columns=FEATURE_NAMES)

    predicted_label = str(model.predict(X_input)[0])
    proba = model.predict_proba(X_input)[0]
    classes = [str(c) for c in model.classes_]
    prob_map = {label: round(float(p), 4) for label, p in zip(classes, proba)}

    high_risk_prob = prob_map.get("High")
    confidence = prob_map.get(predicted_label)

    factors = _identify_main_factors(features)
    if ignored_invalid_count > 0:
        factors.append(
            f"Ignored {ignored_invalid_count} record(s) with unrecognized status values."
        )

    return {
        "attendance_percentage": features["attendance_percentage"],
        "total_classes": int(features["total_classes"]),
        "classes_attended": int(features["classes_attended"]),
        "classes_missed": int(features["classes_missed"]),
        "recent_attendance_percentage": features["recent_attendance_percentage"],
        "recent_trend": features["recent_trend"],
        "consecutive_absences": int(features["consecutive_absences"]),
        "max_consecutive_absences": int(features["max_consecutive_absences"]),
        "ignored_invalid_records": ignored_invalid_count,
        "risk_category": predicted_label,
        "risk_probability": high_risk_prob,
        "confidence": confidence,
        "class_probabilities": prob_map,
        "main_factors": factors,
        "recommendation": _build_recommendation(predicted_label, features),
        "model_name": str(bundle["model_name"]),
        "is_synthetic_demo_model": bool(bundle.get("is_synthetic_demo_model", True)),
    }

