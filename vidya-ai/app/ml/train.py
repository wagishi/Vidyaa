"""
Reproducible training pipeline for Vidya AI's Attendance Risk Prediction model.

IMPORTANT: Because the repository does not yet contain real historical
semester-end shortage outcomes, this script generates a clearly labeled
SYNTHETIC / DEMO dataset. Metrics reported here measure fit on the synthetic
benchmark only and must NOT be interpreted as real-world predictive accuracy.

Leakage prevention:
- For every synthetic student we simulate an observation window (first 10..30
  classes) followed by a separate 30-class future outcome window.
- Input features are computed ONLY from the observation window.
- Target risk labels are computed ONLY from the subsequent 30 future classes
  (never passed into features).
- One row per student is placed in either train or test (stratified split).
"""

from datetime import datetime, timezone
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.ml.features import (
    FEATURE_NAMES,
    compute_features_from_statuses,
    feature_dict_to_vector,
)


RANDOM_SEED = 42
CLASS_LABELS = ["Low", "Medium", "High"]
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "attendance_risk_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"


def assign_risk_label(future_attendance_pct: float) -> str:
    """Map future-window attendance percentage to a risk category."""
    if future_attendance_pct < 75.0:
        return "High"
    if future_attendance_pct < 85.0:
        return "Medium"
    return "Low"


def generate_synthetic_dataset(
    n_students: int = 1200,
    future_window: int = 30,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Generate a reproducible SYNTHETIC/DEMO dataset with strict temporal cutoff.

    Returns (X_dataframe, y_series).
    """
    rng = np.random.default_rng(seed)
    rows: list[list[float]] = []
    labels: list[str] = []

    archetypes = ["consistent", "borderline", "declining", "recovering", "at_risk"]
    archetype_probs = [0.28, 0.27, 0.15, 0.10, 0.20]

    for _ in range(n_students):
        obs_len = int(rng.integers(15, 36))
        total_len = obs_len + future_window
        archetype = rng.choice(archetypes, p=archetype_probs)

        statuses: list[str] = []
        for day_idx in range(total_len):
            progress = day_idx / max(total_len - 1, 1)
            if archetype == "consistent":
                p_present = float(rng.uniform(0.90, 0.98))
            elif archetype == "borderline":
                p_present = float(rng.uniform(0.76, 0.84))
            elif archetype == "declining":
                p_present = max(0.45, 0.90 - 0.35 * progress + float(rng.normal(0, 0.03)))
            elif archetype == "recovering":
                p_present = min(0.94, 0.62 + 0.30 * progress + float(rng.normal(0, 0.03)))
            else:  # at_risk
                p_present = float(rng.uniform(0.48, 0.71))

            p_present = float(np.clip(p_present, 0.05, 0.99))
            statuses.append("present" if rng.random() < p_present else "absent")

        # Strict temporal split: features from past/current, label from future
        observed_statuses = statuses[:obs_len]
        future_statuses = statuses[obs_len:]

        features = compute_features_from_statuses(observed_statuses)
        future_pct = (
            sum(1 for s in future_statuses if s == "present") / len(future_statuses)
        ) * 100.0

        rows.append(feature_dict_to_vector(features))
        labels.append(assign_risk_label(future_pct))

    X = pd.DataFrame(rows, columns=FEATURE_NAMES)
    y = pd.Series(labels, name="risk_category")
    return X, y


def _evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    preds = model.predict(X_test)
    report = classification_report(
        y_test,
        preds,
        labels=CLASS_LABELS,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, preds, labels=CLASS_LABELS).tolist()

    return {
        "precision_macro": round(
            float(precision_score(y_test, preds, average="macro", zero_division=0)), 4
        ),
        "recall_macro": round(
            float(recall_score(y_test, preds, average="macro", zero_division=0)), 4
        ),
        "f1_macro": round(
            float(f1_score(y_test, preds, average="macro", zero_division=0)), 4
        ),
        "per_class": {
            label: {
                "precision": round(float(report[label]["precision"]), 4),
                "recall": round(float(report[label]["recall"]), 4),
                "f1_score": round(float(report[label]["f1-score"]), 4),
                "support": int(report[label]["support"]),
            }
            for label in CLASS_LABELS
        },
        "confusion_matrix": cm,
        "labels": CLASS_LABELS,
    }


def train_and_save(
    output_dir: Path | None = None,
    n_students: int = 1200,
    seed: int = RANDOM_SEED,
) -> dict:
    """Train baseline and candidate models, save the best pipeline and metrics."""
    target_dir = output_dir or ARTIFACTS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    model_path = target_dir / MODEL_PATH.name
    metrics_path = target_dir / METRICS_PATH.name

    X, y = generate_synthetic_dataset(n_students=n_students, seed=seed)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=seed,
    )

    candidates: dict[str, Pipeline] = {
        "baseline_dummy_most_frequent": Pipeline(
            [("clf", DummyClassifier(strategy="most_frequent"))]
        ),
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            [
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=150,
                        max_depth=8,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                )
            ]
        ),
    }

    evaluation_results: dict[str, dict] = {}
    trained_models: dict[str, Pipeline] = {}

    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        trained_models[name] = pipeline
        evaluation_results[name] = _evaluate_model(pipeline, X_test, y_test)

    # Select best non-baseline model by macro F1-score
    selectable = [k for k in candidates if k != "baseline_dummy_most_frequent"]
    best_model_name = max(
        selectable,
        key=lambda k: evaluation_results[k]["f1_macro"],
    )
    best_pipeline = trained_models[best_model_name]

    bundle = {
        "model": best_pipeline,
        "model_name": best_model_name,
        "feature_names": FEATURE_NAMES,
        "class_labels": CLASS_LABELS,
        "is_synthetic_demo_model": True,
        "random_seed": seed,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(bundle, model_path)

    metadata = {
        "is_synthetic_demo_model": True,
        "warning": (
            "Trained on synthetic/demo attendance sequences with no real historical "
            "outcomes. Do not claim real-world predictive accuracy."
        ),
        "target_definition": {
            "High": "future_attendance_pct < 75.0",
            "Medium": "75.0 <= future_attendance_pct < 85.0",
            "Low": "future_attendance_pct >= 85.0",
        },
        "dataset": {
            "total_students": int(len(X)),
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "class_distribution": {
                label: int((y == label).sum()) for label in CLASS_LABELS
            },
            "feature_names": FEATURE_NAMES,
            "random_seed": seed,
        },
        "selected_model": best_model_name,
        "models": evaluation_results,
    }
    metrics_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    result = train_and_save()
    print(f"Selected model: {result['selected_model']}")
    print("Model comparison (macro averages on SYNTHETIC/DEMO test split):")
    for model_name, metrics in result["models"].items():
        print(
            f"  - {model_name}: "
            f"precision={metrics['precision_macro']:.4f}, "
            f"recall={metrics['recall_macro']:.4f}, "
            f"f1={metrics['f1_macro']:.4f}, "
            f"confusion_matrix={metrics['confusion_matrix']}"
        )
    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved metrics to: {METRICS_PATH}")
