from collections.abc import Sequence
from datetime import date
from typing import Protocol


FEATURE_NAMES: list[str] = [
    "attendance_percentage",
    "total_classes",
    "classes_attended",
    "classes_missed",
    "recent_attendance_percentage",
    "recent_trend",
    "consecutive_absences",
    "max_consecutive_absences",
]

RECENT_WINDOW_SIZE = 7
VALID_STATUSES = {"present", "absent"}


class AttendanceLike(Protocol):
    date: date
    status: str | None


def normalize_status(raw_status: str | None) -> str | None:
    """Return 'present' or 'absent', or None if the status is invalid/empty."""
    if raw_status is None:
        return None
    cleaned = raw_status.strip().lower()
    if cleaned in VALID_STATUSES:
        return cleaned
    return None


def compute_features_from_statuses(statuses: Sequence[str]) -> dict[str, float]:
    """
    Calculate ML features from a chronologically ordered sequence of normalized
    statuses ('present' or 'absent').

    Raises ValueError if `statuses` is empty or contains invalid values.
    """
    if not statuses:
        raise ValueError("Cannot compute features from an empty attendance sequence.")

    normalized: list[str] = []
    for raw in statuses:
        status = normalize_status(raw)
        if status is None:
            raise ValueError(f"Invalid attendance status: {raw!r}")
        normalized.append(status)

    total_classes = len(normalized)
    classes_attended = sum(1 for s in normalized if s == "present")
    classes_missed = total_classes - classes_attended
    attendance_percentage = (classes_attended / total_classes) * 100.0

    recent_slice = normalized[-min(RECENT_WINDOW_SIZE, total_classes):]
    recent_attended = sum(1 for s in recent_slice if s == "present")
    recent_attendance_percentage = (recent_attended / len(recent_slice)) * 100.0
    recent_trend = recent_attendance_percentage - attendance_percentage

    # Trailing consecutive absences up to the most recent class
    consecutive_absences = 0
    for s in reversed(normalized):
        if s == "absent":
            consecutive_absences += 1
        else:
            break

    # Longest streak of consecutive absences in the observed history
    max_consecutive_absences = 0
    current_streak = 0
    for s in normalized:
        if s == "absent":
            current_streak += 1
            max_consecutive_absences = max(max_consecutive_absences, current_streak)
        else:
            current_streak = 0

    return {
        "attendance_percentage": round(attendance_percentage, 2),
        "total_classes": float(total_classes),
        "classes_attended": float(classes_attended),
        "classes_missed": float(classes_missed),
        "recent_attendance_percentage": round(recent_attendance_percentage, 2),
        "recent_trend": round(recent_trend, 2),
        "consecutive_absences": float(consecutive_absences),
        "max_consecutive_absences": float(max_consecutive_absences),
    }


def extract_features_from_records(
    records: Sequence[AttendanceLike],
) -> tuple[dict[str, float] | None, int]:
    """
    Sort DB attendance records chronologically, filter invalid statuses, and
    compute features.

    Returns (features_dict_or_None, ignored_invalid_count).
    """
    sorted_records = sorted(records, key=lambda r: r.date)
    valid_statuses: list[str] = []
    ignored_count = 0

    for record in sorted_records:
        status = normalize_status(record.status)
        if status is None:
            ignored_count += 1
        else:
            valid_statuses.append(status)

    if not valid_statuses:
        return None, ignored_count

    return compute_features_from_statuses(valid_statuses), ignored_count


def feature_dict_to_vector(features: dict[str, float]) -> list[float]:
    """Convert a feature dict into an ordered vector matching FEATURE_NAMES."""
    return [float(features[name]) for name in FEATURE_NAMES]

