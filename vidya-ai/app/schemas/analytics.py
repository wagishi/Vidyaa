from pydantic import BaseModel


class AttendanceRiskResponse(BaseModel):
    student_id: int
    student_name: str
    class_name: str
    attendance_percentage: float
    total_classes: int
    classes_attended: int
    classes_missed: int
    recent_attendance_percentage: float
    recent_trend: float
    consecutive_absences: int
    max_consecutive_absences: int
    ignored_invalid_records: int
    risk_category: str
    risk_probability: float | None
    confidence: float | None
    class_probabilities: dict[str, float] | None
    main_factors: list[str]
    recommendation: str
    model_name: str | None
    is_synthetic_demo_model: bool

