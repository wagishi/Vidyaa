from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.auth.authorization import get_current_user, verify_student_access
from app.database.database import get_db
from app.database.models import Attendance, User
from app.ml.predictor import ModelNotAvailableError, predict_attendance_risk
from app.schemas.analytics import AttendanceRiskResponse


router = APIRouter(
    prefix="/api/analytics",
    tags=["Analytics"],
)


@router.get(
    "/attendance-risk/{student_id}",
    response_model=AttendanceRiskResponse,
)
def get_attendance_risk(
    student_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Predict attendance shortage risk for a student using the trained
    scikit-learn demonstration model.
    """
    student = verify_student_access(
        current_user=current_user,
        student_id=student_id,
        db=db,
    )

    records = (
        db.query(Attendance)
        .filter(Attendance.student_id == student_id)
        .order_by(Attendance.date)
        .all()
    )

    try:
        prediction = predict_attendance_risk(records)
    except ModelNotAvailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc

    return {
        "student_id": student.id,
        "student_name": student.name,
        "class_name": student.class_name,
        **prediction,
    }

