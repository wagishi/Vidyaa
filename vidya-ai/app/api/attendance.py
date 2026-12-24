from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.auth.authorization import (
    get_current_user,
    verify_parent_access,
    verify_student_access,
)
from app.database.database import get_db
from app.database.models import Attendance, Student, User
from app.schemas.attendance import (
    ParentStudentAttendanceResponse,
    StudentAttendanceResponse,
)


router = APIRouter(
    prefix="/api/attendance",
    tags=["Attendance"],
)


def calculate_attendance_summary(
    student: Student,
    records: list[Attendance],
) -> dict:
    """Compute attendance counts and percentage for a student's records."""
    total_classes = len(records)
    present = sum(
        1
        for record in records
        if (record.status or "").strip().lower() == "present"
    )
    absent = total_classes - present
    attendance_percentage = (
        round((present / total_classes) * 100, 2)
        if total_classes > 0
        else 0.0
    )

    return {
        "student_id": student.id,
        "student_name": student.name,
        "class_name": student.class_name,
        "total_classes": total_classes,
        "present": present,
        "absent": absent,
        "attendance_percentage": attendance_percentage,
    }


def _get_student_attendance_records(
    student_id: int,
    db: Session,
) -> list[Attendance]:
    return (
        db.query(Attendance)
        .filter(Attendance.student_id == student_id)
        .order_by(Attendance.date)
        .all()
    )


@router.get("/student/{student_id}", response_model=StudentAttendanceResponse)
def get_student_attendance(
    student_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    student = verify_student_access(
        current_user=current_user,
        student_id=student_id,
        db=db,
    )

    records = _get_student_attendance_records(student_id=student_id, db=db)
    return calculate_attendance_summary(student=student, records=records)


@router.get(
    "/parent/student/{student_id}",
    response_model=ParentStudentAttendanceResponse,
)
def get_authenticated_parent_child_attendance(
    student_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    student = verify_parent_access(
        current_user=current_user,
        student_id=student_id,
        db=db,
    )

    records = _get_student_attendance_records(student_id=student_id, db=db)
    summary = calculate_attendance_summary(student=student, records=records)
    return {"parent_id": current_user.id, **summary}


@router.get(
    "/parent/{parent_id}/student/{student_id}",
    response_model=ParentStudentAttendanceResponse,
)
def get_child_attendance(
    parent_id: int,
    student_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    student = verify_parent_access(
        current_user=current_user,
        student_id=student_id,
        db=db,
        expected_parent_id=parent_id,
    )

    records = _get_student_attendance_records(student_id=student_id, db=db)
    summary = calculate_attendance_summary(student=student, records=records)
    return {"parent_id": current_user.id, **summary}
