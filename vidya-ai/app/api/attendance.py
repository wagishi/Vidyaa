from app.auth.authorization import verify_parent_access
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database.database import get_db
from app.database.models import Attendance, Student


router = APIRouter(
    prefix="/api/attendance",
    tags=["Attendance"]
)


@router.get("/student/{student_id}")
def get_student_attendance(
    student_id: int,
    db: Session = Depends(get_db)
):
    # Check that the student exists
    student = (
        db.query(Student)
        .filter(Student.id == student_id)
        .first()
    )

    if not student:
        raise HTTPException(
            status_code=404,
            detail="Student not found"
        )

    # Get all attendance records for this student
    records = (
        db.query(Attendance)
        .filter(Attendance.student_id == student_id)
        .order_by(Attendance.date)
        .all()
    )

    total_classes = len(records)

    # Treat "present" as present; everything else is absent
    present = sum(
        1 for record in records
        if record.status.lower() == "present"
    )

    absent = total_classes - present

    if total_classes > 0:
        attendance_percentage = round(
            (present / total_classes) * 100,
            2
        )
    else:
        attendance_percentage = 0.0

    return {
        "student_id": student.id,
        "student_name": student.name,
        "class_name": student.class_name,
        "total_classes": total_classes,
        "present": present,
        "absent": absent,
        "attendance_percentage": attendance_percentage
    }


@router.get("/parent/{parent_id}/student/{student_id}")
def get_child_attendance(
    parent_id: int,
    student_id: int,
    db: Session = Depends(get_db)
):
    student = verify_parent_access(
        parent_id=parent_id,
        student_id=student_id,
        db=db
    )

    records = (
        db.query(Attendance)
        .filter(Attendance.student_id == student_id)
        .order_by(Attendance.date)
        .all()
    )

    total_classes = len(records)

    present = sum(
        1
        for record in records
        if record.status.lower() == "present"
    )

    absent = total_classes - present

    attendance_percentage = (
        round((present / total_classes) * 100, 2)
        if total_classes > 0
        else 0.0
    )

    return {
        "parent_id": parent_id,
        "student_id": student.id,
        "student_name": student.name,
        "class_name": student.class_name,
        "total_classes": total_classes,
        "present": present,
        "absent": absent,
        "attendance_percentage": attendance_percentage
    }    