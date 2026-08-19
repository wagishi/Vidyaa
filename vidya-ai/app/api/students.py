from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.database.database import get_db
from app.database.models import Student


router = APIRouter(
    prefix="/api/students",
    tags=["Students"]
)


@router.get("/")
def get_students(
    db: Session = Depends(get_db)
):
    students = db.query(Student).all()

    return [
        {
            "id": student.id,
            "name": student.name,
            "class_name": student.class_name
        }
        for student in students
    ]


@router.get("/{student_id}")
def get_student(
    student_id: int,
    db: Session = Depends(get_db)
):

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

    return {
        "id": student.id,
        "name": student.name,
        "class_name": student.class_name
    }