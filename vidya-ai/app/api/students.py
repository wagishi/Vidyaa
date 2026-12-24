from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.auth.authorization import get_current_user, verify_student_access
from app.database.database import get_db
from app.database.models import Student, User
from app.schemas.student import StudentResponse


router = APIRouter(
    prefix="/api/students",
    tags=["Students"],
)


@router.get("/", response_model=list[StudentResponse])
def get_students(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    role = current_user.role.lower()
    if role in {"teacher", "principal"}:
        return db.query(Student).all()
    if role == "parent":
        return db.query(Student).filter(Student.parent_id == current_user.id).all()
    return db.query(Student).filter(Student.user_id == current_user.id).all()


@router.get("/{student_id}", response_model=StudentResponse)
def get_student(
    student_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    return verify_student_access(
        current_user=current_user,
        student_id=student_id,
        db=db,
    )
