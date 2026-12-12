"""Authorization helpers for relationships between parents and students.

This module currently validates database relationships. It does not authenticate
the caller; JWT-based authentication will be added in the next security phase.
"""

from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.database.models import Student, User


def verify_parent_access(
    parent_id: int,
    student_id: int,
    db: Session,
) -> Student:
    """Return a student only when the supplied parent owns that student."""

    parent = (
        db.query(User)
        .filter(User.id == parent_id, User.role == "parent")
        .first()
    )

    if parent is None:
        raise HTTPException(
            status_code=404,
            detail="Parent not found",
        )

    student = (
        db.query(Student)
        .filter(
            Student.id == student_id,
            Student.parent_id == parent_id,
        )
        .first()
    )

    if student is None:
        raise HTTPException(
            status_code=403,
            detail="You are not authorized to access this student",
        )

    return student
