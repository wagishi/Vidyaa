from collections.abc import Callable

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.auth.security import decode_access_token
from app.database.database import get_db
from app.database.models import Student, User


VALID_ROLES = {"student", "parent", "teacher", "principal"}
PUBLIC_REGISTRATION_ROLES = {"student", "parent"}

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login", auto_error=False)


def _unauthorized(detail: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=detail,
        headers={"WWW-Authenticate": "Bearer"},
    )


def get_current_user(
    token: str | None = Depends(oauth2_scheme),
    db: Session = Depends(get_db),
) -> User:
    """Authenticate the request using a Bearer JWT and return the DB User."""
    if not token:
        raise _unauthorized("Authentication required.")

    payload = decode_access_token(token)
    subject = payload.get("sub")
    token_role = str(payload.get("role", "")).lower()

    try:
        user_id = int(subject)
    except (TypeError, ValueError) as exc:
        raise _unauthorized("Invalid token subject.") from exc

    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise _unauthorized("User account not found.")

    if user.role.lower() != token_role:
        raise _unauthorized("Token role no longer matches user account.")

    return user


def require_roles(*allowed_roles: str) -> Callable[..., User]:
    """Dependency factory that restricts an endpoint to the given roles."""
    normalized_allowed = {role.lower() for role in allowed_roles}

    def _role_checker(current_user: User = Depends(get_current_user)) -> User:
        if current_user.role.lower() not in normalized_allowed:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You do not have permission to perform this action.",
            )
        return current_user

    return _role_checker


def verify_parent_access(
    current_user: User,
    student_id: int,
    db: Session,
    expected_parent_id: int | None = None,
) -> Student:
    """
    Verify that the authenticated user is a parent who owns `student_id`.

    Always checks against `current_user.id` from the verified JWT — never trusts
    a URL-supplied `parent_id` as proof of identity.
    """
    if current_user.role.lower() != "parent":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only parent accounts can access this endpoint.",
        )

    if expected_parent_id is not None and current_user.id != expected_parent_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to access another parent's records.",
        )

    student = db.query(Student).filter(Student.id == student_id).first()
    if not student:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Student not found",
        )

    if student.parent_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to access this student's records.",
        )

    return student


def verify_student_access(
    current_user: User,
    student_id: int,
    db: Session,
) -> Student:
    """
    Verify role-scoped access to a student's profile or attendance:
    - teacher / principal: any student
    - parent: only their linked children
    - student: only their own student record
    """
    student = db.query(Student).filter(Student.id == student_id).first()
    if not student:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Student not found",
        )

    role = current_user.role.lower()
    if role in {"teacher", "principal"}:
        return student
    if role == "parent" and student.parent_id == current_user.id:
        return student
    if role == "student" and student.user_id == current_user.id:
        return student

    raise HTTPException(
        status_code=status.HTTP_403_FORBIDDEN,
        detail="Not authorized to access this student's records.",
    )
