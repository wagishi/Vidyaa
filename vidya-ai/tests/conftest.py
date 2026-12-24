import secrets
from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.auth.security import hash_password
from app.database.database import Base, get_db
from app.database.models import Attendance, Student, User
from app.main import app


@pytest.fixture(autouse=True)
def test_jwt_env(monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", secrets.token_urlsafe(32))
    monkeypatch.setenv("JWT_ALGORITHM", "HS256")
    monkeypatch.setenv("ACCESS_TOKEN_EXPIRE_MINUTES", "30")


@pytest.fixture()
def db_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
    )
    Base.metadata.create_all(bind=engine)

    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


@pytest.fixture()
def client(db_session):
    def override_get_db():
        try:
            yield db_session
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


@pytest.fixture()
def seeded_data(db_session):
    password = secrets.token_urlsafe(12)
    pw_hash = hash_password(password)

    parent1 = User(
        name="Rahul's Parent",
        role="parent",
        username="parent_rahul",
        password_hash=pw_hash,
    )
    parent2 = User(
        name="Ananya's Parent",
        role="parent",
        username="parent_ananya",
        password_hash=pw_hash,
    )
    student_rahul_user = User(
        name="Rahul Sharma",
        role="student",
        username="student_rahul",
        password_hash=pw_hash,
    )
    student_meera_user = User(
        name="Meera Patel",
        role="student",
        username="student_meera",
        password_hash=pw_hash,
    )
    teacher = User(
        name="Mr. Sharma",
        role="teacher",
        username="teacher_sharma",
        password_hash=pw_hash,
    )
    principal = User(
        name="Dr. Mehta",
        role="principal",
        username="principal_mehta",
        password_hash=pw_hash,
    )
    db_session.add_all(
        [parent1, parent2, student_rahul_user, student_meera_user, teacher, principal]
    )
    db_session.flush()

    student_with_records = Student(
        name="Rahul Sharma",
        class_name="10-A",
        parent_id=parent1.id,
        user_id=student_rahul_user.id,
    )
    student_no_records = Student(
        name="Meera Patel",
        class_name="10-B",
        parent_id=parent2.id,
        user_id=student_meera_user.id,
    )
    db_session.add_all([student_with_records, student_no_records])
    db_session.flush()

    today = date.today()
    records = [
        Attendance(
            student_id=student_with_records.id,
            date=today - timedelta(days=2),
            status="present",
        ),
        Attendance(
            student_id=student_with_records.id,
            date=today - timedelta(days=1),
            status="present",
        ),
        Attendance(
            student_id=student_with_records.id,
            date=today,
            status="absent",
        ),
    ]
    db_session.add_all(records)
    db_session.commit()

    return {
        "password": password,
        "parent": parent1,
        "other_parent": parent2,
        "student_user": student_rahul_user,
        "other_student_user": student_meera_user,
        "teacher": teacher,
        "principal": principal,
        "student_with_records": student_with_records,
        "student_no_records": student_no_records,
    }


def login_headers(client: TestClient, username: str, password: str) -> dict[str, str]:
    response = client.post(
        "/api/auth/login",
        json={"username": username, "password": password},
    )
    assert response.status_code == 200, response.text
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}
