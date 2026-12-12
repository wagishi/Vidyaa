from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.database.database import Base, get_db
from app.database.models import Attendance, Student, User
from app.main import app


TEST_ENGINE = create_engine(
    "sqlite://",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(
    bind=TEST_ENGINE,
    autoflush=False,
    autocommit=False,
)


@pytest.fixture()
def client():
    # Give every test a clean, isolated in-memory database.
    Base.metadata.drop_all(bind=TEST_ENGINE)
    Base.metadata.create_all(bind=TEST_ENGINE)

    db = TestingSessionLocal()
    parent = User(
        name="Test Parent",
        role="parent",
        username="test_parent",
    )
    db.add(parent)
    db.flush()

    student = Student(
        name="Test Student",
        class_name="10-A",
        parent_id=parent.id,
    )
    db.add(student)
    db.flush()

    db.add_all(
        [
            Attendance(
                student_id=student.id,
                date=date.today() - timedelta(days=1),
                status="present",
            ),
            Attendance(
                student_id=student.id,
                date=date.today(),
                status="absent",
            ),
        ]
    )
    db.commit()

    def override_get_db():
        try:
            yield db
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
    db.close()


def test_root_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "online"


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_list_students(client):
    response = client.get("/api/students/")

    assert response.status_code == 200
    students = response.json()
    assert len(students) == 1
    assert students[0]["name"] == "Test Student"


def test_missing_student_returns_404(client):
    response = client.get("/api/students/999999")

    assert response.status_code == 404
    assert response.json()["detail"] == "Student not found"


def test_student_attendance_summary(client):
    response = client.get("/api/attendance/student/1")

    assert response.status_code == 200
    data = response.json()
    assert data["total_classes"] == 2
    assert data["present"] == 1
    assert data["absent"] == 1
    assert data["attendance_percentage"] == 50.0


def test_parent_can_access_own_child_attendance(client):
    response = client.get("/api/attendance/parent/1/student/1")

    assert response.status_code == 200
    assert response.json()["student_name"] == "Test Student"


def test_parent_cannot_access_another_parents_child(client):
    response = client.get("/api/attendance/parent/999/student/1")

    assert response.status_code == 404
    assert response.json()["detail"] == "Parent not found"
