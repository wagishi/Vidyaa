from tests.conftest import login_headers


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_root_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.json() == {
        "message": "Vidya AI is running!",
        "status": "online",
    }


def test_list_students(client, seeded_data):
    headers = login_headers(client, "teacher_sharma", seeded_data["password"])
    response = client.get("/api/students/", headers=headers)
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 2
    assert {s["name"] for s in data} == {"Rahul Sharma", "Meera Patel"}


def test_get_student_by_id(client, seeded_data):
    headers = login_headers(client, "teacher_sharma", seeded_data["password"])
    student = seeded_data["student_with_records"]
    response = client.get(f"/api/students/{student.id}", headers=headers)
    assert response.status_code == 200
    assert response.json() == {
        "id": student.id,
        "name": "Rahul Sharma",
        "class_name": "10-A",
    }


def test_get_missing_student_returns_404(client, seeded_data):
    headers = login_headers(client, "principal_mehta", seeded_data["password"])
    response = client.get("/api/students/99999", headers=headers)
    assert response.status_code == 404
    assert response.json()["detail"] == "Student not found"


def test_attendance_calculation(client, seeded_data):
    headers = login_headers(client, "teacher_sharma", seeded_data["password"])
    student = seeded_data["student_with_records"]
    response = client.get(f"/api/attendance/student/{student.id}", headers=headers)
    assert response.status_code == 200
    assert response.json() == {
        "student_id": student.id,
        "student_name": "Rahul Sharma",
        "class_name": "10-A",
        "total_classes": 3,
        "present": 2,
        "absent": 1,
        "attendance_percentage": 66.67,
    }


def test_attendance_calculation_zero_classes(client, seeded_data):
    headers = login_headers(client, "teacher_sharma", seeded_data["password"])
    student = seeded_data["student_no_records"]
    response = client.get(f"/api/attendance/student/{student.id}", headers=headers)
    assert response.status_code == 200
    assert response.json() == {
        "student_id": student.id,
        "student_name": "Meera Patel",
        "class_name": "10-B",
        "total_classes": 0,
        "present": 0,
        "absent": 0,
        "attendance_percentage": 0.0,
    }


def test_attendance_missing_student_returns_404(client, seeded_data):
    headers = login_headers(client, "teacher_sharma", seeded_data["password"])
    response = client.get("/api/attendance/student/99999", headers=headers)
    assert response.status_code == 404
    assert response.json()["detail"] == "Student not found"


def test_parent_attendance_fails_closed_without_auth(client, seeded_data):
    parent = seeded_data["parent"]
    student = seeded_data["student_with_records"]
    response = client.get(f"/api/attendance/parent/{parent.id}/student/{student.id}")
    assert response.status_code == 401
    assert "Authentication required" in response.json()["detail"]
