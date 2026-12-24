import secrets
from datetime import timedelta

import pytest

from app import config
from app.auth.security import create_access_token
from tests.conftest import login_headers


def test_successful_login_and_me(client, seeded_data):
    response = client.post(
        "/api/auth/login",
        json={"username": "student_rahul", "password": seeded_data["password"]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["token_type"] == "bearer"
    assert body["access_token"]
    assert body["user"]["username"] == "student_rahul"
    assert body["user"]["role"] == "student"
    assert "password_hash" not in body["user"]

    me_response = client.get(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {body['access_token']}"},
    )
    assert me_response.status_code == 200
    assert me_response.json()["username"] == "student_rahul"


def test_login_incorrect_password_returns_401(client, seeded_data):
    response = client.post(
        "/api/auth/login",
        json={"username": "student_rahul", "password": "wrong-" + secrets.token_hex(4)},
    )
    assert response.status_code == 401
    assert response.json()["detail"] == "Invalid username or password."


def test_register_allows_student_and_blocks_privileged_roles(client):
    pw = secrets.token_urlsafe(12)
    ok_res = client.post(
        "/api/auth/register",
        json={
            "name": "New Student",
            "username": "new_student_01",
            "password": pw,
            "role": "student",
        },
    )
    assert ok_res.status_code == 201
    assert ok_res.json()["role"] == "student"

    dup_res = client.post(
        "/api/auth/register",
        json={
            "name": "Duplicate Student",
            "username": "new_student_01",
            "password": pw,
            "role": "student",
        },
    )
    assert dup_res.status_code == 409

    for privileged_role in ("teacher", "principal"):
        blocked = client.post(
            "/api/auth/register",
            json={
                "name": "Escalation Attempt",
                "username": f"bad_{privileged_role}",
                "password": pw,
                "role": privileged_role,
            },
        )
        assert blocked.status_code == 403


def test_missing_or_invalid_jwt_returns_401(client, seeded_data):
    student_id = seeded_data["student_with_records"].id
    parent_id = seeded_data["parent"].id

    protected_urls = [
        "/api/auth/me",
        "/api/students/",
        f"/api/students/{student_id}",
        f"/api/attendance/student/{student_id}",
        f"/api/attendance/parent/student/{student_id}",
        f"/api/attendance/parent/{parent_id}/student/{student_id}",
    ]

    for url in protected_urls:
        assert client.get(url).status_code == 401
        assert (
            client.get(url, headers={"Authorization": "Bearer not-a-valid-token"}).status_code
            == 401
        )


def test_expired_jwt_returns_401(client, seeded_data):
    user = seeded_data["student_user"]
    expired_token, _ = create_access_token(
        user_id=user.id,
        username=user.username,
        role=user.role,
        expires_delta=timedelta(seconds=-10),
    )
    response = client.get(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {expired_token}"},
    )
    assert response.status_code == 401
    assert "expired" in response.json()["detail"].lower()


def test_student_can_access_own_data_only(client, seeded_data):
    headers = login_headers(client, "student_rahul", seeded_data["password"])
    own = seeded_data["student_with_records"]
    other = seeded_data["student_no_records"]

    # List endpoint is scoped to only the student's own record
    list_res = client.get("/api/students/", headers=headers)
    assert list_res.status_code == 200
    assert [s["id"] for s in list_res.json()] == [own.id]

    assert client.get(f"/api/students/{own.id}", headers=headers).status_code == 200
    assert client.get(f"/api/attendance/student/{own.id}", headers=headers).status_code == 200

    # Accessing another student's data is forbidden
    assert client.get(f"/api/students/{other.id}", headers=headers).status_code == 403
    assert client.get(f"/api/attendance/student/{other.id}", headers=headers).status_code == 403


def test_parent_access_scoped_to_own_children(client, seeded_data):
    headers = login_headers(client, "parent_rahul", seeded_data["password"])
    parent = seeded_data["parent"]
    other_parent = seeded_data["other_parent"]
    own_child = seeded_data["student_with_records"]
    other_child = seeded_data["student_no_records"]

    # List endpoint shows only own child
    list_res = client.get("/api/students/", headers=headers)
    assert list_res.status_code == 200
    assert [s["id"] for s in list_res.json()] == [own_child.id]

    # Own child allowed via both new and legacy parent endpoints
    res_new = client.get(f"/api/attendance/parent/student/{own_child.id}", headers=headers)
    assert res_new.status_code == 200
    assert res_new.json()["parent_id"] == parent.id

    res_legacy = client.get(
        f"/api/attendance/parent/{parent.id}/student/{own_child.id}",
        headers=headers,
    )
    assert res_legacy.status_code == 200

    # Other parent's child is forbidden
    assert (
        client.get(f"/api/attendance/parent/student/{other_child.id}", headers=headers).status_code
        == 403
    )
    assert (
        client.get(f"/api/attendance/student/{other_child.id}", headers=headers).status_code
        == 403
    )
    # Spoofing another parent's ID in URL is forbidden even for own child
    assert (
        client.get(
            f"/api/attendance/parent/{other_parent.id}/student/{own_child.id}",
            headers=headers,
        ).status_code
        == 403
    )


def test_teacher_and_principal_permissions(client, seeded_data):
    own_child = seeded_data["student_with_records"]
    other_child = seeded_data["student_no_records"]

    for username in ("teacher_sharma", "principal_mehta"):
        headers = login_headers(client, username, seeded_data["password"])
        list_res = client.get("/api/students/", headers=headers)
        assert list_res.status_code == 200
        assert len(list_res.json()) == 2

        assert client.get(f"/api/students/{own_child.id}", headers=headers).status_code == 200
        assert client.get(f"/api/students/{other_child.id}", headers=headers).status_code == 200
        assert (
            client.get(f"/api/attendance/student/{other_child.id}", headers=headers).status_code
            == 200
        )

        # Parent-only endpoint remains restricted to parent role
        assert (
            client.get(
                f"/api/attendance/parent/student/{own_child.id}", headers=headers
            ).status_code
            == 403
        )


def test_config_rejects_missing_jwt_secret_and_wildcard_cors(monkeypatch):
    monkeypatch.delenv("JWT_SECRET_KEY", raising=False)
    with pytest.raises(RuntimeError, match="JWT_SECRET_KEY"):
        config.get_jwt_secret_key()

    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", "*, http://localhost:8501 , ")
    assert config.get_cors_allowed_origins() == ["http://localhost:8501"]

