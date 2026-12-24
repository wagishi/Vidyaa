import os
from typing import Any

import httpx


DEFAULT_API_BASE_URL = os.getenv("VIDYAA_API_URL", "http://127.0.0.1:8000").rstrip("/")


class APIError(RuntimeError):
    """Structured error raised when a backend API call fails."""

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def _extract_error_detail(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        payload = None

    if isinstance(payload, dict) and "detail" in payload:
        detail = payload["detail"]
        if isinstance(detail, str):
            return detail
        if isinstance(detail, list) and detail:
            first = detail[0]
            if isinstance(first, dict) and "msg" in first:
                return str(first["msg"])
        return str(detail)

    fallback = response.text.strip()
    if fallback:
        return fallback[:300]
    return f"Request failed with status {response.status_code}."


class VidyaaAPIClient:
    """Thin HTTP client connecting the Streamlit UI to the Vidya AI FastAPI backend."""

    def __init__(
        self,
        base_url: str = DEFAULT_API_BASE_URL,
        timeout: float = 45.0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._transport = transport

    def _request(
        self,
        method: str,
        path: str,
        token: str | None = None,
        **kwargs: Any,
    ) -> Any:
        headers = dict(kwargs.pop("headers", {}) or {})
        if token:
            headers["Authorization"] = f"Bearer {token}"

        try:
            with httpx.Client(
                base_url=self.base_url,
                timeout=self.timeout,
                transport=self._transport,
            ) as client:
                response = client.request(method, path, headers=headers, **kwargs)
        except httpx.TimeoutException as exc:
            raise APIError(
                504,
                "The backend request timed out. Please try again shortly.",
            ) from exc
        except httpx.ConnectError as exc:
            raise APIError(
                503,
                f"Cannot reach the Vidya AI backend at {self.base_url}. "
                "Make sure the FastAPI server is running.",
            ) from exc
        except httpx.HTTPError as exc:
            raise APIError(502, f"Network error: {exc}") from exc

        if response.status_code >= 400:
            raise APIError(response.status_code, _extract_error_detail(response))

        if response.status_code == 204 or not response.content:
            return None

        return response.json()

    # -------------------------
    # Health
    # -------------------------
    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    # -------------------------
    # Auth
    # -------------------------
    def login(self, username: str, password: str) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/auth/login",
            json={"username": username, "password": password},
        )

    def register(
        self,
        name: str,
        username: str,
        password: str,
        role: str = "student",
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/auth/register",
            json={
                "name": name,
                "username": username,
                "password": password,
                "role": role,
            },
        )

    def get_me(self, token: str) -> dict[str, Any]:
        return self._request("GET", "/api/auth/me", token=token)

    # -------------------------
    # Students & Attendance
    # -------------------------
    def list_students(self, token: str) -> list[dict[str, Any]]:
        return self._request("GET", "/api/students/", token=token)

    def get_student(self, token: str, student_id: int) -> dict[str, Any]:
        return self._request("GET", f"/api/students/{student_id}", token=token)

    def get_student_attendance(self, token: str, student_id: int) -> dict[str, Any]:
        return self._request(
            "GET", f"/api/attendance/student/{student_id}", token=token
        )

    def get_parent_attendance(self, token: str, student_id: int) -> dict[str, Any]:
        return self._request(
            "GET", f"/api/attendance/parent/student/{student_id}", token=token
        )

    # -------------------------
    # Analytics (ML)
    # -------------------------
    def get_attendance_risk(self, token: str, student_id: int) -> dict[str, Any]:
        return self._request(
            "GET", f"/api/analytics/attendance-risk/{student_id}", token=token
        )

    # -------------------------
    # AI Assistant
    # -------------------------
    def chat(
        self,
        token: str,
        message: str,
        conversation_id: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"message": message}
        if conversation_id is not None:
            payload["conversation_id"] = conversation_id
        return self._request(
            "POST", "/api/assistant/chat", token=token, json=payload
        )

    def list_conversations(self, token: str) -> list[dict[str, Any]]:
        return self._request("GET", "/api/assistant/conversations", token=token)

    def get_conversation_messages(
        self, token: str, conversation_id: int
    ) -> list[dict[str, Any]]:
        return self._request(
            "GET",
            f"/api/assistant/conversations/{conversation_id}/messages",
            token=token,
        )

    def delete_conversation(self, token: str, conversation_id: int) -> None:
        self._request(
            "DELETE",
            f"/api/assistant/conversations/{conversation_id}",
            token=token,
        )

    # -------------------------
    # Documents (RAG)
    # -------------------------
    def upload_document(
        self,
        token: str,
        filename: str,
        content_bytes: bytes,
        content_type: str,
        visibility: str = "private",
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/documents/upload",
            token=token,
            files={"file": (filename, content_bytes, content_type)},
            data={"visibility": visibility},
        )

    def list_documents(self, token: str) -> list[dict[str, Any]]:
        return self._request("GET", "/api/documents/", token=token)

    def delete_document(self, token: str, document_id: int) -> None:
        self._request("DELETE", f"/api/documents/{document_id}", token=token)

