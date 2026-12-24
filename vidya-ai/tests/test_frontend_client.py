import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"
if str(FRONTEND_DIR) not in sys.path:
    sys.path.insert(0, str(FRONTEND_DIR))

from api_client import APIError, VidyaaAPIClient  # noqa: E402
from app.ai.provider import LLMResult, ToolCall, get_default_provider  # noqa: E402
from app.ai.rag import FaissVectorStore  # noqa: E402
from app.api.assistant import get_vector_store  # noqa: E402
from app.database.database import get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.ml.train import train_and_save  # noqa: E402
from tests.test_ai_rag import FakeProvider  # noqa: E402


@pytest.fixture()
def api_client(db_session, tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    vector_dir = tmp_path / "vector_store"
    model_dir = tmp_path / "ml_artifacts"

    import app.config as config

    monkeypatch.setattr(config, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(config, "VECTOR_STORE_DIR", vector_dir)
    train_and_save(output_dir=model_dir, n_students=300, seed=42)

    import app.ml.predictor as predictor_module

    monkeypatch.setattr(
        "app.api.analytics.predict_attendance_risk",
        lambda records: predictor_module.predict_attendance_risk(
            records, model_path=model_dir / "attendance_risk_model.joblib"
        ),
    )

    store = FaissVectorStore(store_dir=vector_dir)

    def override_get_db():
        try:
            yield db_session
        finally:
            pass

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_vector_store] = lambda: store

    with TestClient(app) as tc:
        def _dispatch(request: httpx.Request) -> httpx.Response:
            resp = tc.request(
                method=request.method,
                url=str(request.url.copy_with(scheme="", host="", port=None)),
                headers=dict(request.headers),
                content=request.read(),
            )
            return httpx.Response(
                status_code=resp.status_code,
                headers=dict(resp.headers),
                content=resp.content,
            )

        client = VidyaaAPIClient(
            base_url="http://testserver",
            transport=httpx.MockTransport(_dispatch),
        )
        try:
            yield client
        finally:
            app.dependency_overrides.clear()


def test_frontend_client_auth_and_role_views(api_client, seeded_data):
    pw = seeded_data["password"]
    own = seeded_data["student_with_records"]
    other = seeded_data["student_no_records"]

    # Wrong password -> 401 APIError
    with pytest.raises(APIError) as bad_login:
        api_client.login("student_rahul", "wrong-password")
    assert bad_login.value.status_code == 401

    # Invalid token -> 401 APIError
    with pytest.raises(APIError) as bad_tok:
        api_client.get_me("invalid.jwt.token")
    assert bad_tok.value.status_code == 401

    # Student flow
    student_auth = api_client.login("student_rahul", pw)
    student_tok = student_auth["access_token"]
    me = api_client.get_me(student_tok)
    assert me["role"] == "student"
    assert [s["id"] for s in api_client.list_students(student_tok)] == [own.id]
    att = api_client.get_student_attendance(student_tok, own.id)
    assert att["attendance_percentage"] == 66.67

    risk = api_client.get_attendance_risk(student_tok, own.id)
    assert risk["is_synthetic_demo_model"] is True
    assert "risk_category" in risk

    # Parent flow
    parent_tok = api_client.login("parent_rahul", pw)["access_token"]
    parent_att = api_client.get_parent_attendance(parent_tok, own.id)
    assert parent_att["student_id"] == own.id

    with pytest.raises(APIError) as forbidden:
        api_client.get_parent_attendance(parent_tok, other.id)
    assert forbidden.value.status_code == 403

    # Teacher flow sees both students
    teacher_tok = api_client.login("teacher_sharma", pw)["access_token"]
    assert len(api_client.list_students(teacher_tok)) == 2


def test_frontend_client_assistant_and_documents_flow(api_client, seeded_data):
    pw = seeded_data["password"]
    teacher_tok = api_client.login("teacher_sharma", pw)["access_token"]
    meera_tok = api_client.login("student_meera", pw)["access_token"]

    # Mock only external Gemini API
    fake = FakeProvider(
        scripted_turns=[
            LLMResult(
                text="",
                tool_calls=[
                    ToolCall(
                        name="search_documents",
                        args={"query": "attendance policy 75 percent"},
                    )
                ],
            ),
            LLMResult(
                text="Minimum attendance is 75% [policy.txt].",
                model_name="fake-gemini",
            ),
        ]
    )
    app.dependency_overrides[get_default_provider] = lambda: fake

    # Upload institution document as teacher
    doc = api_client.upload_document(
        token=teacher_tok,
        filename="policy.txt",
        content_bytes=b"School attendance policy requires 75 percent attendance.",
        content_type="text/plain",
        visibility="institution",
    )
    assert doc["chunk_count"] >= 1

    # Meera can list the institution doc but cannot delete it
    assert any(d["id"] == doc["id"] for d in api_client.list_documents(meera_tok))
    with pytest.raises(APIError) as del_err:
        api_client.delete_document(meera_tok, doc["id"])
    assert del_err.value.status_code == 403

    # Meera chats with assistant and gets citations
    reply = api_client.chat(meera_tok, "What is the attendance policy?")
    conv_id = reply["conversation_id"]
    assert "75%" in reply["reply"]
    assert any(s["filename"] == "policy.txt" for s in reply["sources"])

    # Conversation history and deletion
    convs = api_client.list_conversations(meera_tok)
    assert [c["id"] for c in convs] == [conv_id]
    msgs = api_client.get_conversation_messages(meera_tok, conv_id)
    assert len(msgs) == 2

    api_client.delete_conversation(meera_tok, conv_id)
    assert api_client.list_conversations(meera_tok) == []

    # Teacher deletes document
    api_client.delete_document(teacher_tok, doc["id"])
    assert api_client.list_documents(teacher_tok) == []


def test_frontend_client_handles_connect_and_timeout_errors():
    def raise_connect(request):
        raise httpx.ConnectError("refused")

    def raise_timeout(request):
        raise httpx.ReadTimeout("timed out")

    c1 = VidyaaAPIClient(transport=httpx.MockTransport(raise_connect))
    with pytest.raises(APIError) as e1:
        c1.health()
    assert e1.value.status_code == 503
    assert "Cannot reach" in e1.value.detail

    c2 = VidyaaAPIClient(transport=httpx.MockTransport(raise_timeout))
    with pytest.raises(APIError) as e2:
        c2.health()
    assert e2.value.status_code == 504


def test_streamlit_app_renders_login_screen_without_error():
    app_path = FRONTEND_DIR / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=10)
    at.run()
    assert not at.exception
    assert len(at.text_input) >= 2
