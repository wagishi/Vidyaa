import hashlib
import io
from pathlib import Path

from docx import Document as DocxDocument
import numpy as np
import pytest

from app import config
from app.ai.provider import GeminiProvider, LLMResult, ProviderError, ToolCall
from app.ai.rag import (
    FaissVectorStore,
    chunk_segments,
    extract_text_segments,
    validate_upload_file,
)
from app.ai.tools import execute_tool
from app.api.assistant import get_vector_store
from app.ai.provider import get_default_provider
from app.database.models import SupportRequest
from app.main import app
from tests.conftest import login_headers


def _deterministic_embed(text: str, dim: int = 16) -> list[float]:
    """
    Simple bag-of-words hashed embedding so tests exercise real FAISS cosine
    similarity without calling the external Gemini API.
    """
    vec = np.zeros(dim, dtype=np.float32)
    tokens = [t.strip(".,!?;:\"'()").lower() for t in text.split()]
    for tok in tokens:
        if not tok:
            continue
        idx = int(hashlib.sha256(tok.encode("utf-8")).hexdigest(), 16) % dim
        vec[idx] += 1.0
    if float(np.linalg.norm(vec)) == 0.0:
        vec[0] = 1.0
    return vec.tolist()


def _make_minimal_pdf(text: str) -> bytes:
    """Create a valid single-page PDF containing readable ASCII text."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        (
            b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n"
        ),
        (
            f"4 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1")
            + stream
            + b"\nendstream endobj\n"
        ),
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    out.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    out.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode(
            "latin-1"
        )
    )
    return bytes(out)


def _make_docx(paragraphs: list[str]) -> bytes:
    doc = DocxDocument()
    for p in paragraphs:
        doc.add_paragraph(p)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


class FakeProvider:
    """Mock ONLY the external Gemini API boundary, leaving app/RAG logic real."""

    def __init__(self, scripted_turns: list[LLMResult] | None = None, model_name: str = "fake-gemini"):
        self.model_name = model_name
        self._turns = list(scripted_turns or [])
        self.calls: list[dict] = []

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [_deterministic_embed(t) for t in texts]

    def generate(self, system_instruction, contents, tool_declarations=None) -> LLMResult:
        self.calls.append(
            {
                "system_instruction": system_instruction,
                "contents": contents,
                "tool_declarations": tool_declarations,
            }
        )
        if not self._turns:
            return LLMResult(text="Done.", model_name=self.model_name)
        return self._turns.pop(0)


@pytest.fixture()
def temp_rag_dirs(tmp_path, monkeypatch):
    upload_dir = tmp_path / "uploads"
    vector_dir = tmp_path / "vector_store"
    monkeypatch.setattr(config, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(config, "VECTOR_STORE_DIR", vector_dir)
    store = FaissVectorStore(store_dir=vector_dir)
    app.dependency_overrides[get_vector_store] = lambda: store
    try:
        yield upload_dir, vector_dir, store
    finally:
        app.dependency_overrides.pop(get_vector_store, None)


def test_gemini_provider_missing_api_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    provider = GeminiProvider()
    with pytest.raises(ProviderError) as exc_info:
        provider.generate("system", [{"role": "user", "content": "hi"}])
    assert exc_info.value.status_code == 503
    assert "GEMINI_API_KEY" in str(exc_info.value)


def test_chat_endpoint_missing_api_key_returns_503(client, seeded_data, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    headers = login_headers(client, "student_rahul", seeded_data["password"])
    res = client.post(
        "/api/assistant/chat",
        json={"message": "What is my attendance?"},
        headers=headers,
    )
    assert res.status_code == 503
    assert "GEMINI_API_KEY" in res.json()["detail"]


def test_chat_validation_rejects_empty_and_whitespace(client, seeded_data):
    headers = login_headers(client, "student_rahul", seeded_data["password"])
    assert client.post("/api/assistant/chat", json={"message": ""}, headers=headers).status_code == 422
    assert (
        client.post("/api/assistant/chat", json={"message": "   "}, headers=headers).status_code
        == 400
    )


def test_conversation_persistence_and_ownership(client, seeded_data, temp_rag_dirs):
    fake = FakeProvider(
        scripted_turns=[
            LLMResult(text="First reply.", model_name="fake-gemini"),
            LLMResult(text="Follow-up reply.", model_name="fake-gemini"),
        ]
    )
    app.dependency_overrides[get_default_provider] = lambda: fake
    try:
        pw = seeded_data["password"]
        rahul_headers = login_headers(client, "student_rahul", pw)
        meera_headers = login_headers(client, "student_meera", pw)

        # Create conversation
        r1 = client.post("/api/assistant/chat", json={"message": "Hello"}, headers=rahul_headers)
        assert r1.status_code == 200
        conv_id = r1.json()["conversation_id"]
        assert r1.json()["reply"] == "First reply."

        # Continue conversation
        r2 = client.post(
            "/api/assistant/chat",
            json={"message": "Follow up", "conversation_id": conv_id},
            headers=rahul_headers,
        )
        assert r2.status_code == 200
        assert r2.json()["conversation_id"] == conv_id
        # History sent to provider includes first turn
        assert any(m.get("content") == "Hello" for m in fake.calls[1]["contents"])

        # Owner can list & read messages
        convs = client.get("/api/assistant/conversations", headers=rahul_headers)
        assert convs.status_code == 200
        assert [c["id"] for c in convs.json()] == [conv_id]

        msgs = client.get(
            f"/api/assistant/conversations/{conv_id}/messages", headers=rahul_headers
        )
        assert msgs.status_code == 200
        assert len(msgs.json()) == 4

        # Another user cannot list, read, continue, or delete Rahul's conversation
        assert client.get("/api/assistant/conversations", headers=meera_headers).json() == []
        assert (
            client.get(
                f"/api/assistant/conversations/{conv_id}/messages", headers=meera_headers
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/api/assistant/chat",
                json={"message": "Hijack", "conversation_id": conv_id},
                headers=meera_headers,
            ).status_code
            == 403
        )
        assert (
            client.delete(
                f"/api/assistant/conversations/{conv_id}", headers=meera_headers
            ).status_code
            == 403
        )

        # Owner can delete
        assert (
            client.delete(
                f"/api/assistant/conversations/{conv_id}", headers=rahul_headers
            ).status_code
            == 204
        )
    finally:
        app.dependency_overrides.pop(get_default_provider, None)


def test_role_based_tool_authorization_and_privacy(db_session, seeded_data, temp_rag_dirs):
    _, _, store = temp_rag_dirs
    provider = FakeProvider()
    student = seeded_data["student_user"]
    parent = seeded_data["parent"]
    teacher = seeded_data["teacher"]
    own_id = seeded_data["student_with_records"].id
    other_id = seeded_data["student_no_records"].id

    # Student can read own attendance, blocked from other student & school-wide risk
    res_own, _ = execute_tool(
        "get_attendance_summary", {"student_id": own_id}, student, db_session, provider, store
    )
    assert res_own["student_id"] == own_id
    assert res_own["attendance_percentage"] == 66.67

    res_other, _ = execute_tool(
        "get_attendance_summary", {"student_id": other_id}, student, db_session, provider, store
    )
    assert res_other["status_code"] == 403

    res_school_student, _ = execute_tool(
        "get_high_risk_students", {}, student, db_session, provider, store
    )
    assert "Access denied" in res_school_student["error"]

    # Parent scoped to linked child
    res_parent_own, _ = execute_tool(
        "get_authorized_students", {}, parent, db_session, provider, store
    )
    assert [s["id"] for s in res_parent_own["students"]] == [own_id]

    res_parent_other, _ = execute_tool(
        "get_attendance_risk", {"student_id": other_id}, parent, db_session, provider, store
    )
    assert res_parent_other["status_code"] == 403

    # Teacher can list all students
    res_teacher_list, _ = execute_tool(
        "get_authorized_students", {}, teacher, db_session, provider, store
    )
    assert len(res_teacher_list["students"]) == 2

    # Disallowed tool rejected
    res_bad, _ = execute_tool(
        "run_arbitrary_sql", {"query": "SELECT * FROM users"}, teacher, db_session, provider, store
    )
    assert "Unknown or disallowed tool" in res_bad["error"]

    # Support request always binds to authenticated user_id
    res_sr, _ = execute_tool(
        "create_support_request",
        {"target": "teacher", "message": "Need help catching up", "user_id": 99999},
        student,
        db_session,
        provider,
        store,
    )
    saved = db_session.query(SupportRequest).filter_by(id=res_sr["support_request_id"]).first()
    assert saved is not None
    assert saved.user_id == student.id


def test_extract_pdf_docx_txt_and_chunking():
    pdf_bytes = _make_minimal_pdf("Minimum attendance policy is 75 percent for exams.")
    pdf_segs = extract_text_segments(pdf_bytes, ".pdf")
    assert len(pdf_segs) == 1
    assert pdf_segs[0][0] == 1
    assert "75 percent" in pdf_segs[0][1]

    docx_bytes = _make_docx(["Library opens at 8 AM.", "Return books within 14 days."])
    docx_segs = extract_text_segments(docx_bytes, ".docx")
    assert len(docx_segs) == 1
    assert docx_segs[0][0] is None
    assert "14 days" in docx_segs[0][1]

    txt_segs = extract_text_segments(b"School assembly starts at 8:30 AM.", ".txt")
    assert len(txt_segs) == 1
    assert "assembly" in txt_segs[0][1]

    # Chunking overlap and metadata
    long_text = " ".join(f"word{i}" for i in range(60))
    chunks = chunk_segments(
        [(2, long_text)],
        document_id=7,
        owner_id=3,
        visibility="private",
        filename="handbook.pdf",
        chunk_size=120,
        overlap=30,
    )
    assert len(chunks) > 2
    assert all(c["document_id"] == 7 and c["owner_id"] == 3 for c in chunks)
    assert all(c["page_number"] == 2 and c["filename"] == "handbook.pdf" for c in chunks)
    assert [c["chunk_index"] for c in chunks] == list(range(len(chunks)))


def test_file_validation_and_upload_limits(monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_SIZE_MB", 1)

    safe_name, ext, mime = validate_upload_file(
        "../../secret/notes.txt", "text/plain", b"hello world"
    )
    assert safe_name == "notes.txt"
    assert ext == ".txt"
    assert mime == "text/plain"

    # Unsupported extension
    with pytest.raises(Exception) as e1:
        validate_upload_file("script.exe", "application/octet-stream", b"abc")
    assert e1.value.status_code == 400

    # MIME mismatch
    with pytest.raises(Exception) as e2:
        validate_upload_file("doc.pdf", "text/plain", b"%PDF-1.4")
    assert e2.value.status_code == 400

    # Empty file
    with pytest.raises(Exception) as e3:
        validate_upload_file("empty.txt", "text/plain", b"")
    assert e3.value.status_code == 400

    # Exceeds size limit
    with pytest.raises(Exception) as e4:
        validate_upload_file("big.txt", "text/plain", b"a" * (2 * 1024 * 1024))
    assert e4.value.status_code == 413


def test_rag_upload_isolation_citations_and_fallback(client, seeded_data, temp_rag_dirs):
    upload_dir, _, store = temp_rag_dirs
    pw = seeded_data["password"]
    teacher_headers = login_headers(client, "teacher_sharma", pw)
    rahul_headers = login_headers(client, "student_rahul", pw)
    meera_headers = login_headers(client, "student_meera", pw)

    # Students cannot publish institution-wide documents
    app.dependency_overrides[get_default_provider] = lambda: FakeProvider()
    try:
        forbidden_upload = client.post(
            "/api/documents/upload",
            files={"file": ("policy.txt", b"hello", "text/plain")},
            data={"visibility": "institution"},
            headers=rahul_headers,
        )
        assert forbidden_upload.status_code == 403

        # Teacher uploads institution PDF
        pdf_bytes = _make_minimal_pdf("Minimum attendance requirement is 75 percent for final exams.")
        inst_res = client.post(
            "/api/documents/upload",
            files={"file": ("attendance_policy.pdf", pdf_bytes, "application/pdf")},
            data={"visibility": "institution"},
            headers=teacher_headers,
        )
        assert inst_res.status_code == 201
        inst_doc_id = inst_res.json()["id"]
        # Stored filename on disk is UUID-based, not the raw user filename
        stored_files = list(Path(upload_dir).iterdir())
        assert len(stored_files) == 1
        assert stored_files[0].name != "attendance_policy.pdf"

        # Rahul uploads a private TXT note
        priv_res = client.post(
            "/api/documents/upload",
            files={"file": ("rahul_notes.txt", b"Quantum optics lab report due Monday.", "text/plain")},
            data={"visibility": "private"},
            headers=rahul_headers,
        )
        assert priv_res.status_code == 201
        priv_doc_id = priv_res.json()["id"]

        # Meera sees institution doc, NOT Rahul's private doc
        meera_docs = client.get("/api/documents/", headers=meera_headers).json()
        meera_doc_ids = {d["id"] for d in meera_docs}
        assert inst_doc_id in meera_doc_ids
        assert priv_doc_id not in meera_doc_ids

        # Meera cannot delete Rahul's private doc
        assert (
            client.delete(f"/api/documents/{priv_doc_id}", headers=meera_headers).status_code == 403
        )

        # Grounded chat with citations using real FAISS search
        citation_provider = FakeProvider(
            scripted_turns=[
                LLMResult(
                    text="",
                    tool_calls=[
                        ToolCall(
                            name="search_documents",
                            args={"query": "Minimum attendance requirement 75 percent exams"},
                        )
                    ],
                ),
                LLMResult(
                    text="Minimum attendance is 75 percent [attendance_policy.pdf, p. 1].",
                ),
            ]
        )
        app.dependency_overrides[get_default_provider] = lambda: citation_provider
        chat_res = client.post(
            "/api/assistant/chat",
            json={"message": "What is the attendance policy?"},
            headers=meera_headers,
        )
        assert chat_res.status_code == 200
        body = chat_res.json()
        assert "search_documents" in body["tools_used"]
        assert body["no_relevant_documents_found"] is False
        assert any(
            s["document_id"] == inst_doc_id
            and s["filename"] == "attendance_policy.pdf"
            and s["page_number"] == 1
            for s in body["sources"]
        )

        # Meera searching for Rahul's private doc cannot retrieve it (high min similarity fallback)
        direct_search = store.search(
            query_embedding=_deterministic_embed("Quantum optics lab report due Monday"),
            allowed_document_ids={inst_doc_id},
            min_similarity=0.95,
        )
        assert direct_search == []

        # No-relevant-document fallback via assistant
        fallback_provider = FakeProvider(
            scripted_turns=[
                LLMResult(
                    text="",
                    tool_calls=[
                        ToolCall(
                            name="search_documents",
                            args={"query": "Cafeteria pizza recipe"},
                        )
                    ],
                ),
                LLMResult(
                    text="I could not find that information in the available documents.",
                ),
            ]
        )
        app.dependency_overrides[get_default_provider] = lambda: fallback_provider
        orig_min = config.RAG_MIN_SIMILARITY
        config.RAG_MIN_SIMILARITY = 0.99
        try:
            fb_res = client.post(
                "/api/assistant/chat",
                json={"message": "What is the cafeteria pizza recipe?"},
                headers=meera_headers,
            )
        finally:
            config.RAG_MIN_SIMILARITY = orig_min

        assert fb_res.status_code == 200
        fb_body = fb_res.json()
        assert fb_body["no_relevant_documents_found"] is True
        assert fb_body["sources"] == []

        # Deleting doc removes it from DB and FAISS index
        assert (
            client.delete(f"/api/documents/{priv_doc_id}", headers=rahul_headers).status_code == 204
        )
        assert (
            store.search(
                query_embedding=_deterministic_embed("Quantum optics lab report"),
                allowed_document_ids={priv_doc_id},
                min_similarity=0.0,
            )
            == []
        )
    finally:
        app.dependency_overrides.pop(get_default_provider, None)

