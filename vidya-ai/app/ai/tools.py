from typing import Any

from fastapi import HTTPException
from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.ai.provider import LLMProvider
from app.ai.rag import FaissVectorStore
from app.api.attendance import (
    _get_student_attendance_records,
    calculate_attendance_summary,
)
from app.auth.authorization import verify_student_access
from app.database.models import Document, Student, SupportRequest, User
from app.ml.predictor import ModelNotAvailableError, predict_attendance_risk


TOOL_DECLARATIONS: list[dict[str, Any]] = [
    {
        "name": "get_authorized_students",
        "description": (
            "List all student profiles the currently authenticated user is "
            "authorized to view."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "get_attendance_summary",
        "description": (
            "Get attendance counts and percentage for a specific student ID "
            "that the authenticated user is authorized to access."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "student_id": {
                    "type": "integer",
                    "description": "ID of the student.",
                }
            },
            "required": ["student_id"],
        },
    },
    {
        "name": "get_attendance_risk",
        "description": (
            "Run the ML attendance risk predictor for an authorized student ID."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "student_id": {
                    "type": "integer",
                    "description": "ID of the student.",
                }
            },
            "required": ["student_id"],
        },
    },
    {
        "name": "get_high_risk_students",
        "description": (
            "Return an attendance risk overview across all students. "
            "Only available to teacher and principal roles."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "create_support_request",
        "description": (
            "Submit a support request on behalf of the authenticated user."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Recipient team or person (e.g. 'teacher', 'admin', 'principal').",
                },
                "message": {
                    "type": "string",
                    "description": "Details of the support request (max 500 chars).",
                },
            },
            "required": ["target", "message"],
        },
    },
    {
        "name": "search_documents",
        "description": (
            "Search uploaded school or personal documents (PDF, DOCX, TXT) "
            "that the authenticated user is authorized to access."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query for relevant document passages.",
                }
            },
            "required": ["query"],
        },
    },
]


def _get_scoped_students(current_user: User, db: Session) -> list[Student]:
    role = current_user.role.lower()
    if role in {"teacher", "principal"}:
        return db.query(Student).all()
    if role == "parent":
        return db.query(Student).filter(Student.parent_id == current_user.id).all()
    return db.query(Student).filter(Student.user_id == current_user.id).all()


def get_authorized_document_ids(current_user: User, db: Session) -> set[int]:
    """Return document IDs the authenticated user is permitted to read."""
    rows = (
        db.query(Document.id)
        .filter(
            or_(
                Document.owner_id == current_user.id,
                Document.visibility == "institution",
            )
        )
        .all()
    )
    return {int(row[0]) for row in rows}


def _parse_student_id(args: dict[str, Any]) -> int:
    raw = args.get("student_id")
    if isinstance(raw, bool) or raw is None:
        raise ValueError("student_id must be an integer.")
    if isinstance(raw, float) and not raw.is_integer():
        raise ValueError("student_id must be an integer.")
    try:
        student_id = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError("student_id must be an integer.") from exc
    if student_id <= 0:
        raise ValueError("student_id must be positive.")
    return student_id


def execute_tool(
    tool_name: str,
    args: dict[str, Any],
    current_user: User,
    db: Session,
    provider: LLMProvider,
    vector_store: FaissVectorStore,
    commit: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """
    Execute a single allowlisted server-side tool using the authenticated user's
    identity and permissions.

    When `commit=False`, database writes are flushed (so generated IDs are
    available) without committing, allowing the caller to commit or roll back
    atomically at the end of a multi-round turn.

    Returns (tool_result_dict, retrieved_chunks_for_citations).
    """
    try:
        if tool_name == "get_authorized_students":
            students = _get_scoped_students(current_user, db)
            return (
                {
                    "students": [
                        {
                            "id": s.id,
                            "name": s.name,
                            "class_name": s.class_name,
                        }
                        for s in students
                    ]
                },
                [],
            )

        if tool_name == "get_attendance_summary":
            student_id = _parse_student_id(args)
            student = verify_student_access(current_user, student_id, db)
            records = _get_student_attendance_records(student_id, db)
            return calculate_attendance_summary(student, records), []

        if tool_name == "get_attendance_risk":
            student_id = _parse_student_id(args)
            student = verify_student_access(current_user, student_id, db)
            records = _get_student_attendance_records(student_id, db)
            try:
                prediction = predict_attendance_risk(records)
            except ModelNotAvailableError as exc:
                return {"error": str(exc)}, []
            return (
                {
                    "student_id": student.id,
                    "student_name": student.name,
                    "class_name": student.class_name,
                    **prediction,
                },
                [],
            )

        if tool_name == "get_high_risk_students":
            if current_user.role.lower() not in {"teacher", "principal"}:
                return (
                    {
                        "error": (
                            "Access denied: only teacher and principal accounts "
                            "can view school-wide attendance risk."
                        )
                    },
                    [],
                )
            students = db.query(Student).all()
            high_risk: list[dict[str, Any]] = []
            counts = {"Low": 0, "Medium": 0, "High": 0, "Insufficient Data": 0}
            for s in students:
                records = _get_student_attendance_records(s.id, db)
                try:
                    pred = predict_attendance_risk(records)
                except ModelNotAvailableError as exc:
                    return {"error": str(exc)}, []
                cat = pred["risk_category"]
                counts[cat] = counts.get(cat, 0) + 1
                if cat == "High":
                    high_risk.append(
                        {
                            "student_id": s.id,
                            "student_name": s.name,
                            "class_name": s.class_name,
                            "attendance_percentage": pred["attendance_percentage"],
                            "risk_probability": pred["risk_probability"],
                            "main_factors": pred["main_factors"],
                        }
                    )
            return (
                {
                    "total_students": len(students),
                    "risk_counts": counts,
                    "high_risk_students": high_risk,
                    "is_synthetic_demo_model": True,
                },
                [],
            )

        if tool_name == "create_support_request":
            raw_target = args.get("target")
            raw_message = args.get("message")
            target = raw_target.strip() if isinstance(raw_target, str) else ""
            message = raw_message.strip() if isinstance(raw_message, str) else ""
            if not target or not message:
                return {"error": "Both target and message are required."}, []
            if len(target) > 50 or len(message) > 500:
                return {"error": "target max 50 chars; message max 500 chars."}, []

            req = SupportRequest(
                user_id=current_user.id,
                target=target,
                message=message,
                status="submitted",
            )
            db.add(req)
            if commit:
                db.commit()
            else:
                db.flush()
            db.refresh(req)
            return (
                {
                    "support_request_id": req.id,
                    "target": req.target,
                    "status": req.status,
                },
                [],
            )

        if tool_name == "search_documents":
            query = str(args.get("query", "")).strip()
            if not query:
                return {"error": "Search query cannot be empty."}, []
            allowed_ids = get_authorized_document_ids(current_user, db)
            if not allowed_ids:
                return (
                    {
                        "found": False,
                        "message": "No accessible documents found for this user.",
                        "chunks": [],
                    },
                    [],
                )
            query_vec = provider.embed_texts([query])[0]
            chunks = vector_store.search(
                query_embedding=query_vec,
                allowed_document_ids=allowed_ids,
            )
            if not chunks:
                return (
                    {
                        "found": False,
                        "message": "No relevant passages were found in the accessible documents.",
                        "chunks": [],
                    },
                    [],
                )
            return (
                {
                    "found": True,
                    "chunks": [
                        {
                            "document_id": c["document_id"],
                            "filename": c["filename"],
                            "page_number": c["page_number"],
                            "chunk_index": c["chunk_index"],
                            "similarity": c["similarity"],
                            "text": c["text"],
                        }
                        for c in chunks
                    ],
                },
                chunks,
            )

        return {"error": f"Unknown or disallowed tool: {tool_name}"}, []
    except HTTPException as exc:
        return {"error": exc.detail, "status_code": exc.status_code}, []
    except ValueError as exc:
        return {"error": str(exc)}, []

