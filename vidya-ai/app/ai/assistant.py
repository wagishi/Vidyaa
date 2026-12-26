from datetime import datetime, timezone
import json
from typing import Any

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from app import config
from app.ai.provider import LLMProvider
from app.ai.rag import FaissVectorStore
from app.ai.tools import TOOL_DECLARATIONS, execute_tool
from app.database.models import Conversation, Message, User


MAX_TOOL_ROUNDS = 4


def build_system_instruction(user: User) -> str:
    role = user.role.lower()
    return (
        "You are Vidya AI, a helpful, honest school intelligence assistant.\n"
        f"The authenticated user is {user.name} (role: {role}).\n\n"
        "Strict rules:\n"
        "1. Use ONLY the provided tools to look up student records, attendance, "
        "risk analytics, support requests, or documents.\n"
        "2. Never guess or fabricate student data, attendance numbers, or citations.\n"
        "3. When answering questions about uploaded documents, rely ONLY on the "
        "passages returned by `search_documents`. Cite each source inline using "
        "[filename, p. N] (or [filename] when no page number is available).\n"
        "4. If `search_documents` returns no relevant passages, state clearly that "
        "the information was not found in the available documents.\n"
        "5. Never reveal information a user is not authorized to access. If a tool "
        "returns an access-denied error, politely explain you cannot share that data.\n"
        "6. Remember to note that attendance risk predictions come from a "
        "synthetic/demo ML model when reporting them."
    )


def _get_existing_conversation(
    user: User,
    conversation_id: int,
    db: Session,
) -> Conversation:
    conv = db.query(Conversation).filter(Conversation.id == conversation_id).first()
    if not conv:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )
    if conv.user_id != user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to access this conversation.",
        )
    return conv


def _build_citations(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[int, int]] = set()
    citations: list[dict[str, Any]] = []
    for chunk in chunks:
        key = (int(chunk["document_id"]), int(chunk["chunk_index"]))
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            {
                "document_id": int(chunk["document_id"]),
                "filename": str(chunk["filename"]),
                "page_number": chunk.get("page_number"),
                "chunk_index": int(chunk["chunk_index"]),
                "similarity": float(chunk["similarity"]),
            }
        )
    return citations


def run_assistant_chat(
    user: User,
    message: str,
    conversation_id: int | None,
    db: Session,
    provider: LLMProvider,
    vector_store: FaissVectorStore,
) -> dict[str, Any]:
    """
    Execute a role-aware chat turn with bounded history, safe server-side tools,
    RAG citation tracking, and persistent conversation storage.
    """
    conversation: Conversation | None = None
    recent_messages: list[Message] = []
    if conversation_id is not None:
        conversation = _get_existing_conversation(user, conversation_id, db)
        # Load bounded recent history (oldest -> newest)
        recent_messages = (
            db.query(Message)
            .filter(Message.conversation_id == conversation.id)
            .order_by(Message.created_at.desc(), Message.id.desc())
            .limit(config.MAX_CONVERSATION_HISTORY_MESSAGES)
            .all()
        )
        recent_messages.reverse()

    contents: list[dict[str, Any]] = [
        {"role": msg.role, "content": msg.content} for msg in recent_messages
    ]
    contents.append({"role": "user", "content": message})

    system_instruction = build_system_instruction(user)
    tools_used: list[str] = []
    retrieved_chunks: list[dict[str, Any]] = []
    no_relevant_docs = False
    reply_text = ""
    model_name = provider.model_name

    try:
        for _ in range(MAX_TOOL_ROUNDS):
            result = provider.generate(
                system_instruction=system_instruction,
                contents=contents,
                tool_declarations=TOOL_DECLARATIONS,
            )
            model_name = result.model_name or model_name

            if not result.tool_calls:
                reply_text = (result.text or "").strip()
                break

            if result.raw_content is not None:
                contents.append({"raw_content": result.raw_content})

            function_responses = []
            for call in result.tool_calls:
                safe_args = call.args if isinstance(call.args, dict) else {}
                tools_used.append(call.name)
                tool_output, chunks = execute_tool(
                    tool_name=call.name,
                    args=safe_args,
                    current_user=user,
                    db=db,
                    provider=provider,
                    vector_store=vector_store,
                    commit=False,
                )
                if call.name == "search_documents":
                    if tool_output.get("found") is False:
                        no_relevant_docs = True
                    elif chunks:
                        retrieved_chunks.extend(chunks)

                function_responses.append(
                    {
                        "name": call.name,
                        "response": tool_output,
                    }
                )

            contents.append({"role": "tool", "function_responses": function_responses})
        else:
            reply_text = (
                "I reached the maximum number of tool calls while answering your "
                "request. Please try rephrasing with a more specific question."
            )

        if not reply_text:
            reply_text = (
                "I could not generate a response from the available information."
                if not no_relevant_docs
                else "I could not find that information in the available documents."
            )

        citations = _build_citations(retrieved_chunks)

        # Create new conversation only after generation succeeds so failed calls
        # never leave orphaned empty conversations in the database.
        now = datetime.now(timezone.utc)
        if conversation is None:
            title = message.strip()[:80] or "New Conversation"
            conversation = Conversation(
                user_id=user.id,
                title=title,
                created_at=now,
                updated_at=now,
            )
            db.add(conversation)
            db.flush()
        else:
            conversation.updated_at = now

        # Persist user message, assistant response, and any flushed tool writes atomically
        user_msg = Message(
            conversation_id=conversation.id,
            role="user",
            content=message,
        )
        assistant_msg = Message(
            conversation_id=conversation.id,
            role="assistant",
            content=reply_text,
            sources_json=json.dumps(citations),
            tool_calls_json=json.dumps(tools_used),
        )
        db.add_all([user_msg, assistant_msg])
        db.commit()
    except Exception:
        db.rollback()
        raise

    return {
        "conversation_id": conversation.id,
        "reply": reply_text,
        "role": user.role.lower(),
        "tools_used": tools_used,
        "sources": citations,
        "no_relevant_documents_found": no_relevant_docs and not citations,
        "model_name": model_name,
    }

