import json

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy.orm import Session

from app.ai.assistant import run_assistant_chat
from app.ai.provider import LLMProvider, ProviderError, get_default_provider
from app.ai.rag import FaissVectorStore
from app.auth.authorization import get_current_user
from app.database.database import get_db
from app.database.models import Conversation, Message, User
from app.schemas.assistant import (
    ChatRequest,
    ChatResponse,
    ConversationSummary,
    MessageResponse,
    SourceCitation,
)


router = APIRouter(
    prefix="/api/assistant",
    tags=["Assistant"],
)


def get_vector_store() -> FaissVectorStore:
    return FaissVectorStore()


@router.post("/chat", response_model=ChatResponse)
def chat(
    payload: ChatRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    provider: LLMProvider = Depends(get_default_provider),
    vector_store: FaissVectorStore = Depends(get_vector_store),
):
    """Send a message to the role-aware Gemini assistant."""
    message = payload.message.strip()
    if not message:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Message cannot be empty or whitespace only.",
        )

    try:
        return run_assistant_chat(
            user=current_user,
            message=message,
            conversation_id=payload.conversation_id,
            db=db,
            provider=provider,
            vector_store=vector_store,
        )
    except ProviderError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=str(exc),
        ) from exc


@router.get("/conversations", response_model=list[ConversationSummary])
def list_conversations(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List conversations belonging to the authenticated user."""
    return (
        db.query(Conversation)
        .filter(Conversation.user_id == current_user.id)
        .order_by(Conversation.updated_at.desc(), Conversation.id.desc())
        .all()
    )


@router.get(
    "/conversations/{conversation_id}/messages",
    response_model=list[MessageResponse],
)
def get_conversation_messages(
    conversation_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Return messages for a conversation owned by the authenticated user."""
    conv = db.query(Conversation).filter(Conversation.id == conversation_id).first()
    if not conv:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )
    if conv.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to access this conversation.",
        )

    messages = (
        db.query(Message)
        .filter(Message.conversation_id == conversation_id)
        .order_by(Message.created_at.asc(), Message.id.asc())
        .all()
    )
    return [
        MessageResponse(
            id=m.id,
            conversation_id=m.conversation_id,
            role=m.role,
            content=m.content,
            tools_used=json.loads(m.tool_calls_json) if m.tool_calls_json else [],
            sources=[
                SourceCitation(**s)
                for s in (json.loads(m.sources_json) if m.sources_json else [])
            ],
            created_at=m.created_at,
        )
        for m in messages
    ]


@router.delete(
    "/conversations/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_conversation(
    conversation_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Delete a conversation owned by the authenticated user."""
    conv = db.query(Conversation).filter(Conversation.id == conversation_id).first()
    if not conv:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Conversation not found.",
        )
    if conv.user_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to delete this conversation.",
        )

    db.delete(conv)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)

