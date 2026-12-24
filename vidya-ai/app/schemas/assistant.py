from datetime import datetime
from pydantic import BaseModel, ConfigDict, Field


class SourceCitation(BaseModel):
    document_id: int
    filename: str
    page_number: int | None = None
    chunk_index: int
    similarity: float


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    conversation_id: int | None = None


class ChatResponse(BaseModel):
    conversation_id: int
    reply: str
    role: str
    tools_used: list[str]
    sources: list[SourceCitation]
    no_relevant_documents_found: bool = False
    model_name: str


class ConversationSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    title: str
    created_at: datetime
    updated_at: datetime


class MessageResponse(BaseModel):
    id: int
    conversation_id: int
    role: str
    content: str
    tools_used: list[str]
    sources: list[SourceCitation]
    created_at: datetime

