from datetime import datetime
from pydantic import BaseModel, ConfigDict


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    owner_id: int
    visibility: str
    original_filename: str
    mime_type: str
    file_size: int
    chunk_count: int
    created_at: datetime

