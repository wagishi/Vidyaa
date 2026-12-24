from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Response,
    UploadFile,
    status,
)
from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.ai.provider import LLMProvider, ProviderError, get_default_provider
from app.ai.rag import (
    FaissVectorStore,
    chunk_segments,
    delete_stored_file,
    extract_text_segments,
    save_uploaded_bytes,
    validate_upload_file,
)
from app.api.assistant import get_vector_store
from app.auth.authorization import get_current_user
from app.database.database import get_db
from app.database.models import Document, User
from app.schemas.documents import DocumentResponse


router = APIRouter(
    prefix="/api/documents",
    tags=["Documents"],
)


@router.post(
    "/upload",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_document(
    file: UploadFile = File(...),
    visibility: str = Form("private"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    provider: LLMProvider = Depends(get_default_provider),
    vector_store: FaissVectorStore = Depends(get_vector_store),
):
    """
    Upload a PDF, DOCX, or TXT document, extract and chunk text, embed chunks
    using Gemini embeddings, and store them in FAISS with access metadata.
    """
    vis = visibility.strip().lower()
    if vis not in {"private", "institution"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="visibility must be 'private' or 'institution'.",
        )
    if vis == "institution" and current_user.role.lower() not in {"teacher", "principal"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only teacher and principal accounts can publish institution-wide documents.",
        )

    data = await file.read()
    safe_name, ext, mime_type = validate_upload_file(
        filename=file.filename,
        content_type=file.content_type,
        data=data,
    )

    try:
        segments = extract_text_segments(data, ext)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to extract text from document: {exc}",
        ) from exc

    if not segments:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No readable text could be extracted from the uploaded document.",
        )

    stored_filename, _ = save_uploaded_bytes(data, ext)
    doc = Document(
        owner_id=current_user.id,
        visibility=vis,
        original_filename=safe_name,
        stored_filename=stored_filename,
        mime_type=mime_type,
        file_size=len(data),
        chunk_count=0,
    )
    db.add(doc)
    db.flush()

    chunks = chunk_segments(
        segments=segments,
        document_id=doc.id,
        owner_id=current_user.id,
        visibility=vis,
        filename=safe_name,
    )
    if not chunks:
        db.rollback()
        delete_stored_file(stored_filename)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No text chunks could be created from the uploaded document.",
        )

    try:
        embeddings = provider.embed_texts([c["text"] for c in chunks])
        vector_store.add_chunks(chunks, embeddings)
    except ProviderError as exc:
        db.rollback()
        delete_stored_file(stored_filename)
        raise HTTPException(
            status_code=exc.status_code,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        db.rollback()
        delete_stored_file(stored_filename)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to index document embeddings: {exc}",
        ) from exc

    doc.chunk_count = len(chunks)
    db.commit()
    db.refresh(doc)
    return doc


@router.get("/", response_model=list[DocumentResponse])
def list_documents(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """List documents the authenticated user is authorized to access."""
    return (
        db.query(Document)
        .filter(
            or_(
                Document.owner_id == current_user.id,
                Document.visibility == "institution",
            )
        )
        .order_by(Document.created_at.desc(), Document.id.desc())
        .all()
    )


@router.delete("/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(
    document_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    vector_store: FaissVectorStore = Depends(get_vector_store),
):
    """
    Delete a document and its FAISS vectors.

    Only the document owner or a principal can delete a document.
    """
    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document not found.",
        )

    is_owner = doc.owner_id == current_user.id
    is_principal = current_user.role.lower() == "principal"
    if not (is_owner or is_principal):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Not authorized to delete this document.",
        )

    stored_filename = doc.stored_filename
    vector_store.delete_document(doc.id)
    delete_stored_file(stored_filename)
    db.delete(doc)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)

