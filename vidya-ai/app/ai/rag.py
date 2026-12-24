import io
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import faiss
import numpy as np
from fastapi import HTTPException, status

from app import config


ALLOWED_EXTENSIONS: dict[str, set[str]] = {
    ".pdf": {"application/pdf"},
    ".docx": {
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/octet-stream",
    },
    ".txt": {"text/plain", "application/octet-stream"},
}

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150


def validate_upload_file(
    filename: str | None,
    content_type: str | None,
    data: bytes,
    max_size_mb: int | None = None,
) -> tuple[str, str, str]:
    """
    Validate extension, MIME type, filename safety, and byte size.

    Returns (safe_original_filename, extension, normalized_mime_type).
    """
    if not filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="A filename is required.",
        )

    # Strip any directory components to prevent path traversal
    safe_name = Path(filename.replace("\\", "/")).name.strip()
    if not safe_name or safe_name in {".", ".."}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid filename.",
        )

    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{ext}'. Allowed types: .pdf, .docx, .txt.",
        )

    mime = (content_type or "application/octet-stream").split(";")[0].strip().lower()
    if mime not in ALLOWED_EXTENSIONS[ext]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"MIME type '{mime}' does not match file extension '{ext}'.",
        )

    if not data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    limit_mb = max_size_mb if max_size_mb is not None else config.MAX_UPLOAD_SIZE_MB
    max_bytes = limit_mb * 1024 * 1024
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=f"File exceeds the maximum allowed size of {limit_mb} MB.",
        )

    return safe_name, ext, mime


def save_uploaded_bytes(
    data: bytes,
    extension: str,
    upload_dir: Path | None = None,
) -> tuple[str, Path]:
    """Save file bytes under a unique UUID filename, preventing path traversal."""
    base_dir = (upload_dir or config.UPLOAD_DIR).resolve()
    base_dir.mkdir(parents=True, exist_ok=True)

    stored_filename = f"{uuid4().hex}{extension.lower()}"
    target_path = (base_dir / stored_filename).resolve()

    if target_path.parent != base_dir:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Unsafe storage path detected.",
        )

    target_path.write_bytes(data)
    return stored_filename, target_path


def delete_stored_file(stored_filename: str, upload_dir: Path | None = None) -> None:
    """Safely delete a previously stored document file if it exists."""
    base_dir = (upload_dir or config.UPLOAD_DIR).resolve()
    safe_name = Path(stored_filename).name
    target_path = (base_dir / safe_name).resolve()
    if target_path.parent == base_dir and target_path.exists():
        target_path.unlink()


def extract_text_segments(data: bytes, extension: str) -> list[tuple[int | None, str]]:
    """
    Extract (page_number, text) segments from PDF, DOCX, or TXT bytes.

    Page numbers are 1-indexed for PDFs and None for DOCX/TXT.
    """
    ext = extension.lower()
    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        segments: list[tuple[int | None, str]] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                segments.append((idx, text))
        return segments

    if ext == ".docx":
        from docx import Document as DocxDocument

        doc = DocxDocument(io.BytesIO(data))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        combined = "\n".join(paragraphs)
        return [(None, combined)] if combined else []

    if ext == ".txt":
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = data.decode("latin-1")
        cleaned = text.strip()
        return [(None, cleaned)] if cleaned else []

    raise ValueError(f"Unsupported extension for extraction: {extension}")


def chunk_segments(
    segments: list[tuple[int | None, str]],
    document_id: int,
    owner_id: int,
    visibility: str,
    filename: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Split extracted segments into overlapping chunks with provenance metadata."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size.")

    step = chunk_size - overlap
    chunks: list[dict[str, Any]] = []
    chunk_index = 0

    for page_number, text in segments:
        normalized = " ".join(text.split())
        if not normalized:
            continue

        start = 0
        while start < len(normalized):
            end = start + chunk_size
            piece = normalized[start:end].strip()
            if piece:
                chunks.append(
                    {
                        "document_id": document_id,
                        "owner_id": owner_id,
                        "visibility": visibility,
                        "filename": filename,
                        "page_number": page_number,
                        "chunk_index": chunk_index,
                        "text": piece,
                    }
                )
                chunk_index += 1
            if end >= len(normalized):
                break
            start += step

    return chunks


def _normalize_vectors(vectors: list[list[float]]) -> np.ndarray:
    arr = np.asarray(vectors, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return arr / norms


class FaissVectorStore:
    """
    Persistent local FAISS cosine-similarity vector store (`IndexFlatIP` on
    L2-normalized vectors) paired with a JSON metadata sidecar.
    """

    def __init__(self, store_dir: Path | None = None):
        self.store_dir = (store_dir or config.VECTOR_STORE_DIR).resolve()
        self.index_path = self.store_dir / "index.faiss"
        self.metadata_path = self.store_dir / "metadata.json"

    def _ensure_dir(self) -> None:
        self.store_dir.mkdir(parents=True, exist_ok=True)

    def _load(self) -> tuple[faiss.IndexFlatIP | None, list[dict[str, Any]]]:
        if not self.index_path.exists() or not self.metadata_path.exists():
            return None, []
        index = faiss.read_index(str(self.index_path))
        metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        return index, metadata

    def _save(self, index: faiss.IndexFlatIP | None, metadata: list[dict[str, Any]]) -> None:
        self._ensure_dir()
        if index is None or not metadata:
            if self.index_path.exists():
                self.index_path.unlink()
            self.metadata_path.write_text("[]", encoding="utf-8")
            return
        faiss.write_index(index, str(self.index_path))
        self.metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    def add_chunks(
        self,
        chunks: list[dict[str, Any]],
        embeddings: list[list[float]],
    ) -> None:
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise ValueError("Number of chunks must match number of embeddings.")

        matrix = _normalize_vectors(embeddings)
        dim = matrix.shape[1]

        index, metadata = self._load()
        if index is None:
            index = faiss.IndexFlatIP(dim)
        elif index.d != dim:
            raise ValueError(
                f"Embedding dimension mismatch: index has {index.d}, got {dim}."
            )

        index.add(matrix)
        metadata.extend(chunks)
        self._save(index, metadata)

    def search(
        self,
        query_embedding: list[float],
        allowed_document_ids: set[int],
        top_k: int | None = None,
        min_similarity: float | None = None,
    ) -> list[dict[str, Any]]:
        """
        Search for similar chunks restricted strictly to `allowed_document_ids`.
        """
        if not allowed_document_ids:
            return []

        index, metadata = self._load()
        if index is None or not metadata or index.ntotal == 0:
            return []

        k = top_k if top_k is not None else config.RAG_TOP_K
        threshold = (
            min_similarity if min_similarity is not None else config.RAG_MIN_SIMILARITY
        )

        query_vec = _normalize_vectors([query_embedding])
        if query_vec.shape[1] != index.d:
            raise ValueError(
                f"Query embedding dimension {query_vec.shape[1]} does not match index {index.d}."
            )

        # Search all stored vectors so post-filtering by authorization never misses hits
        scores, indices = index.search(query_vec, int(index.ntotal))
        results: list[dict[str, Any]] = []

        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(metadata):
                continue
            item = metadata[idx]
            if int(item["document_id"]) not in allowed_document_ids:
                continue
            similarity = float(score)
            if similarity < threshold:
                continue
            results.append(
                {
                    **item,
                    "similarity": round(similarity, 4),
                }
            )
            if len(results) >= k:
                break

        return results

    def delete_document(self, document_id: int) -> int:
        """Remove all vectors belonging to `document_id` and rebuild the flat index."""
        index, metadata = self._load()
        if index is None or not metadata:
            return 0

        keep_indices = [
            i for i, item in enumerate(metadata) if int(item["document_id"]) != document_id
        ]
        removed_count = len(metadata) - len(keep_indices)
        if removed_count == 0:
            return 0

        if not keep_indices:
            self._save(None, [])
            return removed_count

        dim = index.d
        new_index = faiss.IndexFlatIP(dim)
        reconstructed = np.vstack([index.reconstruct(i) for i in keep_indices]).astype(
            np.float32
        )
        new_index.add(reconstructed)
        new_metadata = [metadata[i] for i in keep_indices]
        self._save(new_index, new_metadata)
        return removed_count

