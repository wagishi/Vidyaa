from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.analytics import router as analytics_router
from app.api.assistant import router as assistant_router
from app.api.attendance import router as attendance_router
from app.api.auth import router as auth_router
from app.api.documents import router as documents_router
from app.api.students import router as students_router
from app.config import get_cors_allowed_origins


app = FastAPI(
    title="Vidya AI",
    description="Human-Like AI School Assistant",
    version="1.0.0",
)

allowed_origins = get_cors_allowed_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=bool(allowed_origins),
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

app.include_router(auth_router)
app.include_router(students_router)
app.include_router(attendance_router)
app.include_router(analytics_router)
app.include_router(assistant_router)
app.include_router(documents_router)


@app.get("/")
def root():
    return {
        "message": "Vidya AI is running!",
        "status": "online",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
    }
