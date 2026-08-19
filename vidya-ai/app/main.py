from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.attendance import router as attendance_router

from app.api.students import router as students_router



app = FastAPI(
    title="Vidya AI",
    description="Human-Like AI School Assistant",
    version="1.0.0"
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


app.include_router(students_router)
app.include_router(attendance_router)


@app.get("/")
def root():
    return {
        "message": "Vidya AI is running!",
        "status": "online"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }