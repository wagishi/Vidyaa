from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.attendance import router as attendance_router
from app.api.students import router as students_router


app = FastAPI(
    title="Vidyaa AI",
    description="AI-powered School Assistant API",
    version="1.1.0",
)

# Development origins for the local Streamlit frontend.
# Replace/add the deployed frontend origin before production deployment.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["*"],
)

app.include_router(students_router)
app.include_router(attendance_router)


@app.get("/")
def root():
    return {
        "message": "Vidyaa AI backend is running!",
        "status": "online",
        "version": "1.1.0",
    }


@app.get("/health")
def health():
    return {"status": "healthy"}
