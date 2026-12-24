# Vidyaa Development Progress

## Stage 1: Repository & Environment
- [x] Fix moved virtual environment (fresh `.venv` created at `vidya-ai/.venv` with Python 3.12.0; old `.venv/` untracked from Git)
- [x] Create minimal, reproducible `vidya-ai/requirements.txt`
- [x] Add root-level `.gitignore`
- [x] Untrack `.venv/` from Git and ensure `.db`, `.env`, and generated files are ignored
- [x] Remove accidental `=2.0` file
- [x] Verify backend startup (`FastAPI app loaded: Vidya AI 1.0.0`) and all existing tests (`9 passed in 0.19s`)

## Stage 2: Authentication & Authorization
- [x] Argon2id password hashing (`argon2-cffi`) and JWT creation/verification (`PyJWT`)
- [x] Environment-based config (`app/config.py`) with no hardcoded secrets
- [x] Auth endpoints: `POST /api/auth/register`, `POST /api/auth/login`, `GET /api/auth/me`
- [x] Role-based access control for `student`, `parent`, `teacher`, and `principal`
- [x] Parent-child ownership verified using authenticated JWT identity (never trusting URL `parent_id`)
- [x] Protected student and attendance endpoints with HTTP 401/403 enforcement
- [x] Environment-based CORS configuration (wildcard `*` stripped)
- [x] Auth & RBAC test suite (`18 passed, 2 warnings in 1.79s`)
- [x] Updated `.env.example`, `README.md`, and `DEVELOPMENT_PROGRESS.md`

## Stage 3: Machine Learning (Attendance Risk Prediction)
- [x] Inspected existing `Student`, `Attendance`, and `User` schema; derived 8 leak-free features solely from `(date, status)` records
- [x] Built reproducible synthetic/demo training pipeline (`app/ml/train.py`, fixed seed `42`, strict observation vs future outcome windows)
- [x] Compared `DummyClassifier` baseline vs `LogisticRegression` vs `RandomForestClassifier`; saved best pipeline (`logistic_regression`, `joblib`) and `metrics.json`
- [x] Created safe prediction service (`app/ml/predictor.py`) with explanations, recommendations, and graceful handling of empty/invalid records
- [x] Added authenticated endpoint `GET /api/analytics/attendance-risk/{student_id}` enforcing existing RBAC
- [x] Added ML & analytics API tests (`24 passed, 2 warnings in 3.71s`)
- [x] Updated `README.md` and `DEVELOPMENT_PROGRESS.md` with metrics and synthetic-data disclaimer

## Stage 4: Gemini AI Assistant & RAG
- [x] Integrated official `google-genai` SDK behind isolated `LLMProvider` interface (`app/ai/provider.py`) with graceful errors for missing key, timeout, rate limits, and API errors
- [x] Added persistent `Conversation`, `Message`, and `Document` SQLAlchemy models (`app/database/models.py`)
- [x] Implemented explicit, allowlisted server-side tools (`app/ai/tools.py`) reusing existing attendance, ML analytics, `SupportRequest`, and auth helpers
- [x] Implemented role-aware assistant orchestrator (`app/ai/assistant.py`) with bounded history, verified citations, and no-relevant-document fallback
- [x] Implemented PDF/DOCX/TXT upload validation, safe UUID storage, extraction, overlapping chunking, Gemini embeddings, and FAISS cosine-similarity store (`app/ai/rag.py`)
- [x] Added endpoints for `/api/assistant/*` and `/api/documents/*`
- [x] Added Stage 4 tests mocking only the external Gemini API (`32 passed, 1 warning in 4.77s`)
- [x] Verified live Gemini API via `vidya-ai/.venv`:
  - `GEMINI_MODEL` updated from deprecated `gemini-2.5-flash` to `gemini-3.5-flash-lite`
  - Live generation (`gemini-3.5-flash-lite`) -> `OK`
  - Live embeddings (`gemini-embedding-001`) -> `3072`-dim vectors
  - Live `GeminiProvider` + `FaissVectorStore` RAG retrieval -> top hit `policy.txt`, page 1, similarity `0.8764`

## Stage 5A: Frontend Integration (Streamlit)
- [x] Created `frontend/api_client.py` connecting to all FastAPI endpoints with structured error handling
- [x] Rebuilt `frontend/streamlit_app.py` with Sign In / Register / Logout, JWT session state storage, `/api/auth/me` verification, and automatic `401` session expiration handling
- [x] Added role-based dashboards (`student`, `parent`, `teacher`, `principal`) backed strictly by real API data; student and parent dashboards now display risk probability, model confidence, and contributing factors where available
- [x] Connected AI Assistant chat, conversation history, creation/deletion, tool indicators, grounded source citations, and explicit error banners
- [x] Added Document Management (PDF/DOCX/TXT upload, visibility controls for staff, listing, deletion)
- [x] Added Attendance Analytics view with risk badges, probabilities, confidence, factors, recommendations, charts, and experimental synthetic-model disclaimer
- [x] Added `tests/test_frontend_client.py` integration tests + Streamlit `AppTest` smoke test (`36 passed, 1 warning in 9.67s`)

## Stage 5B: CI/CD & Deployment (Next)
- [ ] GitHub Actions CI workflow
- [ ] Containerization / deployment configuration
- [ ] End-to-end manual browser verification screenshots & demo script
