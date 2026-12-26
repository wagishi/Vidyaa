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
- [x] Added role-based dashboards (`student`, `parent`, `teacher`, `principal`) backed strictly by real API data; student and parent dashboards display risk probability, model confidence, and contributing factors where available
- [x] Connected AI Assistant chat, conversation history, creation/deletion, tool indicators, grounded source citations, and explicit error banners
- [x] Added Document Management (PDF/DOCX/TXT upload, visibility controls for staff, listing, deletion)
- [x] Added Attendance Analytics view with risk badges, probabilities, confidence, factors, recommendations, charts, and experimental synthetic-model disclaimer
- [x] Added `tests/test_frontend_client.py` integration tests + Streamlit `AppTest` smoke test (`36 passed, 1 warning in 9.67s`)

## Stage 5B: CI/CD
- [x] GitHub Actions CI workflow (`.github/workflows/ci.yml`: install deps, `compileall`, RAG dataset validation, `pytest -v`, backend import check)

## Stage 6A: RAG Retrieval & Answer Evaluation
- [x] Synthetic policy dataset (`evaluation/rag_dataset.json`), retrieval & answer evaluation scripts (`evaluation/evaluate_rag.py`, `evaluation/evaluate_answers.py`), and `tests/test_rag_answer_evaluation.py`
- [x] Reported synthetic benchmark metrics: Recall@1 `1.0`, Recall@3 `1.0`, Recall@5 `1.0`, MRR `1.0`, answer eval `100%` (7 cases — small synthetic policy dataset, not real-world accuracy)

## Stage 6B: Production AI Assistant Evaluation & Hardening
- [x] Prior tests passing: `test_assistant_executes_tool_and_uses_result`, `test_assistant_handles_unauthorized_tool_request`, `test_assistant_stops_after_maximum_tool_rounds`
- [x] Fixed upstream exception sanitization in `app/ai/provider.py` (unexpected HTTP 502 errors no longer echo raw exception text or potential secrets)
- [x] Hardened `GeminiProvider.generate` against malformed `function_call` objects (missing name / non-dict args) and `ValueError` from `response.text`
- [x] Fixed orphaned empty `Conversation` bug in `app/ai/assistant.py` (new conversations are now created and committed atomically only after generation succeeds)
- [x] Fixed whitespace-only provider replies in `app/ai/assistant.py` (`(result.text or "").strip()`) and guarded non-dict `call.args`
- [x] Fixed tool input validation in `app/ai/tools.py` (`_parse_student_id` rejects non-integer floats; `create_support_request` rejects non-string `None` instead of coercing to `"None"`)
- [x] Added 8 Stage 6B test suites in `tests/test_ai_rag.py` (`58 passed, 1 warning in 9.19s`)

## Stage 7: Transaction Safety, Cleanup & Docker Deployment Prep
- [x] Fixed `create_support_request` transaction safety: added `commit: bool = True` to `execute_tool` (`db.flush()` when `commit=False`), wrapped `run_assistant_chat` tool loop + final save in a single atomic commit with `db.rollback()` on any exception
- [x] Added regression test `test_support_request_commits_atomically_on_success_and_rolls_back_on_failure` covering success, failure on new conversation, and failure on existing conversation
- [x] Inspected stale log files (`evaluation_error.txt` and `vidya-ai/evaluation_error.txt`, confirmed `evaluation/reports/rag_evaluation.json` exists); neither file remains in the working tree
- [x] Created `vidya-ai/.dockerignore`, `vidya-ai/Dockerfile.backend`, `vidya-ai/Dockerfile.frontend`, `vidya-ai/docker-entrypoint-backend.sh`, and `vidya-ai/docker-compose.yml` (non-root user, `/health` & `/_stcore/health` checks, named persistent volumes `vidya_data` and `vidya_ml_artifacts`, localhost-only port bindings, no secrets baked in)
- [x] Added `VIDYAA_API_URL` placeholder to `vidya-ai/.env.example`
- [x] Final verification:
  - `python -m compileall -q app frontend tests evaluation` -> exit code `0`
  - RAG dataset validation & backend import checks (`.github/workflows/ci.yml`) -> passed
  - Static Docker & `.env.example` validation -> `PASSED` (Docker CLI is not installed in this environment, so live image builds were not run)
  - Git secret/tracking check -> zero `.env`, `.venv`, `.db`, `.joblib`, `.pkl`, or `evaluation_error.txt` files tracked
  - `python -m pytest -v` -> **`59 passed, 1 warning in 12.36s`**
- [x] Updated `vidya-ai/README.md` with complete local, Docker, testing, CI, environment, and limitations documentation
- [ ] Optional next step before internship demos: run `docker compose up --build` on a machine with Docker Desktop installed, and capture desktop/mobile screenshots for `vidya-ai/demo/`
