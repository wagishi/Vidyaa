# Vidya AI

AI-powered school assistant with role-based access control, attendance analytics, and upcoming AI/RAG capabilities.

## Project Structure

```
vidya-ai/
├── .venv/                 # Active Python virtual environment
├── app/                   # Application source code
│   ├── main.py            # FastAPI entry point & CORS config
│   ├── config.py          # Environment-based configuration
│   ├── ai/                # Gemini provider, safe tools, RAG/FAISS, orchestrator
│   ├── api/               # REST routers: auth, students, attendance, analytics, assistant, documents
│   ├── auth/              # Password hashing, JWT security, RBAC
│   ├── database/          # SQLAlchemy setup, models, init & seed scripts
│   ├── ml/                # Attendance risk features, training, and predictor
│   ├── schemas/           # Pydantic request/response schemas
│   ├── voice/             # Speech-to-text, text-to-speech (future)
│   └── avatar/            # Avatar & animation (future)
├── frontend/
│   ├── api_client.py      # HTTP client for FastAPI backend
│   └── streamlit_app.py   # Role-aware Streamlit UI
├── tests/                 # Automated pytest suite
├── data/                  # SQLite database files (ignored by git)
├── docs/                  # Technical documentation
└── demo/                  # Demo scripts and recordings
```

## Quick Start

Run commands from the `vidya-ai/` directory using `vidya-ai/.venv`:

```powershell
# 1. Create and activate virtual environment (already created locally at vidya-ai/.venv)
python -m venv .venv
.venv\Scripts\activate       # Windows
# source .venv/bin/activate  # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
copy .env.example .env
# Edit .env and set JWT_SECRET_KEY and DEMO_SEED_PASSWORD
# Generate a strong JWT secret with:
# python -c "import secrets; print(secrets.token_urlsafe(32))"

# 4. Initialize and seed the database
python -m app.database.init_db
python -m app.database.seed

# 5. Run the API server (Terminal 1)
uvicorn app.main:app --reload

# 6. Run the Streamlit frontend (Terminal 2)
streamlit run frontend/streamlit_app.py

# 7. Run tests
pytest -v
```

## Authentication & Authorization

Vidya AI uses **Argon2id** password hashing (`argon2-cffi`) and signed **JWT** Bearer tokens (`PyJWT`).

### Environment Variables

| Variable | Description | Example |
|---|---|---|
| `JWT_SECRET_KEY` | **Required.** Secret key used to sign JWTs. Never commit real values. | Generate with `secrets.token_urlsafe(32)` |
| `JWT_ALGORITHM` | JWT signing algorithm | `HS256` |
| `ACCESS_TOKEN_EXPIRE_MINUTES` | Access token lifetime in minutes | `30` |
| `CORS_ALLOWED_ORIGINS` | Comma-separated allowed browser origins (`*` is stripped) | `http://localhost:8501,http://127.0.0.1:8501` |
| `DEMO_SEED_PASSWORD` | Password assigned to seeded demo accounts when running `app.database.seed` | Set locally in `.env` |
| `GEMINI_API_KEY` | **Required for live AI/RAG.** Google Gemini API key. Never commit real values. | Set locally in `.env` |
| `GEMINI_MODEL` | Gemini generation model | `gemini-3.5-flash-lite` |
| `GEMINI_EMBEDDING_MODEL` | Gemini embedding model | `gemini-embedding-001` |
| `GEMINI_TIMEOUT_SECONDS` | Request timeout for Gemini calls | `30` |
| `MAX_CONVERSATION_HISTORY_MESSAGES` | Recent messages included in context | `12` |
| `MAX_UPLOAD_SIZE_MB` | Max upload size for PDF/DOCX/TXT | `10` |
| `RAG_TOP_K` | Maximum document chunks returned per search | `4` |
| `RAG_MIN_SIMILARITY` | Minimum cosine similarity threshold | `0.25` |
| `VIDYAA_API_URL` | Backend URL used by the Streamlit frontend (`docker-compose.yml` overrides to `http://backend:8000`) | `http://127.0.0.1:8000` |

### Roles & Access Scope

| Role | Access |
|---|---|
| `student` | Own student record and own attendance only |
| `parent` | Linked children's student records and attendance only |
| `teacher` | All students and attendance records |
| `principal` | All students and attendance records |

Self-registration (`POST /api/auth/register`) only allows `student` and `parent` accounts so callers cannot self-assign privileged roles (`teacher` or `principal`). Seeded demo usernames are `student_rahul`, `student_ananya`, `parent_rahul`, `parent_ananya`, `teacher_sharma`, and `principal_mehta`.

## Attendance Risk Prediction (ML — Demo Model)

> **Important Limitation:** The current repository has no real historical semester-end shortage outcomes. The model is trained on a clearly labeled **synthetic/demo dataset** (1,200 simulated students, `random_seed=42`). All metrics below measure performance on the synthetic test split only and **must not** be interpreted as real-world predictive accuracy.

### Features (Strictly Past/Current — No Future Leakage)

All 8 features are computed solely from existing `Attendance(date, status)` records in `app/ml/features.py` (shared between training and inference):

- `attendance_percentage` — Overall percentage of recorded classes attended
- `total_classes` — Total valid classes observed so far
- `classes_attended` / `classes_missed` — Counts of `"present"` and `"absent"` classes
- `recent_attendance_percentage` — Attendance percentage across the last 7 classes
- `recent_trend` — `recent_attendance_percentage - attendance_percentage`
- `consecutive_absences` — Current trailing streak of consecutive absences
- `max_consecutive_absences` — Longest consecutive absence streak observed

### Target Definition & Leakage Prevention

- Each synthetic student has an observation window (`15–35` classes) used **only for features** and a separate future window (`30` classes) used **only for the target label**.
- Target classes: `High` (`< 75%` future attendance), `Medium` (`75%–85%`), `Low` (`>= 85%`).
- Stratified student-level split: `900` train / `300` test (`Low=456`, `Medium=279`, `High=465` total).

### Training & Evaluation Metrics (Synthetic Test Split)

```powershell
# Train and save the pipeline (outputs app/ml/artifacts/attendance_risk_model.joblib and metrics.json)
python -m app.ml.train
```

| Model | Macro Precision | Macro Recall | Macro F1 | Confusion Matrix (`[Low, Medium, High]`) |
|---|---:|---:|---:|---|
| `baseline_dummy_most_frequent` | 0.1289 | 0.3333 | 0.1859 | `[[0, 0, 114], [0, 0, 70], [0, 0, 116]]` |
| `logistic_regression` *(selected)* | **0.5591** | **0.5574** | **0.5541** | `[[86, 13, 15], [26, 22, 22], [26, 20, 70]]` |
| `random_forest` | 0.5560 | 0.5448 | 0.5457 | `[[70, 28, 16], [17, 31, 22], [12, 37, 67]]` |

### Analytics Endpoint Example

`GET /api/analytics/attendance-risk/{student_id}` *(Bearer JWT required; role-scoped)*

```json
{
  "student_id": 1,
  "student_name": "Rahul Sharma",
  "class_name": "10-A",
  "attendance_percentage": 66.67,
  "total_classes": 3,
  "classes_attended": 2,
  "classes_missed": 1,
  "recent_attendance_percentage": 66.67,
  "recent_trend": 0.0,
  "consecutive_absences": 1,
  "max_consecutive_absences": 1,
  "ignored_invalid_records": 0,
  "risk_category": "High",
  "risk_probability": 0.72,
  "confidence": 0.72,
  "class_probabilities": { "High": 0.72, "Low": 0.11, "Medium": 0.17 },
  "main_factors": ["Overall attendance (66.7%) is below the 75% threshold."],
  "recommendation": "Schedule a check-in with the student and parent/guardian...",
  "model_name": "logistic_regression",
  "is_synthetic_demo_model": true
}
```

*(Note: illustrative values shown for schema shape; live responses come from the trained `scikit-learn` pipeline. Students with zero valid attendance records return `"risk_category": "Insufficient Data"` with `null` probabilities.)*

## Gemini AI Assistant & RAG (Stage 4)

> **Live Verification Status:** Verified against Google's live Gemini API using `vidya-ai/.venv` and local `vidya-ai/.env`:
> - Generation (`gemini-3.5-flash-lite`) via `GeminiProvider.generate`: **Passed** (`OK`)
> - Embeddings (`gemini-embedding-001`) via `GeminiProvider.embed_texts`: **Passed** (`3072`-dim vectors)
> - End-to-end FAISS RAG retrieval with live embeddings: **Passed** (top hit `policy.txt`, page 1, cosine similarity `0.8764`)
> - Automated test suite (`pytest -v`, mocking only external Gemini calls): **59 passed, 1 warning in 12.36s**

### Architecture

- **`app/ai/provider.py`:** Official `google-genai` SDK wrapped behind an `LLMProvider` protocol. Maps missing keys (`503`), timeouts (`504`), rate limits (`429`), and upstream API errors (`502`) cleanly without ever returning fake AI responses.
- **`app/ai/tools.py`:** Explicit allowlisted server-side tools (no SQL, shell, or arbitrary Python execution):
  - `get_authorized_students` — role-scoped student list
  - `get_attendance_summary` — reuses `calculate_attendance_summary` + `verify_student_access`
  - `get_attendance_risk` — reuses `predict_attendance_risk` + `verify_student_access`
  - `get_high_risk_students` — teacher/principal only school-wide overview
  - `create_support_request` — binds strictly to authenticated `current_user.id`
  - `search_documents` — searches FAISS restricted to authorized `document_id`s
- **`app/ai/rag.py`:** Validates extension (`.pdf`, `.docx`, `.txt`), MIME type, empty content, path traversal, and file size; stores files under UUID filenames in `data/uploads/`; extracts text (`pypdf` with 1-indexed page numbers, `python-docx`, UTF-8/latin-1 `.txt`); chunks text with overlap (`800` chars / `150` overlap); persists L2-normalized embeddings in FAISS (`IndexFlatIP`) with JSON metadata under `data/vector_store/`.
- **`app/ai/assistant.py`:** Role-aware system prompt, bounded conversation history (`MAX_CONVERSATION_HISTORY_MESSAGES`), bounded tool-calling loop (`max=4`), verified citations taken strictly from retrieved FAISS chunks, explicit fallback when no relevant documents match, and persistent `Conversation` / `Message` storage in SQLite.

### Assistant & Document Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/assistant/chat` | Send a message (`{message, conversation_id?}`), returns reply, `tools_used`, and grounded `sources` |
| `GET` | `/api/assistant/conversations` | List authenticated user's conversations |
| `GET` | `/api/assistant/conversations/{id}/messages` | Fetch message history (owner only; `403` otherwise) |
| `DELETE` | `/api/assistant/conversations/{id}` | Delete a conversation (owner only; `403` otherwise) |
| `POST` | `/api/documents/upload` | Multipart upload (`file`, `visibility=private|institution`); only teachers/principals can publish `institution` docs |
| `GET` | `/api/documents/` | List own private docs + institution-wide docs |
| `DELETE` | `/api/documents/{id}` | Delete doc, stored file, and FAISS vectors (owner or principal) |

### Example Requests

```powershell
# Ask the assistant a question
curl -X POST http://127.0.0.1:8000/api/assistant/chat `
  -H "Authorization: Bearer <JWT>" `
  -H "Content-Type: application/json" `
  -d '{"message": "What is my attendance percentage?"}'

# Upload a PDF document (institution visibility requires teacher or principal role)
curl -X POST http://127.0.0.1:8000/api/documents/upload `
  -H "Authorization: Bearer <JWT>" `
  -F "file=@attendance_policy.pdf;type=application/pdf" `
  -F "visibility=institution"
```

### Privacy & Security Design

- Server always derives `current_user.id` and `role` from the verified JWT — never from prompt text or tool arguments.
- Tool calls enforce `verify_student_access` / role checks before returning any data.
- FAISS retrieval strictly filters results against DB-verified `allowed_document_ids` (`owner_id == user.id` or `visibility == "institution"`).
- Citations are built on the server from actual retrieved chunk metadata, never trusted from generated text.
- Uploaded files are stored under UUID names inside `data/uploads/`, and both `data/uploads/` and `data/vector_store/` are ignored by `.gitignore`.

### Known Limitations

- Live Gemini API calls require configuring `GEMINI_API_KEY` in `vidya-ai/.env`.
- FAISS deletion rebuilds the flat index in memory (fast for small/medium school collections; a managed vector DB would be needed at large scale).
- Scanned image-only PDFs without embedded text layers are rejected (no OCR pipeline yet).
- Frontend integration completed in Stage 5A (see below).

## Streamlit Frontend (Stage 5A)

- **`frontend/api_client.py`:** Reusable `VidyaaAPIClient` reading `VIDYAA_API_URL` (default `http://127.0.0.1:8000`) and mapping HTTP/network failures into user-friendly `APIError` messages without exposing tokens or keys.
- **Authentication:** Sign In, Create Demo Account (`student` / `parent`), Logout, JWT stored only in `st.session_state`, verified on every rerun via `GET /api/auth/me`, auto-clearing expired/invalid sessions (`401`).
- **Role-Based Dashboards:**
  - `student`: own attendance summary plus risk badge, high-risk probability, model confidence, recommendation, and contributing factors where available
  - `parent`: linked child selector, `/api/attendance/parent/student/{id}`, risk badge, high-risk probability, model confidence, recommendation, and factors
  - `teacher` / `principal`: real KPI totals, bar chart by student, risk filter, and overview table including high-risk probability and model confidence
- **AI Assistant:** Connects to `POST /api/assistant/chat`, persists conversation history, supports creating/deleting conversations, shows `tools_used` and grounded document citations, and surfaces rate-limit/timeout/config errors cleanly.
- **Documents (RAG):** Upload `.pdf`, `.docx`, `.txt` (staff can choose `private` or `institution`), browse metadata, and delete permitted documents.
- **Attendance Analytics:** Full feature breakdown, risk probabilities, bar chart, contributing factors, recommendations, and an experimental synthetic-demo disclaimer banner.

### Known Frontend Limitations

- JWT is kept in Streamlit's in-memory `st.session_state`, so a full browser tab reload clears the session and asks the user to sign in again.
- Manual visual browser testing across desktop/mobile viewports with both backend and frontend running is recommended before deployment.

## Docker & Deployment

Deployment files live inside `vidya-ai/`:
- `Dockerfile.backend` — FastAPI + Uvicorn container (non-root `vidya` user, `/health` healthcheck, initializes SQLite tables and trains the demo ML model on first boot if absent)
- `Dockerfile.frontend` — Streamlit UI container (non-root `vidya` user, `/_stcore/health` healthcheck)
- `docker-entrypoint-backend.sh` — Startup script (never auto-seeds demo accounts in production)
- `docker-compose.yml` — Runs both services with persistent named volumes (`vidya_data` for SQLite, uploads, and FAISS index; `vidya_ml_artifacts` for trained `.joblib` + `metrics.json`) and binds ports to `127.0.0.1` only
- `.dockerignore` — Excludes `.env`, `.venv`, databases, uploads, vector stores, logs, tests, and pre-built model binaries

```powershell
cd C:\Users\wash1\OneDrive\Desktop\Vidyaa\vidya-ai

# 1. Create .env from template and set JWT_SECRET_KEY + GEMINI_API_KEY
Copy-Item .env.example .env

# 2. Build and start both containers
docker compose up --build -d

# 3. (Optional, local demo only) Seed demo user accounts & attendance records
docker compose exec backend python -m app.database.seed

# 4. Check container health and stop when done
docker compose ps
docker compose down
```

### Production Limitations

- **SQLite concurrency:** SQLite works well for single-instance demos and small deployments, not high-concurrency horizontal scaling (swap to PostgreSQL behind a managed service for multi-worker cloud production).
- **Synthetic/demo ML model:** The attendance risk predictor is trained on synthetic sequences and must not be represented as real-world validated accuracy.
- **No TLS termination / reverse proxy included:** Put Caddy, Nginx, or a cloud load balancer in front of both services for HTTPS in public deployments, and update `CORS_ALLOWED_ORIGINS` accordingly.
- **Docker CLI note:** Docker is not installed in the current authoring environment, so the Dockerfiles and `docker-compose.yml` were validated statically rather than built at runtime.

## Running Tests

From `vidya-ai/` using `vidya-ai/.venv`:

```powershell
.\.venv\Scripts\python.exe -m compileall -q app frontend tests evaluation
.\.venv\Scripts\python.exe -m pytest -v
```

Latest verified result: **`59 passed, 1 warning in 12.36s`**.

## Continuous Integration

GitHub Actions (`.github/workflows/ci.yml`) runs on pushes and pull requests targeting `main`. It installs `vidya-ai/requirements.txt`, compiles Python modules (`app`, `frontend`, `tests`, `evaluation`), validates `evaluation/rag_dataset.json`, runs `python -m pytest -v`, and verifies `from app.main import app` without requiring a live Gemini API key.

## Environment Configuration

Copy `vidya-ai/.env.example` to `vidya-ai/.env` and fill in your local values. Never commit `.env` or expose API keys or JWT secrets in source code.

## Tech Stack

- **Backend:** FastAPI + Uvicorn
- **Auth & Security:** PyJWT + Argon2id (`argon2-cffi`)
- **Machine Learning:** scikit-learn + joblib + pandas + numpy
- **AI & RAG:** google-genai + faiss-cpu + pypdf + python-docx
- **Frontend:** Streamlit
- **Database:** SQLite via SQLAlchemy
- **Testing:** pytest + httpx
