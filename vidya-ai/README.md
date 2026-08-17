# Vidya AI

AI-powered school assistant with voice and avatar capabilities.

## Project Structure

```
vidya-ai/
├── .venv/                 ← Python virtual environment
├── app/                   # Application source code
│   ├── main.py            # FastAPI entry point
│   ├── ai/                # Intelligence: intent, entities, LLM, memory, personas
│   ├── api/               # Mock school services: attendance, students, analytics
│   ├── auth/              # Security: roles, permissions, auth
│   ├── database/          # SQLite models
│   ├── voice/             # Speech-to-text, text-to-speech (future)
│   └── avatar/            # Avatar, speaking state, animation (future)
├── frontend/              # Streamlit UI
├── tests/                 # Automated testing
├── data/                  # SQLite database files
├── docs/                  # Technical documentation
└── demo/                  # Demo scripts and recordings
```

## Naming Convention

| Context            | Name         |
|--------------------|--------------|
| Product name       | Vidya AI     |
| GitHub repository  | vidya-ai     |
| Python package     | app          |
| Frontend title     | Vidya AI     |
| Database           | vidya_ai.db  |

## Quick Start

```bash
# Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate       # Windows
# source .venv/bin/activate  # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Run the API server
uvicorn app.main:app --reload

# Run tests
pytest
```

## Tech Stack

- **Backend:** FastAPI + Uvicorn
- **Frontend:** Streamlit
- **Database:** SQLite via SQLAlchemy
- **AI:** LLM integration (configurable)
- **Testing:** pytest
