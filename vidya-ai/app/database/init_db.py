from sqlalchemy import inspect, text

from app.database.database import Base, engine
import app.database.models  # noqa: F401 - ensure models are registered with Base


def _ensure_user_password_column() -> None:
    """Add `users.password_hash` to pre-Stage-2 SQLite databases if missing."""
    inspector = inspect(engine)
    if "users" not in inspector.get_table_names():
        return
    columns = {col["name"] for col in inspector.get_columns("users")}
    if "password_hash" not in columns:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE users ADD COLUMN password_hash VARCHAR(255)"))
        print("Migrated users table: added password_hash column.")


def init_db():
    print("Creating database tables...")
    Base.metadata.create_all(bind=engine)
    _ensure_user_password_column()
    print("Database tables created successfully.")


if __name__ == "__main__":
    init_db()
