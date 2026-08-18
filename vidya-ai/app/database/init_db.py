from app.database.database import engine, Base
import app.database.models  # noqa: F401 - ensure models are registered with Base


def init_db():
    print("Creating database tables...")
    Base.metadata.create_all(bind=engine)
    print("Database tables created successfully.")


if __name__ == "__main__":
    init_db()
