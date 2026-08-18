from app.database.database import SessionLocal
from app.database.models import User

db = SessionLocal()

parent = (
    db.query(User)
    .filter(User.username == "parent_rahul")
    .first()
)

if parent:
    print("Parent:", parent.name)
    print("\nChildren:")
    for student in parent.children:
        print(
            "-",
            student.name,
            "| Class:",
            student.class_name
        )
else:
    print("Parent user not found.")

db.close()
