from app.database.database import SessionLocal
from app.database.models import Attendance, Student, User

db = SessionLocal()

print("\nUSERS")
print("-----")

users = db.query(User).all()

for user in users:
    print(
        user.id,
        user.name,
        user.username,
        user.role
    )

print("\nSTUDENTS")
print("--------")

students = db.query(Student).all()

for student in students:
    print(
        student.id,
        student.name,
        student.class_name
    )

print("\nATTENDANCE COUNT")
print("----------------")

attendance_count = db.query(Attendance).count()

print(attendance_count)

db.close()
