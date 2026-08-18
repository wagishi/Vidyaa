from app.database.database import SessionLocal
from app.database.models import Attendance, Student

db = SessionLocal()

student = (
    db.query(Student)
    .filter(Student.name == "Rahul Sharma")
    .first()
)

if student:
    records = (
        db.query(Attendance)
        .filter(Attendance.student_id == student.id)
        .all()
    )

    total = len(records)
    present = sum(
        1 for record in records
        if record.status == "present"
    )
    absent = total - present
    percentage = (present / total) * 100 if total > 0 else 0

    print(f"Student: {student.name}")
    print(f"Total classes: {total}")
    print(f"Present: {present}")
    print(f"Absent: {absent}")
    print(f"Attendance: {percentage:.2f}%")
else:
    print("Student not found.")

db.close()
