from datetime import date, timedelta

from app.database.database import SessionLocal
from app.database.models import User, Student, Attendance


def seed_database():
    db = SessionLocal()

    try:
        # -------------------------
        # USERS
        # -------------------------
        parent1 = User(name="Rahul's Parent", role="parent", username="parent_rahul")
        parent2 = User(name="Ananya's Parent", role="parent", username="parent_ananya")
        student_rahul_user = User(name="Rahul Sharma", role="student", username="student_rahul")
        student_ananya_user = User(name="Ananya Singh", role="student", username="student_ananya")
        teacher = User(name="Mr. Sharma", role="teacher", username="teacher_sharma")
        principal = User(name="Dr. Mehta", role="principal", username="principal_mehta")

        db.add_all([parent1, parent2, student_rahul_user, student_ananya_user, teacher, principal])
        db.flush()  # assigns .id to each without committing yet

        # -------------------------
        # STUDENTS
        # -------------------------
        rahul = Student(
            name="Rahul Sharma",
            class_name="10-A",
            parent_id=parent1.id,
            user_id=student_rahul_user.id,
        )

        ananya = Student(
            name="Ananya Singh",
            class_name="10-B",
            parent_id=parent2.id,
            user_id=student_ananya_user.id,
        )

        arjun = Student(
            name="Arjun Kumar",
            class_name="10-A",
            parent_id=parent1.id,
        )

        priya = Student(
            name="Priya Verma",
            class_name="10-B",
            parent_id=parent2.id,
        )

        rohan = Student(
            name="Rohan Gupta",
            class_name="10-A",
            parent_id=parent1.id,
        )

        db.add_all([rahul, ananya, arjun, priya, rohan])
        db.flush()

        # -------------------------
        # ATTENDANCE
        # -------------------------
        students = [rahul, ananya, arjun, priya, rohan]
        today = date.today()

        for student in students:
            for i in range(30):
                attendance_date = today - timedelta(days=i)

                if student.id == rahul.id:
                    status = "absent" if i in [4, 11, 20] else "present"
                elif student.id == ananya.id:
                    status = "absent" if i in [6, 17] else "present"
                elif student.id == arjun.id:
                    status = "absent" if i in [2, 8, 15, 23] else "present"
                elif student.id == priya.id:
                    status = "absent" if i in [5, 14] else "present"
                else:
                    status = "absent" if i in [3, 9, 19] else "present"

                db.add(Attendance(student_id=student.id, date=attendance_date, status=status))

        db.commit()
        print("Database seeded successfully.")

    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


if __name__ == "__main__":
    db_check = SessionLocal()
    try:
        existing = db_check.query(User).count()
        if existing > 0:
            print("Database already has data — skipping seed. Delete data/vidya_ai.db to reseed.")
        else:
            seed_database()
    finally:
        db_check.close()
