from pydantic import BaseModel


class StudentAttendanceResponse(BaseModel):
    student_id: int
    student_name: str
    class_name: str
    total_classes: int
    present: int
    absent: int
    attendance_percentage: float


class ParentStudentAttendanceResponse(StudentAttendanceResponse):
    parent_id: int

