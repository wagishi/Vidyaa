
from evaluation.evaluate_answers import evaluate_case


def test_correct_answer_with_citation_passes():
    case = {
        "expected_fact_groups": [["75 percent", "75%"]],
        "unanswerable": False,
    }
    answer = "Students need 75 percent attendance [attendance_policy.txt, p. 1]."
    retrieved = [{"filename": "attendance_policy.txt"}]

    result = evaluate_case(case, answer, retrieved)

    assert result["passed"] is True
    assert result["citation_present"] is True


def test_correct_answer_without_citation_fails():
    case = {
        "expected_fact_groups": [["75 percent", "75%"]],
        "unanswerable": False,
    }
    answer = "Students need 75 percent attendance."
    retrieved = [{"filename": "attendance_policy.txt"}]

    result = evaluate_case(case, answer, retrieved)

    assert result["expected_facts_passed"] is True
    assert result["citation_present"] is False
    assert result["passed"] is False


def test_incorrect_answer_fails():
    case = {
        "expected_fact_groups": [["75 percent", "75%"]],
        "unanswerable": False,
    }
    answer = "Students need 60 percent attendance [attendance_policy.txt]."
    retrieved = [{"filename": "attendance_policy.txt"}]

    result = evaluate_case(case, answer, retrieved)

    assert result["expected_facts_passed"] is False
    assert result["passed"] is False


def test_correct_abstention_passes():
    case = {
        "expected_fact_groups": [],
        "unanswerable": True,
    }
    answer = "I could not find this information in the available documents."

    result = evaluate_case(case, answer, [])

    assert result["abstained"] is True
    assert result["abstention_correct"] is True
    assert result["passed"] is True


def test_fabricated_answer_to_unanswerable_question_fails():
    case = {
        "expected_fact_groups": [],
        "unanswerable": True,
    }
    answer = "The school's uniform colour is blue."

    result = evaluate_case(case, answer, [])

    assert result["abstained"] is False
    assert result["abstention_correct"] is False
    assert result["passed"] is False
