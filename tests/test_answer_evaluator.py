from evaluation.answer_evaluator import AnswerEvaluator


def test_answer_is_grounded_in_context():
    evaluator = AnswerEvaluator()

    context = (
        "The invoice due date is January 15, 2027."
    )

    answer = (
        "The invoice due date is January 15, 2027."
    )

    result = evaluator.evaluate_answer(answer, context)

    assert result["has_answer"] is True
    assert result["grounded"] is True
    assert result["faithfulness"] == 1.0
    assert result["passed"] is True


def test_unsupported_answer_fails():
    evaluator = AnswerEvaluator()

    context = (
        "The invoice due date is January 15, 2027."
    )

    answer = (
        "The premium plan costs 99 dollars monthly."
    )

    result = evaluator.evaluate_answer(answer, context)

    assert result["grounded"] is False
    assert result["passed"] is False


def test_answer_without_context_fails():
    evaluator = AnswerEvaluator()

    answer = "Your invoice is due tomorrow."

    result = evaluator.evaluate_answer(answer, "")

    assert result["has_answer"] is True
    assert result["grounded"] is False
    assert result["passed"] is False


def test_empty_answer_fails():
    evaluator = AnswerEvaluator()

    result = evaluator.evaluate_answer("", "Some context.")

    assert result["has_answer"] is False
    assert result["passed"] is False

def test_wrong_amount_in_answer_fails():
    evaluator = AnswerEvaluator()

    context = "The invoice costs 100 dollars."

    answer = "The invoice costs 200 dollars."

    result = evaluator.evaluate_answer(answer, context)

    assert result["grounded"] is False
    assert result["passed"] is False

def test_wrong_date_in_answer_fails():
    evaluator = AnswerEvaluator()

    context = "The invoice due date is January 15, 2027."

    answer = "The invoice due date is January 20, 2027."

    result = evaluator.evaluate_answer(answer, context)

    assert result["grounded"] is False
    assert result["numbers_supported"] is False
    assert result["passed"] is False