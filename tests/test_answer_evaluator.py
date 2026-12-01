
import pytest

from rag_assistant.evaluation.answer_evaluator import (
    normalize_text,
    evaluate_answers,
)


def test_normalize_text():
    text = "  The Company\nReported  15 Million Euros.  "

    assert normalize_text(text) == (
        "the company reported 15 million euros."
    )


def test_invalid_retrieval_k(tmp_path):
    with pytest.raises(ValueError, match="positive"):
        evaluate_answers(
            tmp_path / "nonexistent.json",
            k=0,
        )


def test_retrieval_k_negative(tmp_path):
    with pytest.raises(ValueError, match="positive"):
        evaluate_answers(
            tmp_path / "nonexistent.json",
            k=-1,
        )
