
import json

import pytest

from rag_assistant.evaluation import answer_evaluator


@pytest.fixture
def evaluation_dataset(tmp_path):
    dataset = {
        "documents": [
            {
                "id": "finance",
                "filename": "finance_policy.txt",
                "content": "Acme reported revenue of 15 million euros."
            },
            {
                "id": "hr",
                "filename": "hr_policy.txt",
                "content": "Employees receive 25 days of annual leave."
            }
        ],
        "questions": [
            {
                "id": "q1",
                "question": "What was the revenue?",
                "expected_answer": "15 million euros",
                "expected_sources": ["finance"],
                "type": "direct"
            },
            {
                "id": "q5",
                "question": "Who is the CEO?",
                "expected_answer": None,
                "expected_sources": [],
                "type": "unanswerable"
            }
        ]
    }

    path = tmp_path / "evaluation.json"
    path.write_text(json.dumps(dataset), encoding="utf-8")
    return path


def test_scoring_detects_incorrect_answer(
    evaluation_dataset,
    monkeypatch,
):
    def mock_answer(question, k, vector_store):
        if "revenue" in question.lower():
            return {
                "answer": "Revenue was 20 million euros [1].",
                "sources": [
                    {"id": 1, "source": "finance_policy.txt"}
                ],
            }

        return {
            "answer": "The CEO is John Smith [1].",
            "sources": [
                {"id": 1, "source": "finance_policy.txt"}
            ],
        }

    monkeypatch.setattr(
        answer_evaluator,
        "generate_answer",
        mock_answer,
    )

    results = answer_evaluator.evaluate_answers(
        evaluation_dataset,
        k=1,
    )

    assert results["answer_correctness_proxy"] == 0.0
    assert results["abstention_accuracy"] == 0.0


def test_scoring_detects_missing_citations(
    evaluation_dataset,
    monkeypatch,
):
    def mock_answer(question, k, vector_store):
        if "revenue" in question.lower():
            return {
                "answer": "Revenue was 15 million euros.",
                "sources": [
                    {"id": 1, "source": "finance_policy.txt"}
                ],
            }

        return {
            "answer": (
                "I could not find sufficient information in the documents."
            ),
            "sources": [],
        }

    monkeypatch.setattr(
        answer_evaluator,
        "generate_answer",
        mock_answer,
    )

    results = answer_evaluator.evaluate_answers(
        evaluation_dataset,
        k=1,
    )

    assert results["answer_correctness_proxy"] == 1.0
    assert results["abstention_accuracy"] == 1.0
    assert results["citation_id_validity"] == 0.0
    assert results["citation_source_coverage"] == 0.0
