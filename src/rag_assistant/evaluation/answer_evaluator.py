
import json
import re
from pathlib import Path

from langchain_core.documents import Document

from rag_assistant.generation.answer_generator import generate_answer
from rag_assistant.retrieval.vector_store import create_vector_store


ABSTENTION_MESSAGE = (
    "I could not find sufficient information in the documents."
)


def normalize_text(text: str) -> str:
    """Normalize text for simple fact matching."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def evaluate_answers(
    dataset_path: str | Path,
    k: int = 3,
) -> dict:
    """Evaluate generated answers using an isolated FAISS index."""

    if k <= 0:
        raise ValueError("k must be positive.")

    with Path(dataset_path).open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    documents = [
        Document(
            page_content=item["content"],
            metadata={
                "document_id": item["id"],
                "source": item["filename"],
                "page": 1,
                "chunk_id": f"eval_{item['id']}",
            },
        )
        for item in dataset["documents"]
    ]

    store = create_vector_store(documents)

    # Explicit facts to check for each answerable question.
    # These are deterministic proxies, not semantic judgments.
    required_facts = {
        "q1": ["15 million"],
        "q2": ["25 days"],
        "q3": ["12 characters"],
        "q4": ["15 million", "25 days"],
        "q6": ["4 million"],
        "q8": ["it security team"],
    }

    details = []

    for question in dataset["questions"]:
        result = generate_answer(
            question=question["question"],
            k=k,
            vector_store=store,
        )

        answer = result["answer"]
        sources = result["sources"]
        normalized = normalize_text(answer)

        unanswerable = question["expected_answer"] is None

        abstained = normalize_text(
            ABSTENTION_MESSAGE
        ) in normalized

        if unanswerable:
            correct = abstained
        else:
            facts = required_facts[question["id"]]
            correct = (
                not abstained
                and all(fact in normalized for fact in facts)
            )

        # Extract citations such as [1] and [2]
        cited_ids = {
            int(value)
            for value in re.findall(r"\[(\d+)\]", answer)
        }

        available_ids = {
            source["id"]
            for source in sources
        }

        citation_valid = (
            bool(cited_ids)
            and cited_ids.issubset(available_ids)
        )

        expected_sources = set(question["expected_sources"])

        cited_source_names = {
            source["source"]
            for source in sources
            if source["id"] in cited_ids
        }

        expected_filenames = {
            item["filename"]
            for item in dataset["documents"]
            if item["id"] in expected_sources
        }

        citation_coverage = (
            expected_filenames.issubset(cited_source_names)
            if not unanswerable
            else None
        )

        details.append({
            "question_id": question["id"],
            "type": question["type"],
            "question": question["question"],
            "expected_answer": question["expected_answer"],
            "generated_answer": answer,
            "correct": correct,
            "abstained": abstained,
            "unanswerable": unanswerable,
            "citation_valid": citation_valid,
            "citation_coverage": citation_coverage,
            "sources": sources,
        })

    answerable = [
        item for item in details if not item["unanswerable"]
    ]

    unanswerable_items = [
        item for item in details if item["unanswerable"]
    ]

    def average(values):
        return sum(values) / len(values) if values else 0.0

    return {
        "model": "configured Ollama model",
        "retrieval_top_k": k,
        "total_questions": len(details),
        "answer_correctness_proxy": average([
            item["correct"] for item in answerable
        ]),
        "abstention_accuracy": average([
            item["abstained"] for item in unanswerable_items
        ]),
        "citation_id_validity": average([
            item["citation_valid"] for item in answerable
        ]),
        "citation_source_coverage": average([
            item["citation_coverage"] for item in answerable
        ]),
        "details": details,
    }
