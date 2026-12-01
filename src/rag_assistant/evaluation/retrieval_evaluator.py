
import json
from pathlib import Path

from langchain_core.documents import Document

from rag_assistant.embeddings.embedder import get_embedding_model
from rag_assistant.retrieval.vector_store import create_vector_store


def evaluate_retrieval(
    dataset_path: str | Path,
    k_values: tuple[int, ...] = (1, 3),
) -> dict:
    """Evaluate document-level retrieval Hit@k and Recall@k."""

    with Path(dataset_path).open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    documents = [
        Document(
            page_content=item["content"],
            metadata={
                "document_id": item["id"],
                "source": item["filename"],
            },
        )
        for item in dataset["documents"]
    ]

    # Build an isolated, in-memory index
    store = create_vector_store(documents)

    answerable_questions = [
        question
        for question in dataset["questions"]
        if question["expected_sources"]
    ]

    results = {}

    for k in k_values:
        hits = 0
        total_recall = 0.0
        details = []

        for question in answerable_questions:
            retrieved = store.similarity_search(
                question["question"],
                k=k,
            )

            retrieved_ids = {
                doc.metadata["document_id"]
                for doc in retrieved
            }

            expected_ids = set(question["expected_sources"])

            matched = expected_ids & retrieved_ids

            hit = int(bool(matched))
            recall = len(matched) / len(expected_ids)

            hits += hit
            total_recall += recall

            details.append({
                "question_id": question["id"],
                "retrieved_sources": sorted(retrieved_ids),
                "expected_sources": sorted(expected_ids),
                "hit": hit,
                "recall": recall,
            })

        count = len(answerable_questions)

        results[f"top_{k}"] = {
            "hit_at_k": hits / count if count else 0.0,
            "recall_at_k": total_recall / count if count else 0.0,
            "questions_evaluated": count,
            "details": details,
        }

    return results
