
import json
from pathlib import Path

from rag_assistant.config import settings
from rag_assistant.evaluation.answer_evaluator import evaluate_answers


def main():
    dataset_path = Path("evaluation/evaluation_dataset.json")
    output_path = Path("data/answer_evaluation_results.json")

    print(f"Evaluating model: {settings.OLLAMA_MODEL}")
    print("Retrieval configuration: Top-3")

    results = evaluate_answers(
        dataset_path=dataset_path,
        k=3,
    )

    results["model"] = settings.OLLAMA_MODEL

    print("\nANSWER EVALUATION RESULTS")
    print("-" * 45)

    for detail in results["details"]:
        print(f"\nQuestion: {detail['question_id']}")
        print(f"Type: {detail['type']}")
        print(f"Answer: {detail['generated_answer']}")
        print(f"Correctness proxy: {detail['correct']}")
        print(f"Abstained: {detail['abstained']}")
        print(f"Citation ID valid: {detail['citation_valid']}")

    print("\nSUMMARY")
    print("-" * 45)

    for metric in [
        "answer_correctness_proxy",
        "abstention_accuracy",
        "citation_id_validity",
        "citation_source_coverage",
    ]:
        print(f"{metric}: {results[metric]:.2%}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
