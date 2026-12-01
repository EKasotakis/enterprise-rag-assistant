
import json
from pathlib import Path

from rag_assistant.evaluation.retrieval_evaluator import evaluate_retrieval


def main():
    dataset_path = Path("evaluation/evaluation_dataset.json")
    output_path = Path("data/evaluation_results.json")

    results = evaluate_retrieval(
        dataset_path,
        k_values=(1, 3),
    )

    print("\nRETRIEVAL EVALUATION RESULTS")
    print("-" * 40)

    for configuration, metrics in results.items():
        print(f"\n{configuration}")
        print(f"Hit@k: {metrics['hit_at_k']:.2%}")
        print(f"Recall@k: {metrics['recall_at_k']:.2%}")
        print(f"Questions evaluated: {metrics['questions_evaluated']}")

        for detail in metrics["details"]:
            print(
                f"  {detail['question_id']}: "
                f"Hit={detail['hit']}, "
                f"Recall={detail['recall']:.2f}"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
