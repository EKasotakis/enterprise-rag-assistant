
# RAG Evaluation Report

## 1. Overview

This report evaluates the Enterprise RAG Knowledge Assistant
using a reproducible synthetic company knowledge base.

The evaluation covers retrieval quality, answer correctness,
citation behavior, and abstention.

## 2. Evaluation environment

- LLM: Qwen3 4B through Ollama
- Embeddings: sentence-transformers/all-MiniLM-L6-v2
- Vector database: FAISS
- Retrieval: Semantic similarity
- Dataset: 4 synthetic documents
- Questions: 8 total (6 answerable, 2 unanswerable)
- Evaluation index: Isolated in-memory FAISS index
- Evaluation granularity: One chunk per document

## 3. Retrieval evaluation

| Metric | Top-1 | Top-3 |
|---|---:|---:|
| Hit@k | 100.00% | 100.00% |
| Recall@k | 91.67% | 100.00% |

Six answerable questions were evaluated.

The multi-document question q4 retrieved only one of
its two required documents at Top-1, resulting in 50%
recall for that question.

Top-3 retrieved both required documents.

These results demonstrate the importance of evaluating
retrieval coverage rather than relying exclusively on Hit@k.

## 4. Answer-quality evaluation

| Metric | Result |
|---|---:|
| Answer correctness proxy | 100% (6/6) |
| Abstention accuracy | 100% (2/2) |
| Citation ID validity | 100% (6/6) |
| Citation source coverage | 100% (6/6) |

Answer correctness was evaluated using required factual
phrases rather than a semantic or LLM-based judge.

Citation ID validity checks that citations reference
retrieved passages.

Citation source coverage checks that all expected source
documents appear among the cited references.

Neither metric guarantees that individual claims are
fully supported by their citations.

## 5. Manual answer review

All eight generated responses were manually reviewed.

- Six answerable questions contained the expected facts.
- Both unanswerable questions produced the required abstention.
- Multi-document question q4 combined finance and HR evidence.
- Calculation question q6 correctly calculated the difference
  between revenue and operating expenses.
- No unsupported factual claims were identified in this sample.

Minor issues:
- q2 was unnecessarily verbose and repeated the answer.
- q8 used awkward introductory wording.

These issues concern response quality rather than
factual correctness.

## 6. Limitations

This benchmark is intentionally small and synthetic.

Important limitations include:

1. Only four short documents were evaluated.
2. Each document was represented as a single chunk.
3. Six answerable questions are insufficient for robust
   statistical conclusions.
4. Fact matching does not detect every hallucination.
5. Citation coverage is measured at document level.
6. No adversarial prompt-injection questions were included.
7. No evaluation of scanned PDFs or complex document layouts.
8. No measurement of latency, throughput, or memory usage.
9. Only one embedding model and one LLM were evaluated.
10. Results may vary across environments and model versions.

## 7. Recommended improvements

- Expand the evaluation dataset.
- Evaluate actual PDF chunking configurations.
- Compare retrieval with different chunk sizes.
- Add adversarial and ambiguous questions.
- Measure citation support at the claim level.
- Add latency and memory benchmarks.
- Evaluate retrieval on longer and more realistic documents.
- Test prompt injection and unsupported-answer behavior.

## 8. Reproducibility

Retrieval evaluation:

    python scripts/run_retrieval_evaluation.py

Answer evaluation:

    python scripts/run_answer_evaluation.py

The second command requires Ollama and the configured
local language model to be available.

Raw results are stored in:

- data/evaluation_results.json
- data/answer_evaluation_results.json

These result files should be preserved as reproducibility
artifacts and included in the repository when appropriate.


### Evaluation dataset

The synthetic evaluation dataset is tracked in:

`evaluation/evaluation_dataset.json`

It contains four synthetic company documents and eight
evaluation questions.

Both evaluation scripts load this dataset and construct
an isolated in-memory FAISS index.

The scripts do not modify the application's active
document registry or vector index.

### Verification

The retrieval and answer evaluations were executed
successfully twice.

The second run reproduced all aggregate evaluation
metrics from the first run.

The exact generated wording differed between runs,
but the automated evaluation scores remained unchanged.


## 9. Conclusion

The initial RAG baseline achieved full supporting-document
retrieval at Top-3 and passed all deterministic answer checks
on the synthetic benchmark.

These results establish a functional baseline, not a claim
of production-level reliability or general enterprise accuracy.
