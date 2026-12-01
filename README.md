
# Enterprise RAG Knowledge Assistant

A locally hosted Retrieval-Augmented Generation (RAG) application
for asking questions about PDF documents using semantic search,
a local language model, and source citations.

Built with Python, FastAPI, Streamlit, FAISS, LangChain, and Ollama.

## Features

- PDF document upload and text extraction
- Text chunking with source and page metadata
- Sentence-transformer embeddings
- Semantic retrieval with FAISS
- Local answer generation using Qwen3 4B
- Source citations and retrieved-passage inspection
- Abstention when supporting information is insufficient
- Document listing, duplicate detection, and deletion
- Persistent vector indexing
- REST API and Streamlit interface
- Docker Compose deployment
- Automated testing and RAG evaluation

## Architecture

```text
                    User
                     |
                     v
              Streamlit UI
                     |
                     v
                FastAPI
                     |
         +-----------+-----------+
         |                       |
         v                       v
    PDF Ingestion           Question Answering
         |                       |
         v                       v
   Text Extraction          Embedding Model
         |                       |
         v                       v
     Chunking              FAISS Retrieval
         |                       |
         v                       v
     Embeddings            Retrieved Context
         |                       |
         v                       v
    FAISS Index           Ollama / Qwen3 4B
                                 |
                                 v
                       Answer + Citations
```

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.12 |
| Backend | FastAPI |
| Frontend | Streamlit |
| LLM | Qwen3 4B through Ollama |
| Embeddings | all-MiniLM-L6-v2 |
| Vector database | FAISS |
| PDF extraction | PyMuPDF |
| RAG orchestration | LangChain |
| Testing | Pytest |
| Deployment | Docker Compose |

## Getting Started

### Prerequisites

- Docker Desktop with Linux containers
- Ollama installed and running on the host
- Qwen3 4B downloaded through Ollama

Download the model:

```bash
ollama pull qwen3:4b
```

### Installation

Clone the repository:

```bash
git clone https://github.com/EKasotakis/enterprise-rag-assistant.git
cd enterprise-rag-assistant
```

Create a local environment file:

```bash
cp .env.example .env
```

On Windows CMD, use:

```cmd
copy .env.example .env
```

Ensure that `.env` specifies:

```env
OLLAMA_MODEL=qwen3:4b
```

### Docker deployment

Build the containers:

```bash
docker compose build
```

Start the application:

```bash
docker compose up -d
```

Open the application:

- Streamlit: http://localhost:8501
- FastAPI documentation: http://localhost:8000/docs
- FastAPI health check: http://localhost:8000/health

Ollama runs on the host and is accessed from the API container
using `host.docker.internal`.

### Stop the application

```bash
docker compose down
```

Uploaded documents and FAISS indexes are persisted in
the local `data/` directory.

## Running Tests

Install the Python dependencies in a Python 3.12 environment:

```bash
pip install -r requirements.txt
```

Run the test suite:

```bash
python -m pytest tests -v
```

Set `PYTHONPATH=src` when running directly from the repository
without installing it as a package.

On Windows CMD:

```cmd
set PYTHONPATH=src && python -m pytest tests -v --basetemp=test_temp
```

The latest verified test suite completed with 79 passing tests.

The full suite includes an Ollama-dependent integration test.

## RAG Evaluation

The project includes a synthetic benchmark containing four
documents and eight questions.

Six questions are answerable, including multi-document retrieval
and arithmetic reasoning. Two questions are unanswerable.

### Retrieval Results

| Metric | Top-1 | Top-3 |
|---|---:|---:|
| Hit@k | 100% | 100% |
| Recall@k | 91.67% | 100% |

### Answer Evaluation Results

| Metric | Result |
|---|---:|
| Answer correctness proxy | 100% |
| Abstention accuracy | 100% |
| Citation ID validity | 100% |
| Citation source coverage | 100% |

These scores were obtained on a small synthetic benchmark.
They do not represent production-level accuracy.

The correctness metric uses factual phrase matching, and
citation checks evaluate reference validity and document
coverage rather than complete claim-level grounding.

See [Evaluation Report](docs/evaluation_report.md).

### Reproduce the Evaluation

The benchmark dataset is located at:

`evaluation/evaluation_dataset.json`

On Windows CMD:

```cmd
set PYTHONPATH=src && python scripts/run_retrieval_evaluation.py
set PYTHONPATH=src && python scripts/run_answer_evaluation.py
```

The answer evaluation requires the configured Ollama model.

Results are saved under `data/`.

## Security and Limitations

The application is intended as a portfolio demonstration and
local development prototype.

- Retrieved documents are treated as untrusted context.
- One prompt-injection scenario was tested successfully.
- Prompt injection is not comprehensively mitigated.
- No authentication or user-level access control is implemented.
- File indexing and registry updates are not fully transactional.
- Concurrent document modifications are not explicitly supported.
- Scanned PDFs require additional OCR support.
- Performance on large enterprise datasets has not been established.

Do not expose the current API publicly or upload confidential
enterprise documents without additional security controls.

## Future Improvements

- Authentication and authorization
- More robust ingestion and transactional indexing
- Expanded adversarial and retrieval evaluations
- Claim-level citation verification
- Retrieval reranking
- Latency and resource monitoring
- CI/CD with GitHub Actions
- Improved deployment isolation and observability

## License

No license has been selected yet.
