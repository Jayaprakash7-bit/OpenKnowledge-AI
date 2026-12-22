# OpenKnowledge AI

A Retrieval-Augmented Generation (RAG) assistant that answers technical questions using official Python, FastAPI, PyTorch, and scikit-learn documentation.

The system combines semantic search, keyword search, and reranking to find relevant information. Google Gemini generates answers using the retrieved context and provides source references. The assistant also includes conversational routing for general chat.

## Features

- Search documentation across four open-source projects.
- Retrieve relevant passages using FAISS and BM25.
- Improve retrieval relevance through hybrid search and cross-encoder reranking.
- Generate documentation-grounded answers with source citations.
- Support general conversation through Gemini.
- Filter search results by organization.
- Interact through a Streamlit chat interface or an optional FastAPI backend.

## Architecture

```text
Documentation
    |
Extraction, cleaning and validation
    |
Chunking and embedding generation
    |
FAISS vector indexes + SQLite keyword index

User query
    |
Intent routing
    |
    +-- General chat --> Gemini --> Response
    |
    +-- Technical query
            |
        Hybrid retrieval
            |
        Cross-encoder reranking
            |
        Gemini
            |
        Answer with source citations
```

## Technology Stack

| Component | Technology |
| --- | --- |
| Language | Python 3.11 |
| Frontend | Streamlit |
| Backend | FastAPI, Uvicorn |
| Embeddings | BAAI/bge-small-en-v1.5 |
| Vector search | FAISS |
| Keyword search | SQLite FTS5, BM25 |
| Hybrid search | Reciprocal Rank Fusion |
| Reranking | MiniLM cross-encoder |
| Answer generation | Google Gemini API |
| ML framework | PyTorch, Sentence Transformers |

## Dataset

| Documentation | Chunks |
| --- | ---: |
| [Python](https://docs.python.org/) | 18,776 |
| [FastAPI](https://fastapi.tiangolo.com/) | 1,501 |
| [PyTorch](https://docs.pytorch.org/) | 3,750 |
| [scikit-learn](https://scikit-learn.org/) | 2,850 |
| **Total** | **26,877** |

The knowledge base contains 1,172 processed documents, divided into chunks of 350 tokens with an overlap of 50 tokens. Each chunk is represented by a normalized 384-dimensional embedding and retains its source metadata.

## Evaluation

| Metric | Result |
| --- | ---: |
| Retrieval test questions | 8 |
| Hit Rate@5 | 100% (8/8) |
| MRR@5 | 0.7708 |
| Generation test questions | 5 |
| Average response time | 12.65 seconds |
| Detected invalid citation IDs | 0 |

These are local development results from a small test set before conversational routing was added. Hit Rate@5 is a retrieval metric, not overall answer accuracy. Further testing of answer correctness, citation support, and conversational routing is needed.

## Project Structure

```text
OpenKnowledge-AI/
|-- app.py                  # Streamlit interface
|-- requirements.txt        # Python dependencies
|-- .env.example            # Environment configuration template
|-- .gitignore
|-- .gitattributes
|-- README.md
|-- licenses/               # Third-party license notices
|-- processed_data/         # Chunks, metadata and evaluation reports
|-- vector_store/           # FAISS indexes
`-- src/
    |-- ingestion/          # Document extraction and cleaning
    |-- chunking/           # Token-aware document splitting
    |-- embeddings/         # Embedding and index generation
    |-- retrieval/          # Semantic search, hybrid search and reranking
    |-- generation/         # Gemini and RAG pipeline
    |-- evaluation/         # Retrieval and generation tests
    `-- backend/            # FastAPI application
```

## Getting Started

### Installation

Clone the repository:

```bash
git clone https://github.com/Jayaprakash7-bit/OpenKnowledge-AI.git
cd OpenKnowledge-AI
```

Create and activate a Python 3.11 virtual environment. On Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If using an existing environment, use its Python interpreter instead.

### Configuration

Copy `.env.example` to `.env` and configure the Gemini API key and model.

```dotenv
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.1-flash-lite
```

Obtain your key from [Google AI Studio](https://aistudio.google.com/app/apikey). Use a Gemini model supported by your account. Never commit the actual API key.

The application requires `processed_data/chunks.jsonl`, `processed_data/embedding_metadata.json`, and the corresponding FAISS indexes in `vector_store/`. These artifacts must match one another. If they are not present in the cloned repository, obtain them from the maintainer or rebuild the indexes from the original documentation before launching. Initial model downloads require internet access.

### Run

```bash
python -m streamlit run app.py
```

Open http://localhost:8501.

To run the optional API:

```bash
python -m uvicorn src.backend.main:app --host 127.0.0.1 --port 8000
```

API documentation: http://127.0.0.1:8000/docs

### Run Evaluations

```bash
python -m src.evaluation.retrieval_evaluator
python -m src.evaluation.generation_evaluator
```

Evaluation reports are stored in `processed_data/`.

## Deployment

The application is intended to support CPU-based cloud hosting with Streamlit and the Gemini API. Deployment requires the retrieval artifacts, sufficient memory for the search models, and securely configured API credentials.

Cloud deployment has not yet been verified. A successful cloud deployment will not require the developer's laptop or Ollama server to remain running.

## Future Improvements

- Expand the evaluation dataset and measure answer correctness.
- Improve conversational context and citation faithfulness.
- Enable incremental documentation updates.
- Add authentication, rate limiting, and automated tests.

## Licenses

Documentation is sourced from the Python, FastAPI, PyTorch, and scikit-learn projects. Their respective licenses and notices are retained in the `licenses/` directory. This project is independent and is not affiliated with those organizations.

## Author

Jayaprakash P

[GitHub](https://github.com/Jayaprakash7-bit)
