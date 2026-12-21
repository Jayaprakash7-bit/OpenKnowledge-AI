# OpenKnowledge AI

OpenKnowledge AI is a Retrieval-Augmented Generation (RAG) application that provides technical answers using official programming and machine learning documentation.

The system combines semantic search, keyword retrieval, cross-encoder reranking, and Gemini API integration to generate answers with source citations.

## Supported Documentation

- Python
- FastAPI
- PyTorch
- Scikit-learn

## Features

- Multi-source document ingestion
- HTML, Markdown, and reStructuredText extraction
- Dataset cleaning and validation
- Token-based document chunking
- Semantic embedding generation
- FAISS vector search
- BM25 keyword retrieval
- Hybrid retrieval using Reciprocal Rank Fusion
- Cross-encoder reranking
- Retrieval-Augmented Generation
- Documentation-based source citations
- Retrieval and generation evaluation
- FastAPI backend
- Interactive Streamlit frontend

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| Embedding Model | BAAI/bge-small-en-v1.5 |
| Vector Database | FAISS |
| Keyword Retrieval | BM25 and SQLite FTS5 |
| Hybrid Retrieval | Reciprocal Rank Fusion |
| Reranking | cross-encoder/ms-marco-MiniLM-L6-v2 |
| Language Model | Gemini API |
| Backend | FastAPI |
| Frontend | Streamlit |

## System Architecture

```text
Official Documentation
        |
Document Extraction
        |
Data Cleaning and Validation
        |
Document Chunking
        |
Embedding Generation
        |
FAISS and BM25 Indexes
        |
Hybrid Retrieval
        |
Cross-Encoder Reranking
        |
Gemini API
        |
Generated Answer with Citations
```

## Dataset Statistics

| Metric | Value |
|---|---:|
| Documentation Sources | 4 |
| Processed Documents | 1,172 |
| Total Chunks | 26,877 |
| Embedding Dimensions | 384 |
| Chunk Size | 350 tokens |
| Chunk Overlap | 50 tokens |

## Chunks by Documentation Source

| Documentation | Chunks |
|---|---:|
| Python | 18,776 |
| FastAPI | 1,501 |
| PyTorch | 3,750 |
| Scikit-learn | 2,850 |
| Total | 26,877 |

## Evaluation Results

| Metric | Result |
|---|---:|
| Retrieval Test Questions | 8 |
| Successful Retrievals | 8 |
| Hit Rate@5 | 100% |
| MRR@5 | 0.7708 |
| Generation Test Questions | 5 |
| Average Response Time | 12.65 seconds |
| Invalid Detected Citation IDs | 0 |

These results are based on a preliminary test dataset and do not represent overall answer accuracy.

## Project Structure

```text
OpenKnowledge-AI/
├── Data/
├── processed_data/
├── vector_store/
├── src/
│   ├── ingestion/
│   ├── chunking/
│   ├── embeddings/
│   ├── retrieval/
│   ├── generation/
│   ├── evaluation/
│   └── backend/
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

Raw documents and generated search artifacts are excluded from the initial repository.

## Installation

Clone the repository:

```bash
git clone 
cd OpenKnowledge-AI
```

Create a Python 3.11 environment and install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Create a `.env` file using `.env.example` as a template:

```env
GEMINI_API_KEY=your_api_key_here
GEMINI_MODEL=gemini-3.1-flash-lite
```

Prepare the required documentation, processed chunks, metadata, FAISS indexes, and BM25 database using the ingestion and indexing modules before running the application.

## Running the Application

```bash
python -m streamlit run app.py
```

Open:

```text
http://localhost:8501
```

## Running the FastAPI Backend

```bash
python -m uvicorn src.backend.main:app --host 127.0.0.1 --port 8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

The FastAPI backend is optional when using the standalone Streamlit application.

## Running Evaluation

Retrieval evaluation:

```bash
python -m src.evaluation.retrieval_evaluator
```

Generation evaluation:

```bash
python -m src.evaluation.generation_evaluator
```

## Limitations

- Generated answers depend on retrieved document quality.
- Answers may contain factual inaccuracies.
- Gemini API usage is subject to availability and rate limits.
- The current evaluation dataset is limited.
- Conversational memory is not implemented.

## Future Improvements

- Extended evaluation dataset
- Improved retrieval accuracy
- Conversational memory
- Incremental document indexing
- Authentication and rate limiting
- Docker containerization
- Cloud deployment
- Performance optimization

## Documentation Sources

- Python: https://docs.python.org/
- FastAPI: https://github.com/fastapi/fastapi
- PyTorch: https://github.com/pytorch/pytorch
- Scikit-learn: https://github.com/scikit-learn/scikit-learn

Third-party documentation and code examples are subject to their respective licenses. This project is not affiliated with or endorsed by the documentation providers.

## Author

Jayaprakash P.