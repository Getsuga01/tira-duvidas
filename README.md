# Tira-dúvidas Reforma Tributária

RAG-based assistant for answering questions about Brazilian tax reform (IBS/CBS) with citations, hallucination guard, and evaluation framework (RAGAS + Langfuse).

## Architecture

- **API**: FastAPI 0.100+ with async PostgreSQL + pgvector
- **Vector Search**: pgvector with HNSW index for embeddings
- **Hybrid Search**: Dense (sentence-transformers) + Sparse (BM25) → RRF → Cross-encoder reranker
- **Sources**: Lei 14.934/2024, LC 214/2025, Ato Conjunto RFB/CGIBS 7/2026, NT 2025.002 v1.60
- **Chunking**: 512 tokens, 50 overlap; metadata: source, article, section, date
- **Answer Format**: Citations with doc_id, refusal when similarity < 0.3
- **Observability**: Langfuse tracing for each query (retrieval → rerank → generate)
- **Evaluation**: RAGAS (faithfulness ≥ 0.85, answer_relevancy ≥ 0.80, context_precision ≥ 0.75)
- **Golden Set**: 100 Q&A pairs with expected citations

## Quick Start

### Prerequisites

- Python 3.11+
- Docker & Docker Compose
- Poetry (optional, for local development)

### Using Docker Compose (Recommended)

```bash
# Start all services
docker compose up -d

# Check service health
docker compose ps

# View logs
docker compose logs -f app

# Run ingestion pipeline (after implementing Task 2)
docker compose exec app python -m tira_duvidas.ingestion.pipeline

# Run tests
docker compose exec app pytest -v

# Stop services
docker compose down
```

### Local Development

```bash
# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -e ".[dev]"

# Copy environment file
cp .env.example .env
# Edit .env with your settings

# Start PostgreSQL + pgvector (using Docker)
docker compose up -d postgres minio

# Run tests
pytest -v

# Run API server
uvicorn tira_duvidas.main:app --reload
```

## Project Structure

```
tira-duvidas/
├── src/tira_duvidas/
│   ├── __init__.py
│   ├── main.py              # FastAPI app entry point
│   ├── config.py            # Settings management
│   ├── ingestion/           # Document ingestion pipeline
│   │   ├── parser.py        # PDF/text parsing
│   │   ├── chunker.py       # Semantic chunking
│   │   ├── embedder.py      # Embedding generation
│   │   └── pipeline.py      # Ingestion orchestration
│   ├── db/
│   │   ├── models.py        # SQLAlchemy models
│   │   └── repository.py    # Database operations
│   ├── retrieval/           # Hybrid search + reranker
│   │   ├── hybrid_search.py # Vector + BM25 + RRF
│   │   ├── reranker.py      # Cross-encoder reranking
│   │   └── service.py       # Retrieval service
│   ├── generation/          # Answer generation
│   │   ├── prompt.py        # Prompt templates
│   │   └── generator.py     # LLM answer generation
│   ├── api/
│   │   ├── routes.py        # API endpoints
│   │   └── schemas.py       # Pydantic schemas
│   ├── observability/       # Langfuse integration
│   │   └── langfuse_client.py
│   └── evaluation/          # RAGAS evaluation
│       └── ragas_eval.py
├── tests/                   # Test suite
├── data/sources/            # Source documents (PDFs)
├── golden_set.jsonl         # 100 Q&A evaluation pairs
├── docker-compose.yml       # Service orchestration
├── Dockerfile               # App container
├── pyproject.toml           # Python project config
└── README.md
```

## API Endpoints

### Health Check
```
GET /health
```
Response: `{"status": "ok"}`

### Ask Question
```
POST /ask
Content-Type: application/json

{
  "question": "Qual a alíquota do IBS?",
  "session_id": "optional-session-id"
}
```

Response:
```json
{
  "answer": "O IBS terá alíquota de referência de 17,7%...",
  "citations": [
    {
      "source": "LC 214/2025",
      "article": "Art. 5º",
      "text": "A alíquota de referência do IBS será de 17,7%..."
    }
  ],
  "confidence": 0.95,
  "refused": false
}
```

### Session History
```
GET /sessions/{session_id}/history
```

## Configuration

Key settings in `.env`:

| Variable | Description | Default |
|----------|-------------|---------|
| `DATABASE_URL` | PostgreSQL connection string | `postgresql+asyncpg://postgres:postgres@localhost:5432/tira_duvidas` |
| `EMBEDDING_MODEL` | Sentence transformer model | `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` |
| `RERANKER_MODEL` | Cross-encoder model | `BAAI/bge-reranker-v2-m3` |
| `SIMILARITY_THRESHOLD` | Min similarity for retrieval | `0.3` |
| `CHUNK_SIZE` | Token chunk size | `512` |
| `CHUNK_OVERLAP` | Token overlap | `50` |
| `LANGFUSE_PUBLIC_KEY` | Langfuse public key | - |
| `LANGFUSE_SECRET_KEY` | Langfuse secret key | - |

## Document Ingestion

Place source PDFs in `data/sources/`:
- `lei_14934_2024.pdf` - Lei 14.934/2024
- `lc_214_2025.pdf` - Lei Complementar 214/2025
- `ato_conjunto_7_2026.pdf` - Ato Conjunto RFB/CGIBS 7/2026
- `nt_2025_002_v160.pdf` - Nota Técnica 2025.002 v1.60

Run ingestion:
```bash
python -m tira_duvidas.ingestion.pipeline
```

## Evaluation

Run RAGAS evaluation:
```bash
pytest -v -k evaluation
```

Thresholds (CI fails if below):
- Faithfulness: ≥ 0.85
- Answer Relevancy: ≥ 0.80
- Context Precision: ≥ 0.75

## Development

### Code Quality
```bash
# Lint
ruff check .

# Format
ruff format .

# Typecheck
mypy src/tira_duvidas

# Test
pytest -v

# Security
pip-audit
bandit -r src/tira_duvidas
```

### Adding Tests
Follow TDD: write failing test first, then implement.

```bash
# Create test file
touch tests/test_new_feature.py

# Run specific test
pytest tests/test_new_feature.py -v
```

## CI/CD

GitHub Actions workflow (`.github/workflows/ci.yml`):
1. Lint, typecheck, unit tests
2. Security scan (pip-audit, bandit)
3. Docker build
4. RAGAS evaluation (on PR/main)

## License

MIT License - see LICENSE file for details.
