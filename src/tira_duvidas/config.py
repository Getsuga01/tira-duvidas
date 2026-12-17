"""Configuration settings for Tira-dúvidas RAG service."""

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Database
    database_url: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/tira_duvidas",
        description="PostgreSQL connection URL with pgvector extension",
    )

    # Embedding model
    embedding_model: str = Field(
        default="sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        description="Sentence transformer model for embeddings",
    )
    embedding_dimension: int = Field(
        default=768,
        description="Embedding vector dimension",
    )

    # Reranker model
    reranker_model: str = Field(
        default="BAAI/bge-reranker-v2-m3",
        description="Cross-encoder model for reranking",
    )

    # Chunking
    chunk_size: int = Field(
        default=512,
        description="Token chunk size for document splitting",
    )
    chunk_overlap: int = Field(
        default=50,
        description="Token overlap between chunks",
    )

    # Retrieval
    similarity_threshold: float = Field(
        default=0.3,
        description="Minimum similarity score for retrieval relevance",
    )
    retrieval_k: int = Field(
        default=50,
        description="Number of chunks to retrieve before reranking",
    )
    rerank_top_k: int = Field(
        default=5,
        description="Number of chunks to return after reranking",
    )

    # Langfuse
    langfuse_public_key: str | None = Field(
        default=None,
        description="Langfuse public key for observability",
    )
    langfuse_secret_key: str | None = Field(
        default=None,
        description="Langfuse secret key for observability",
    )
    langfuse_host: str = Field(
        default="http://localhost:3000",
        description="Langfuse host URL",
    )

    # LLM (for answer generation)
    llm_model: str = Field(
        default="gpt-4o-mini",
        description="LLM model for answer generation",
    )
    llm_api_key: str | None = Field(
        default=None,
        description="API key for LLM provider",
    )
    llm_base_url: str | None = Field(
        default=None,
        description="Base URL for LLM API (for OpenAI-compatible endpoints)",
    )

    # API
    api_host: str = Field(
        default="0.0.0.0",  # nosec B104 - standard for containerized apps
        description="API host",
    )
    api_port: int = Field(
        default=8000,
        description="API port",
    )

    # MinIO (for document storage)
    minio_endpoint: str = Field(
        default="localhost:9000",
        description="MinIO endpoint",
    )
    minio_access_key: str = Field(
        default="minioadmin",
        description="MinIO access key",
    )
    minio_secret_key: str = Field(
        default="minioadmin",
        description="MinIO secret key",
    )
    minio_bucket: str = Field(
        default="tira-duvidas-documents",
        description="MinIO bucket for documents",
    )


settings = Settings()
