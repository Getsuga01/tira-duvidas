-- Initialize database with pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- Create document_chunks table
CREATE TABLE IF NOT EXISTS document_chunks (
    id BIGSERIAL PRIMARY KEY,
    content TEXT NOT NULL,
    embedding vector(768),
    source VARCHAR(255) NOT NULL,
    article VARCHAR(255),
    section VARCHAR(255),
    page INTEGER,
    date DATE,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Create HNSW index for fast vector similarity search
CREATE INDEX IF NOT EXISTS document_chunks_embedding_hnsw_idx
ON document_chunks
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- Create index for metadata filtering
CREATE INDEX IF NOT EXISTS document_chunks_source_idx ON document_chunks (source);
CREATE INDEX IF NOT EXISTS document_chunks_article_idx ON document_chunks (article);
