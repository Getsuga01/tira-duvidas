"""Hybrid Search combining vector similarity + BM25 with Reciprocal Rank Fusion (RRF)."""

import asyncio
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from tira_duvidas.db.repository import DocumentRepository
from tira_duvidas.ingestion.chunker import DocumentChunk


@dataclass
class RetrievalResult:
    """Result of a retrieval operation with score."""
    chunk: DocumentChunk
    score: float
    source: str = "hybrid"  # "vector", "bm25", or "hybrid"


class HybridSearch:
    """Hybrid search combining dense vector search and sparse BM25 keyword search.

    Uses Reciprocal Rank Fusion (RRF) to merge results from both retrieval methods.
    """

    def __init__(
        self,
        repository: DocumentRepository | None = None,
        rrf_k: int = 60,
    ):
        self.repository = repository
        self.rrf_k = rrf_k
        self._bm25_index: BM25Okapi | None = None
        self._bm25_corpus: list[DocumentChunk] = []
        self._bm25_built = False

    async def _ensure_bm25_index(self) -> None:
        """Build BM25 index from all chunks in repository."""
        if self._bm25_built or self.repository is None:
            return

        # Fetch all chunks for BM25 corpus
        db_chunks = await self.repository.get_all_chunks()
        self._bm25_corpus = [
            DocumentChunk(
                content=chunk.content,
                source=chunk.source,
                article=chunk.article,
                section=chunk.section,
                page=chunk.page,
                embedding=chunk.embedding,
            )
            for chunk in db_chunks
        ]

        if self._bm25_corpus:
            # Tokenize corpus for BM25
            tokenized_corpus = [self._tokenize(chunk.content) for chunk in self._bm25_corpus]
            self._bm25_index = BM25Okapi(tokenized_corpus)
        self._bm25_built = True

    def _tokenize(self, text: str) -> list[str]:
        """Simple tokenization for BM25."""
        # Lowercase, split on whitespace and punctuation
        import re
        return re.findall(r"\b\w+\b", text.lower())

    async def _vector_search(
        self,
        query_embedding: list[float],
        k: int = 50,
        source: str | None = None,
        min_similarity: float = 0.0,
    ) -> list[RetrievalResult]:
        """Perform vector similarity search using pgvector."""
        if self.repository is None:
            return []

        db_chunks = await self.repository.similarity_search(
            query_embedding=query_embedding,
            k=k,
            source=source,
            min_similarity=min_similarity,
        )

        results = []
        for rank, db_chunk in enumerate(db_chunks):
            # Convert cosine distance to similarity score (1 - distance)
            # pgvector returns a Vector object with cosine_distance method
            # For mock compatibility, check if embedding is a list
            if db_chunk.embedding is not None:
                try:
                    # Try pgvector method
                    similarity = 1.0 - db_chunk.embedding.cosine_distance(query_embedding)
                except AttributeError:
                    # Fallback: compute cosine similarity manually for list embeddings
                    import numpy as np
                    emb = np.array(db_chunk.embedding)
                    query = np.array(query_embedding)
                    similarity = float(np.dot(emb, query) / (np.linalg.norm(emb) * np.linalg.norm(query)))
            else:
                similarity = 0.0

            chunk = DocumentChunk(
                content=db_chunk.content,
                source=db_chunk.source,
                article=db_chunk.article,
                section=db_chunk.section,
                page=db_chunk.page,
                embedding=db_chunk.embedding,
            )
            results.append(RetrievalResult(
                chunk=chunk,
                score=similarity,
                source="vector",
            ))
        return results

    async def _bm25_search(
        self,
        query: str,
        k: int = 50,
    ) -> list[RetrievalResult]:
        """Perform BM25 keyword search."""
        await self._ensure_bm25_index()

        if self._bm25_index is None or not self._bm25_corpus:
            return []

        tokenized_query = self._tokenize(query)
        if not tokenized_query:
            return []

        # Get BM25 scores for all documents
        scores = self._bm25_index.get_scores(tokenized_query)

        # Create ranked results
        ranked = sorted(
            zip(scores, self._bm25_corpus),
            key=lambda x: x[0],
            reverse=True,
        )

        results = []
        for rank, (score, chunk) in enumerate(ranked[:k]):
            if score > 0:
                results.append(RetrievalResult(
                    chunk=chunk,
                    score=float(score),
                    source="bm25",
                ))
        return results

    def _reciprocal_rank_fusion(
        self,
        vector_results: list[RetrievalResult],
        bm25_results: list[RetrievalResult],
        k: int = 50,
    ) -> list[RetrievalResult]:
        """Merge results using Reciprocal Rank Fusion (RRF).

        RRF score = sum(1 / (k + rank_i)) for each system i
        """
        # Track ranks for each chunk (by content hash for deduplication)
        chunk_ranks = {}  # content_hash -> {"vector_rank": int, "bm25_rank": int, "chunk": chunk}

        for rank, result in enumerate(vector_results):
            content_hash = hash(result.chunk.content)
            if content_hash not in chunk_ranks:
                chunk_ranks[content_hash] = {"vector_rank": None, "bm25_rank": None, "chunk": result.chunk}
            chunk_ranks[content_hash]["vector_rank"] = rank + 1  # 1-indexed

        for rank, result in enumerate(bm25_results):
            content_hash = hash(result.chunk.content)
            if content_hash not in chunk_ranks:
                chunk_ranks[content_hash] = {"vector_rank": None, "bm25_rank": None, "chunk": result.chunk}
            chunk_ranks[content_hash]["bm25_rank"] = rank + 1

        # Calculate RRF scores
        fused_results = []
        for content_hash, data in chunk_ranks.items():
            rrf_score = 0.0
            if data["vector_rank"] is not None:
                rrf_score += 1.0 / (self.rrf_k + data["vector_rank"])
            if data["bm25_rank"] is not None:
                rrf_score += 1.0 / (self.rrf_k + data["bm25_rank"])

            fused_results.append(RetrievalResult(
                chunk=data["chunk"],
                score=rrf_score,
                source="hybrid",
            ))

        # Sort by RRF score descending
        fused_results.sort(key=lambda x: x.score, reverse=True)
        return fused_results[:k]

    async def search(
        self,
        query: str,
        query_embedding: list[float],
        k: int = 50,
        source: str | None = None,
        min_similarity: float = 0.0,
    ) -> list[RetrievalResult]:
        """Perform hybrid search: vector + BM25 → RRF merge.

        Args:
            query: Original query text (for BM25).
            query_embedding: Query embedding vector (for vector search).
            k: Number of results to return.
            source: Optional source filter for vector search.
            min_similarity: Minimum similarity threshold for vector search.

        Returns:
            List of RetrievalResult sorted by hybrid RRF score.
        """
        # Run vector and BM25 searches in parallel
        vector_task = self._vector_search(query_embedding, k=k, source=source, min_similarity=min_similarity)
        bm25_task = self._bm25_search(query, k=k)

        vector_results, bm25_results = await asyncio.gather(vector_task, bm25_task)

        # Merge with RRF
        fused_results = self._reciprocal_rank_fusion(vector_results, bm25_results, k=k)

        return fused_results
