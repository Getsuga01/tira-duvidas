"""Cross-Encoder Reranker using BAAI/bge-reranker-v2-m3."""


from tira_duvidas.ingestion.chunker import DocumentChunk


class CrossEncoderReranker:
    """Reranks retrieval results using a cross-encoder model.

    Cross-encoders take (query, document) pairs and output relevance scores,
    providing better ranking than bi-encoders alone.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str | None = None,
    ):
        self.model_name = model_name
        self.device = device
        self._model = None

    def _get_model(self):
        """Lazy load the cross-encoder model."""
        if self._model is None:
            import torch
            from sentence_transformers import CrossEncoder

            # Determine device
            if self.device is None:
                device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                device = self.device

            self._model = CrossEncoder(self.model_name, device=device)
        return self._model

    def rerank(
        self,
        query: str,
        chunks: list[DocumentChunk],
        top_k: int = 5,
    ) -> list[DocumentChunk]:
        """Rerank chunks using cross-encoder scores.

        Args:
            query: The search query.
            chunks: List of chunks to rerank.
            top_k: Number of top chunks to return.

        Returns:
            Top-k chunks sorted by cross-encoder relevance score (highest first).
        """
        if not chunks:
            return []

        model = self._get_model()

        # Prepare (query, chunk) pairs for cross-encoder
        pairs = [(query, chunk.content) for chunk in chunks]

        # Get relevance scores
        scores = model.predict(pairs, show_progress_bar=False)

        # Attach scores to chunks and sort
        scored_chunks = list(zip(scores, chunks))
        scored_chunks.sort(key=lambda x: x[0], reverse=True)

        # Return top-k with scores attached
        top_chunks = []
        for score, chunk in scored_chunks[:top_k]:
            # Create new chunk with rerank score
            reranked_chunk = DocumentChunk(
                content=chunk.content,
                source=chunk.source,
                article=chunk.article,
                section=chunk.section,
                page=chunk.page,
                embedding=chunk.embedding,
            )
            # Attach rerank score as attribute (both names for compatibility)
            reranked_chunk.rerank_score = float(score)
            reranked_chunk.score = float(score)
            top_chunks.append(reranked_chunk)

        return top_chunks

    def rerank_with_scores(
        self,
        query: str,
        chunks: list[DocumentChunk],
        top_k: int = 5,
    ) -> list[tuple[DocumentChunk, float]]:
        """Rerank and return chunks with their scores.

        Args:
            query: The search query.
            chunks: List of chunks to rerank.
            top_k: Number of top chunks to return.

        Returns:
            List of (chunk, score) tuples sorted by score descending.
        """
        if not chunks:
            return []

        model = self._get_model()
        pairs = [(query, chunk.content) for chunk in chunks]
        scores = model.predict(pairs, show_progress_bar=False)

        scored_chunks = list(zip(scores, chunks))
        scored_chunks.sort(key=lambda x: x[0], reverse=True)

        return [(chunk, float(score)) for score, chunk in scored_chunks[:top_k]]
