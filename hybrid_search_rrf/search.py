"""
PostgreSQL-native hybrid search using Reciprocal Rank Fusion.

Wraps the search_documents() SQL function that combines pgvector HNSW
similarity search with PostgreSQL full-text search (tsvector/tsquery).

This is the production-grade implementation. For a pure-Python version
that works without PostgreSQL, see rrf.py.
"""

import os
import logging
from dataclasses import dataclass
from typing import Optional

from sentence_transformers import SentenceTransformer

from .db import get_connection

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """A document returned from hybrid search."""
    doc_id: int
    title: str
    content: str
    rrf_score: float
    metadata: dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


class HybridSearcher:
    """
    Hybrid search over PostgreSQL using Reciprocal Rank Fusion.

    Combines:
    - Vector similarity search (pgvector HNSW, cosine distance)
    - Full-text search (PostgreSQL tsvector with GIN index)

    Using the RRF formula: score = 1/(k+vector_rank) + 1/(k+text_rank)

    Usage:
        searcher = HybridSearcher()
        results = searcher.search("machine learning optimization techniques")
        for r in results:
            print(f"[{r.rrf_score:.4f}] {r.title}: {r.content[:100]}")
    """

    def __init__(
        self,
        dsn: str = None,
        embedding_model: str = "all-MiniLM-L6-v2",
    ):
        self.dsn = dsn or os.environ.get("DB_DSN")
        self._embedder = None
        self._embedding_model = embedding_model

    @property
    def embedder(self) -> SentenceTransformer:
        """Lazy-load embedding model."""
        if self._embedder is None:
            self._embedder = SentenceTransformer(self._embedding_model)
        return self._embedder

    def embed_query(self, query: str) -> list[float]:
        """Generate embedding for a query string."""
        return self.embedder.encode(query).tolist()

    def search(
        self,
        query: str,
        limit: int = 5,
    ) -> list[SearchResult]:
        """
        Search documents using hybrid RRF (vector + full-text).

        Args:
            query: Natural language search query
            limit: Maximum number of results

        Returns:
            List of SearchResult sorted by RRF score
        """
        query_embedding = self.embed_query(query)

        with get_connection(self.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT * FROM search_documents(
                        %s, %s::vector, %s
                    )
                """, (query, query_embedding, limit))

                results = []
                for row in cur.fetchall():
                    results.append(SearchResult(
                        doc_id=row["doc_id"],
                        title=row["title"],
                        content=row["content"],
                        rrf_score=float(row["rrf_score"]),
                        metadata=row.get("metadata", {}),
                    ))

                return results

    def search_vector_only(
        self,
        query: str,
        limit: int = 5,
    ) -> list[SearchResult]:
        """Search using only vector similarity (for benchmarking)."""
        query_embedding = self.embed_query(query)

        with get_connection(self.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT id, title, content,
                           1.0 - (embedding <=> %s::vector) as similarity
                    FROM documents
                    WHERE embedding IS NOT NULL
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                """, (query_embedding, query_embedding, limit))

                return [
                    SearchResult(
                        doc_id=row["id"],
                        title=row["title"],
                        content=row["content"],
                        rrf_score=float(row["similarity"]),
                    )
                    for row in cur.fetchall()
                ]

    def search_text_only(
        self,
        query: str,
        limit: int = 5,
    ) -> list[SearchResult]:
        """Search using only full-text search (for benchmarking)."""
        with get_connection(self.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT id, title, content,
                           ts_rank(search_vector, plainto_tsquery('english', %s)) as rank
                    FROM documents
                    WHERE search_vector @@ plainto_tsquery('english', %s)
                    ORDER BY rank DESC
                    LIMIT %s
                """, (query, query, limit))

                return [
                    SearchResult(
                        doc_id=row["id"],
                        title=row["title"],
                        content=row["content"],
                        rrf_score=float(row["rank"]),
                    )
                    for row in cur.fetchall()
                ]

    def load_schema(self):
        """Load the database schema (tables, functions, indexes)."""
        schema_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "sql", "schema.sql"
        )
        with open(schema_path) as f:
            schema_sql = f.read()

        with get_connection(self.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(schema_sql)
            conn.commit()

        logger.info("Schema loaded successfully")

    def load_seed_data(self, generate_embeddings: bool = True):
        """Load seed data and optionally generate embeddings."""
        seed_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "sql", "seed_data.sql"
        )
        with open(seed_path) as f:
            seed_sql = f.read()

        with get_connection(self.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(seed_sql)
            conn.commit()

        if generate_embeddings:
            self._generate_embeddings()

        logger.info("Seed data loaded")

    def _generate_embeddings(self):
        """Generate embeddings for all documents missing them."""
        with get_connection(self.dsn) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT id, title, content FROM documents WHERE embedding IS NULL"
                )
                rows = cur.fetchall()

            if not rows:
                return

            logger.info(f"Generating embeddings for {len(rows)} documents...")
            for row in rows:
                text = f"{row['title']}. {row['content']}"
                embedding = self.embed_query(text)
                with conn.cursor() as cur:
                    cur.execute(
                        "UPDATE documents SET embedding = %s::vector WHERE id = %s",
                        (embedding, row["id"])
                    )
            conn.commit()
            logger.info("Embeddings generated")
