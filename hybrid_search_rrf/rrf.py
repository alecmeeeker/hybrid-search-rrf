"""
Pure-Python Reciprocal Rank Fusion implementation.

No database required. Works with any ranked lists from any source.
Useful for testing, education, and environments without PostgreSQL.

RRF Formula:
    For each document d across all ranked lists:
    rrf_score(d) = sum( 1 / (k + rank_i(d)) ) for each list i

    k is a constant (default 60) that controls how much weight is given
    to lower-ranked results. Higher k = more even weighting.

Reference: Cormack, Clarke, Buettcher (2009) - "Reciprocal Rank Fusion
outperforms Condorcet and individual Rank Learning methods"
"""

import math
from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class SearchResult:
    """A single search result with score and metadata."""
    doc_id: int
    content: str
    score: float
    vector_rank: Optional[int] = None
    text_rank: Optional[int] = None
    metadata: dict = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


def reciprocal_rank_fusion(
    ranked_lists: list[list[int]],
    k: int = 60,
) -> list[tuple[int, float]]:
    """
    Combine multiple ranked lists using Reciprocal Rank Fusion.

    Args:
        ranked_lists: List of ranked lists, each containing document IDs
                     ordered by relevance (best first).
        k: RRF constant. Standard value is 60. Higher = more uniform weighting.

    Returns:
        List of (doc_id, rrf_score) tuples sorted by score descending.

    Example:
        >>> vector_results = [42, 17, 8, 3, 91]   # doc IDs ranked by vector similarity
        >>> text_results = [17, 42, 55, 8, 12]     # doc IDs ranked by BM25/text
        >>> combined = reciprocal_rank_fusion([vector_results, text_results])
        >>> # doc 17 and 42 appear in both lists -> highest RRF scores
    """
    rrf_scores: dict[int, float] = {}

    for ranked_list in ranked_lists:
        for rank, doc_id in enumerate(ranked_list, start=1):
            if doc_id not in rrf_scores:
                rrf_scores[doc_id] = 0.0
            rrf_scores[doc_id] += 1.0 / (k + rank)

    # Sort by score descending
    return sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))


def vector_search(
    query_embedding: np.ndarray,
    corpus_embeddings: np.ndarray,
    doc_ids: list[int],
    top_k: int = 10,
) -> list[int]:
    """
    Rank documents by vector similarity (cosine).

    Args:
        query_embedding: Query vector (e.g., 384-dim from all-MiniLM-L6-v2)
        corpus_embeddings: Matrix of document embeddings (n_docs x dim)
        doc_ids: Document IDs corresponding to each row in corpus_embeddings
        top_k: Number of results to return

    Returns:
        List of doc_ids ranked by similarity (best first)
    """
    similarities = []
    for i, emb in enumerate(corpus_embeddings):
        sim = cosine_similarity(query_embedding, emb)
        similarities.append((doc_ids[i], sim))

    similarities.sort(key=lambda x: x[1], reverse=True)
    return [doc_id for doc_id, _ in similarities[:top_k]]


def text_search(
    query: str,
    corpus: list[str],
    doc_ids: list[int],
    top_k: int = 10,
) -> list[int]:
    """
    Rank documents by keyword overlap (simple TF-based scoring).

    This is a simplified text search for demonstration. In production,
    use PostgreSQL's tsvector/tsquery for proper full-text search with
    stemming, stop words, and ranking.

    Args:
        query: Search query string
        corpus: List of document texts
        doc_ids: Document IDs corresponding to each document
        top_k: Number of results to return

    Returns:
        List of doc_ids ranked by text relevance (best first)
    """
    query_terms = set(query.lower().split())
    scores = []

    for i, doc in enumerate(corpus):
        doc_terms = doc.lower().split()
        if not doc_terms:
            scores.append((doc_ids[i], 0.0))
            continue

        # Term frequency scoring
        tf_score = sum(1 for t in doc_terms if t in query_terms) / len(doc_terms)

        # Bonus for exact phrase matches
        doc_lower = doc.lower()
        query_lower = query.lower()
        if query_lower in doc_lower:
            tf_score += 0.5

        scores.append((doc_ids[i], tf_score))

    scores.sort(key=lambda x: x[1], reverse=True)
    # Filter zero-score documents
    return [doc_id for doc_id, score in scores[:top_k] if score > 0]


def hybrid_search_in_memory(
    query: str,
    query_embedding: np.ndarray,
    corpus: list[str],
    corpus_embeddings: np.ndarray,
    doc_ids: list[int],
    k: int = 60,
    top_k: int = 10,
) -> list[SearchResult]:
    """
    Perform hybrid search combining vector similarity and text matching via RRF.

    Args:
        query: Search query string
        query_embedding: Query vector
        corpus: List of document texts
        corpus_embeddings: Matrix of document embeddings
        doc_ids: Document IDs
        k: RRF constant (default 60)
        top_k: Number of results to return

    Returns:
        List of SearchResult objects sorted by RRF score
    """
    # Get ranked lists from both search modes
    vector_ranked = vector_search(query_embedding, corpus_embeddings, doc_ids, top_k * 3)
    text_ranked = text_search(query, corpus, doc_ids, top_k * 3)

    # Build rank lookup for provenance tracking
    vector_rank_map = {doc_id: rank for rank, doc_id in enumerate(vector_ranked, 1)}
    text_rank_map = {doc_id: rank for rank, doc_id in enumerate(text_ranked, 1)}

    # Combine via RRF
    rrf_results = reciprocal_rank_fusion([vector_ranked, text_ranked], k=k)

    # Build doc_id -> content/embedding lookup
    id_to_idx = {did: i for i, did in enumerate(doc_ids)}

    results = []
    for doc_id, rrf_score in rrf_results[:top_k]:
        idx = id_to_idx.get(doc_id)
        if idx is not None:
            results.append(SearchResult(
                doc_id=doc_id,
                content=corpus[idx],
                score=rrf_score,
                vector_rank=vector_rank_map.get(doc_id),
                text_rank=text_rank_map.get(doc_id),
            ))

    return results
