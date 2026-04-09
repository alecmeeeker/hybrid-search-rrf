"""
hybrid-search-rrf: Reciprocal Rank Fusion combining pgvector + PostgreSQL full-text search.

Pure Python implementation for any environment, plus PostgreSQL-native implementation
for production-grade performance at scale.
"""

from .rrf import reciprocal_rank_fusion, hybrid_search_in_memory

__all__ = [
    "reciprocal_rank_fusion",
    "hybrid_search_in_memory",
]
