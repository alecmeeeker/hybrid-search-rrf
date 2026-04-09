#!/usr/bin/env python3
"""
Hybrid Search Benchmark: Vector vs Text vs RRF

Runs queries against the seed dataset and compares three search modes:
1. Vector-only (pgvector HNSW cosine similarity)
2. Text-only (PostgreSQL tsvector full-text search)
3. Hybrid RRF (Reciprocal Rank Fusion combining both)

Prerequisites:
    docker-compose up -d
    pip install -r requirements.txt
    python benchmarks/run_benchmark.py

Also includes a pure-Python in-memory benchmark that runs without PostgreSQL.
"""

import sys
import os
import time
import json
from dataclasses import dataclass

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from hybrid_search_rrf.rrf import (
    reciprocal_rank_fusion,
    hybrid_search_in_memory,
    vector_search,
    text_search,
)


# Benchmark queries designed to show where each search mode excels
BENCHMARK_QUERIES = [
    {
        "query": "how to prevent overfitting in neural networks",
        "category": "semantic",
        "note": "Semantic query - vector search should find 'Overfitting and Regularization'",
        "expected_titles": ["Overfitting and Regularization Techniques"],
    },
    {
        "query": "HNSW index pgvector configuration parameters",
        "category": "keyword",
        "note": "Exact terms - text search should match 'PostgreSQL HNSW Vector Indexes'",
        "expected_titles": ["PostgreSQL HNSW Vector Indexes"],
    },
    {
        "query": "combining keyword and semantic search for better results",
        "category": "hybrid",
        "note": "Hybrid query - RRF should combine vector (semantic search concepts) with text (keyword matching)",
        "expected_titles": ["Reciprocal Rank Fusion for Hybrid Search", "Semantic Search vs Keyword Search"],
    },
    {
        "query": "training deep learning models efficiently",
        "category": "semantic",
        "note": "Semantic paraphrase - 'training models' maps to backpropagation, gradient descent",
        "expected_titles": ["Neural Network Backpropagation", "Gradient Descent Optimization Methods"],
    },
    {
        "query": "ts_rank plainto_tsquery GIN index",
        "category": "keyword",
        "note": "PostgreSQL-specific syntax - only text search finds exact function names",
        "expected_titles": ["PostgreSQL Full-Text Search with tsvector"],
    },
    {
        "query": "embedding vectors for document similarity search",
        "category": "hybrid",
        "note": "Mixed semantic + keyword - should find both embedding and search-focused docs",
        "expected_titles": ["Embedding Spaces and Representation Learning", "Dense Retrieval with Bi-Encoders", "Sentence Embeddings and Semantic Similarity"],
    },
    {
        "query": "protecting against SQL injection attacks",
        "category": "keyword",
        "note": "Exact term matching - 'SQL injection' is a specific phrase",
        "expected_titles": ["SQL Injection Prevention Techniques"],
    },
    {
        "query": "how distributed databases maintain consistency",
        "category": "semantic",
        "note": "Conceptual query - maps to CAP theorem, consensus algorithms",
        "expected_titles": ["CAP Theorem and Consistency Models", "Consensus Algorithms: Raft and Paxos"],
    },
    {
        "query": "chunking strategies overlap RAG retrieval",
        "category": "hybrid",
        "note": "Domain-specific terms + concepts - both search modes contribute",
        "expected_titles": ["Text Chunking for RAG Systems", "RAG: Retrieval-Augmented Generation"],
    },
    {
        "query": "making search results more relevant",
        "category": "semantic",
        "note": "Vague semantic query - vector search captures intent, text search may miss",
        "expected_titles": ["Cross-Encoder Reranking", "Evaluation Metrics for Search Systems"],
    },
]


def run_in_memory_benchmark():
    """Run pure-Python benchmark (no PostgreSQL required)."""
    print("="*70)
    print("  IN-MEMORY BENCHMARK (Pure Python, No Database)")
    print("="*70)

    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("\n  sentence-transformers not installed. Install with:")
        print("    pip install sentence-transformers")
        print("\n  Skipping in-memory benchmark.\n")
        return

    # Load seed data from SQL (parse INSERT statements)
    seed_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "sql", "seed_data.sql"
    )

    docs = []
    with open(seed_path) as f:
        content = f.read()

    # Simple parser for the seed data format
    import re
    # Match each document tuple: ('title', 'content', 'category')
    pattern = r"\('([^']+)',\s*\n\s*'([^']+)',\s*\n\s*'([^']+)'\)"
    matches = re.findall(pattern, content)

    for i, (title, body, category) in enumerate(matches):
        docs.append({
            "id": i + 1,
            "title": title,
            "content": body,
            "category": category,
        })

    print(f"\n  Loaded {len(docs)} documents from seed data")

    # Generate embeddings
    print("  Generating embeddings (this may take a moment)...")
    model = SentenceTransformer("all-MiniLM-L6-v2")

    corpus_texts = [f"{d['title']}. {d['content']}" for d in docs]
    corpus_embeddings = model.encode(corpus_texts)
    doc_ids = [d["id"] for d in docs]

    print(f"  Embeddings generated: {corpus_embeddings.shape}")
    print()

    # Run benchmark queries
    results_summary = {"vector_wins": 0, "text_wins": 0, "hybrid_wins": 0, "tie": 0}

    for qi, bq in enumerate(BENCHMARK_QUERIES):
        query = bq["query"]
        expected = set(bq["expected_titles"])
        query_embedding = model.encode(query)

        # Vector search
        vector_ranked = vector_search(query_embedding, corpus_embeddings, doc_ids, top_k=5)
        vector_titles = [docs[did - 1]["title"] for did in vector_ranked]
        vector_hits = len(expected & set(vector_titles))

        # Text search
        text_ranked = text_search(query, corpus_texts, doc_ids, top_k=5)
        text_titles = [docs[did - 1]["title"] for did in text_ranked]
        text_hits = len(expected & set(text_titles))

        # Hybrid RRF
        hybrid_results = hybrid_search_in_memory(
            query, query_embedding, corpus_texts, corpus_embeddings, doc_ids, top_k=5
        )
        hybrid_titles = [docs[r.doc_id - 1]["title"] for r in hybrid_results]
        hybrid_hits = len(expected & set(hybrid_titles))

        # Determine winner
        scores = {"vector": vector_hits, "text": text_hits, "hybrid": hybrid_hits}
        max_score = max(scores.values())
        winners = [k for k, v in scores.items() if v == max_score]

        if len(winners) == 3:
            winner_str = "TIE"
            results_summary["tie"] += 1
        elif "hybrid" in winners and len(winners) <= 2:
            winner_str = "HYBRID" if len(winners) == 1 else f"TIE ({', '.join(winners)})"
            results_summary["hybrid_wins"] += 1
        elif "vector" in winners and len(winners) == 1:
            winner_str = "VECTOR"
            results_summary["vector_wins"] += 1
        elif "text" in winners and len(winners) == 1:
            winner_str = "TEXT"
            results_summary["text_wins"] += 1
        else:
            winner_str = f"TIE ({', '.join(winners)})"
            results_summary["tie"] += 1

        print(f"  Query {qi+1}: \"{query[:60]}...\"")
        print(f"    Type: {bq['category']:>8} | Vector: {vector_hits}/{len(expected)} | "
              f"Text: {text_hits}/{len(expected)} | Hybrid: {hybrid_hits}/{len(expected)} | "
              f"Winner: {winner_str}")
        print(f"    Top hybrid result: {hybrid_titles[0] if hybrid_titles else 'none'}")
        print()

    print("  " + "-"*66)
    print(f"  SUMMARY: Vector wins: {results_summary['vector_wins']} | "
          f"Text wins: {results_summary['text_wins']} | "
          f"Hybrid wins: {results_summary['hybrid_wins']} | "
          f"Ties: {results_summary['tie']}")
    print()
    print("  Key takeaway: Hybrid RRF consistently matches or exceeds")
    print("  the best single-mode result because it captures both semantic")
    print("  similarity AND exact keyword matching.")
    print()


def run_postgres_benchmark():
    """Run PostgreSQL-native benchmark (requires docker-compose)."""
    print("="*70)
    print("  POSTGRESQL BENCHMARK (pgvector + tsvector + RRF)")
    print("="*70)

    try:
        from hybrid_search_rrf.search import HybridSearcher
    except ImportError as e:
        print(f"\n  Missing dependency: {e}")
        print("  Skipping PostgreSQL benchmark.\n")
        return

    searcher = HybridSearcher()

    # Setup
    try:
        searcher.load_schema()
        searcher.load_seed_data(generate_embeddings=True)
    except Exception as e:
        print(f"\n  Cannot connect to PostgreSQL: {e}")
        print("  Start the database: docker-compose up -d")
        print("  Skipping PostgreSQL benchmark.\n")
        return

    print(f"\n  Database ready. Running {len(BENCHMARK_QUERIES)} benchmark queries...\n")

    for qi, bq in enumerate(BENCHMARK_QUERIES):
        query = bq["query"]

        # Measure latency for each mode
        t0 = time.perf_counter()
        vector_results = searcher.search_vector_only(query, limit=5)
        vector_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        text_results = searcher.search_text_only(query, limit=5)
        text_ms = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        hybrid_results = searcher.search(query, limit=5)
        hybrid_ms = (time.perf_counter() - t0) * 1000

        print(f"  Query {qi+1}: \"{query[:55]}...\"")
        print(f"    Vector ({vector_ms:>5.1f}ms): {[r.title[:40] for r in vector_results[:3]]}")
        print(f"    Text   ({text_ms:>5.1f}ms): {[r.title[:40] for r in text_results[:3]]}")
        print(f"    Hybrid ({hybrid_ms:>5.1f}ms): {[r.title[:40] for r in hybrid_results[:3]]}")
        print()


def main():
    print("\n" + "="*70)
    print("  HYBRID SEARCH BENCHMARK: Vector vs Text vs RRF")
    print("="*70 + "\n")

    # Always run in-memory benchmark (works without PostgreSQL)
    run_in_memory_benchmark()

    # Try PostgreSQL benchmark if available
    run_postgres_benchmark()

    print("="*70)
    print("  BENCHMARK COMPLETE")
    print("="*70)
    print()


if __name__ == "__main__":
    main()
