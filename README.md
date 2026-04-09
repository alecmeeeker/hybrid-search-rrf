# local-news-hybrid-search

Reciprocal Rank Fusion combining pgvector semantic search with PostgreSQL full-text search. Built for searching local news archives — 1.79M articles from 75+ outlets, 218K emails, and 8M+ semantic chunks in a hyperlocal newsroom. Querying "what have other outlets published about Bushwick rezoning?" returns semantically ranked results across the full corpus in 27ms.

Includes a pure-Python implementation for any environment and a PostgreSQL-native implementation benchmarked at 27ms across 3.58M chunks in production.

## Why Hybrid Search?

Neither vector search nor keyword search is universally best:

| Query Type | Vector Search | Text Search | Hybrid RRF |
|---|---|---|---|
| "affordable housing programs in Bushwick" | Finds articles about housing lotteries, rezoning, HPD initiatives | May miss if exact phrase absent | Best of both |
| "CB4 public hearing agenda" | Misses exact board/meeting references | Finds exact committee names | Best of both |
| "community board meeting rezoning" | Captures civic engagement concept | Matches specific keywords | Best of both |

**RRF Formula:** `rrf_score = 1/(k + vector_rank) + 1/(k + text_rank)` with k=60

RRF is rank-based rather than score-based, which avoids the calibration problems of trying to normalize scores from different search systems. It's simple, requires no training, and [outperforms learned combination methods](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf) in many benchmarks.

## Quick Start

### Pure Python (No Database Required)

```python
from hybrid_search_rrf import reciprocal_rank_fusion

# Your ranked results from any two search systems
vector_results = [42, 17, 8, 3, 91]   # doc IDs by vector similarity
text_results   = [17, 42, 55, 8, 12]  # doc IDs by keyword relevance

combined = reciprocal_rank_fusion([vector_results, text_results], k=60)
# [(17, 0.0323), (42, 0.0323), (8, 0.0317), ...]
# doc 17 and 42 ranked highest (appear in both lists)
```

### Full In-Memory Search

```python
from hybrid_search_rrf.rrf import hybrid_search_in_memory
from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

# Your corpus
docs = ["Neural networks learn...", "PostgreSQL indexes...", "RRF combines..."]
doc_ids = [1, 2, 3]
embeddings = model.encode(docs)

# Hybrid search
query = "how does database indexing work"
query_emb = model.encode(query)
results = hybrid_search_in_memory(query, query_emb, docs, embeddings, doc_ids)

for r in results:
    print(f"[{r.score:.4f}] doc {r.doc_id} (vector_rank={r.vector_rank}, text_rank={r.text_rank})")
```

### PostgreSQL-Native (Production)

```bash
# Start PostgreSQL 17 + pgvector
docker-compose up -d

# Install dependencies
pip install -r requirements.txt

# Run benchmark
python benchmarks/run_benchmark.py
```

```python
from hybrid_search_rrf.search import HybridSearcher

searcher = HybridSearcher()
results = searcher.search("machine learning optimization techniques")

for r in results:
    print(f"[{r.rrf_score:.4f}] {r.title}")
```

## PostgreSQL Implementation

The `search_documents()` function (in `sql/schema.sql`) implements RRF entirely within PostgreSQL:

```sql
-- Over-fetch from both search modes
WITH vector_results AS (
    SELECT id, ROW_NUMBER() OVER (ORDER BY embedding <=> query_embedding) as vector_rank
    FROM documents WHERE embedding IS NOT NULL
    LIMIT limit * 3
),
text_results AS (
    SELECT id, ROW_NUMBER() OVER (ORDER BY ts_rank(search_vector, query) DESC) as text_rank
    FROM documents WHERE search_vector @@ query
    LIMIT limit * 3
),
-- Combine via RRF
rrf_combined AS (
    SELECT COALESCE(v.id, t.id) as id,
           COALESCE(1.0/(60 + v.vector_rank), 0) +
           COALESCE(1.0/(60 + t.text_rank), 0) as rrf_score
    FROM vector_results v FULL OUTER JOIN text_results t ON v.id = t.id
)
SELECT * FROM rrf_combined ORDER BY rrf_score DESC LIMIT p_limit;
```

### Index Configuration

```sql
-- HNSW for vector similarity (cosine distance)
CREATE INDEX ON documents USING hnsw (embedding vector_cosine_ops)
    WITH (m = 24, ef_construction = 128);

-- GIN for full-text search
CREATE INDEX ON documents USING gin (search_vector);
```

**Why HNSW over IVFFlat:** HNSW provides better recall at similar speed, doesn't require a training step, and handles incremental inserts without reindexing. The tradeoff is higher memory usage (m=24 means 24 connections per graph node).

**Why cosine over L2:** Cosine similarity is invariant to vector magnitude, which matters when comparing embeddings from different-length texts. Two sentences expressing the same idea should be "similar" regardless of length.

## Benchmarks

The benchmark script (`benchmarks/run_benchmark.py`) runs 10 queries designed to expose the strengths and weaknesses of each search mode:

- **Semantic queries** (e.g., "how to prevent overfitting") - test paraphrase matching
- **Keyword queries** (e.g., "ts_rank plainto_tsquery GIN") - test exact term matching
- **Hybrid queries** (e.g., "embedding vectors for similarity") - test combined retrieval

Run it yourself:

```bash
python benchmarks/run_benchmark.py
```

### Production Performance

In a production system with 3.58M semantic chunks across a 255GB PostgreSQL database:
- Average hybrid search query: **27ms**
- HNSW index: m=24, ef_construction=128
- Embedding model: all-MiniLM-L6-v2 (384 dimensions)

## Project Structure

```
hybrid-search-rrf/
  hybrid_search_rrf/
    __init__.py          # Public API
    rrf.py               # Pure-Python RRF (no database needed)
    search.py            # PostgreSQL-native HybridSearcher
    db.py                # Connection management
  sql/
    schema.sql           # Tables, indexes, search_documents() function
    seed_data.sql        # 60 synthetic documents across 6 categories
  benchmarks/
    run_benchmark.py     # Vector vs Text vs Hybrid comparison
  docker-compose.yml     # PostgreSQL 17 + pgvector
```

## Stack

- Python 3.10+
- PostgreSQL 17 + pgvector (for production path)
- SentenceTransformers (all-MiniLM-L6-v2, 384-dim)
- NumPy (for pure-Python vector operations)
- psycopg3 (PostgreSQL driver)

## License

MIT
