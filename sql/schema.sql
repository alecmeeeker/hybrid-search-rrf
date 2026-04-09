-- hybrid-search-rrf: Schema for Reciprocal Rank Fusion search
--
-- Requires: PostgreSQL 17+ with pgvector extension
-- Usage: docker-compose up -d (auto-loads this schema)

CREATE EXTENSION IF NOT EXISTS vector;

-- ============================================================
-- DOCUMENTS TABLE
-- ============================================================

CREATE TABLE IF NOT EXISTS documents (
    id SERIAL PRIMARY KEY,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    category VARCHAR(100),

    -- Vector embedding (384-dim from all-MiniLM-L6-v2)
    embedding VECTOR(384),

    -- Full-text search vector (auto-generated)
    search_vector tsvector GENERATED ALWAYS AS (
        setweight(to_tsvector('english', title), 'A') ||
        setweight(to_tsvector('english', content), 'B')
    ) STORED,

    -- Metadata
    metadata JSONB DEFAULT '{}',
    created_at TIMESTAMPTZ DEFAULT CURRENT_TIMESTAMP
);

-- ============================================================
-- INDEXES
-- ============================================================

-- HNSW index for fast approximate nearest neighbor search
-- m=24: connections per node (higher = better recall, more memory)
-- ef_construction=128: build-time search breadth (higher = better index quality)
CREATE INDEX IF NOT EXISTS idx_documents_embedding
    ON documents USING hnsw (embedding vector_cosine_ops)
    WITH (m = 24, ef_construction = 128);

-- GIN index for fast full-text search
CREATE INDEX IF NOT EXISTS idx_documents_search
    ON documents USING gin (search_vector);

-- Category index for filtered queries
CREATE INDEX IF NOT EXISTS idx_documents_category
    ON documents (category);

-- ============================================================
-- HYBRID SEARCH FUNCTION (RRF)
-- ============================================================

CREATE OR REPLACE FUNCTION search_documents(
    p_query_text TEXT,
    p_query_embedding VECTOR(384),
    p_limit INTEGER DEFAULT 5
) RETURNS TABLE (
    doc_id INTEGER,
    title TEXT,
    content TEXT,
    category VARCHAR(100),
    rrf_score FLOAT,
    metadata JSONB
) AS $$
DECLARE
    k CONSTANT INTEGER := 60;  -- RRF constant (standard value from literature)
BEGIN
    RETURN QUERY
    WITH vector_results AS (
        -- Rank by vector similarity (cosine distance via HNSW)
        SELECT
            d.id,
            ROW_NUMBER() OVER (
                ORDER BY d.embedding <=> p_query_embedding
            ) as vector_rank
        FROM documents d
        WHERE d.embedding IS NOT NULL
        ORDER BY d.embedding <=> p_query_embedding
        LIMIT p_limit * 3  -- Over-fetch for better fusion
    ),
    text_results AS (
        -- Rank by full-text relevance (tsvector/tsquery)
        SELECT
            d.id,
            ROW_NUMBER() OVER (
                ORDER BY ts_rank(d.search_vector, plainto_tsquery('english', p_query_text)) DESC
            ) as text_rank
        FROM documents d
        WHERE d.search_vector @@ plainto_tsquery('english', p_query_text)
        ORDER BY ts_rank(d.search_vector, plainto_tsquery('english', p_query_text)) DESC
        LIMIT p_limit * 3
    ),
    rrf_combined AS (
        -- Reciprocal Rank Fusion: 1/(k+rank_vector) + 1/(k+rank_text)
        SELECT
            COALESCE(v.id, t.id) as id,
            COALESCE(1.0 / (k + v.vector_rank), 0) +
            COALESCE(1.0 / (k + t.text_rank), 0) as rrf_score
        FROM vector_results v
        FULL OUTER JOIN text_results t ON v.id = t.id
    )
    SELECT
        d.id,
        d.title,
        d.content,
        d.category,
        r.rrf_score::FLOAT,
        d.metadata
    FROM rrf_combined r
    JOIN documents d ON r.id = d.id
    ORDER BY r.rrf_score DESC
    LIMIT p_limit;
END;
$$ LANGUAGE plpgsql;

COMMENT ON FUNCTION search_documents IS
    'Hybrid search using Reciprocal Rank Fusion (RRF) combining '
    'pgvector HNSW similarity with PostgreSQL full-text search. '
    'k=60 is the standard RRF constant from Cormack et al. (2009).';

-- ============================================================
-- UTILITY VIEWS
-- ============================================================

CREATE OR REPLACE VIEW document_stats AS
SELECT
    category,
    COUNT(*) as total,
    COUNT(*) FILTER (WHERE embedding IS NOT NULL) as with_embeddings,
    AVG(LENGTH(content)) as avg_content_length
FROM documents
GROUP BY category
ORDER BY total DESC;
