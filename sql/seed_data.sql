-- Seed data for hybrid search benchmarking
-- 60 documents across 6 categories designed to demonstrate where
-- vector search, text search, and RRF hybrid each excel.

INSERT INTO documents (title, content, category) VALUES

-- MACHINE LEARNING (10 docs) - tests semantic similarity
('Neural Network Backpropagation',
 'Backpropagation is the fundamental algorithm for training neural networks. It computes gradients of the loss function with respect to network weights using the chain rule, propagating error signals backward through layers. Combined with gradient descent optimizers like Adam or SGD, it enables deep learning models to learn complex representations from data.',
 'machine_learning'),

('Transformer Architecture and Attention',
 'The transformer architecture revolutionized NLP by replacing recurrence with self-attention mechanisms. Multi-head attention allows the model to jointly attend to information from different representation subspaces. The original paper "Attention Is All You Need" introduced positional encoding to inject sequence order information without recurrence.',
 'machine_learning'),

('Gradient Descent Optimization Methods',
 'Stochastic gradient descent and its variants (Adam, AdaGrad, RMSProp) are the workhorses of deep learning optimization. Adam combines momentum with adaptive learning rates, making it robust across different architectures. Learning rate scheduling and warm-up strategies further improve convergence behavior.',
 'machine_learning'),

('Overfitting and Regularization Techniques',
 'Overfitting occurs when a model learns noise in training data rather than the underlying pattern. Regularization techniques include L1/L2 weight penalties, dropout (randomly zeroing activations during training), early stopping, and data augmentation. The bias-variance tradeoff is the fundamental tension in model complexity.',
 'machine_learning'),

('Convolutional Neural Networks for Vision',
 'CNNs use learnable convolutional filters to extract hierarchical visual features. Early layers detect edges and textures, while deeper layers capture complex shapes and objects. Key innovations include residual connections (ResNet), inception modules, and depthwise separable convolutions for mobile deployment.',
 'machine_learning'),

('Reinforcement Learning Fundamentals',
 'Reinforcement learning trains agents through trial-and-error interaction with environments. The agent learns a policy mapping states to actions that maximizes cumulative reward. Key algorithms include Q-learning, policy gradient methods (PPO, A2C), and model-based approaches that learn environment dynamics.',
 'machine_learning'),

('Transfer Learning and Fine-Tuning',
 'Transfer learning leverages knowledge from pre-trained models for new tasks. Fine-tuning adjusts pre-trained weights on task-specific data, while feature extraction freezes the backbone and trains only new classifier layers. This dramatically reduces data requirements and training time for downstream applications.',
 'machine_learning'),

('Embedding Spaces and Representation Learning',
 'Learned embeddings map discrete entities (words, items, users) into continuous vector spaces where geometric relationships encode semantic similarity. Word2Vec, GloVe, and modern contextual embeddings (BERT, sentence-transformers) enable semantic search, clustering, and analogical reasoning over text.',
 'machine_learning'),

('Generative Adversarial Networks',
 'GANs consist of a generator and discriminator trained adversarially. The generator creates synthetic samples while the discriminator distinguishes real from generated data. Training instabilities led to techniques like progressive growing, spectral normalization, and Wasserstein distance objectives.',
 'machine_learning'),

('Ensemble Methods and Model Stacking',
 'Ensemble methods combine predictions from multiple models to improve accuracy and robustness. Random forests aggregate decision trees trained on bootstrap samples. Gradient boosting (XGBoost, LightGBM) sequentially fits trees to residuals. Stacking uses a meta-learner to combine base model outputs.',
 'machine_learning'),

-- DATABASE SYSTEMS (10 docs) - tests exact technical term matching
('PostgreSQL HNSW Vector Indexes',
 'HNSW (Hierarchical Navigable Small World) is the recommended index type for pgvector similarity search. Key parameters: m controls connections per node (16-64, higher = better recall), ef_construction controls build-time quality (64-256). Query-time ef_search can be tuned per-session. HNSW provides sub-linear query time O(log n) vs O(n) for brute force.',
 'databases'),

('B-Tree vs GIN vs GiST Index Comparison',
 'B-tree indexes excel for equality and range queries on scalar types. GIN (Generalized Inverted Index) is optimal for full-text search, array containment, and JSONB queries. GiST (Generalized Search Tree) supports geometric, range, and nearest-neighbor queries. Choose based on query patterns, not habit.',
 'databases'),

('PostgreSQL Full-Text Search with tsvector',
 'PostgreSQL full-text search uses tsvector (normalized lexemes) and tsquery (search terms) with GIN indexes. The ts_rank function scores relevance. setweight() allows boosting title matches over body matches. plainto_tsquery converts natural language to search queries. No external search engine needed for most use cases.',
 'databases'),

('Connection Pooling with PgBouncer',
 'PgBouncer is a lightweight PostgreSQL connection pooler that reduces connection overhead. Transaction pooling mode reuses connections between transactions, supporting thousands of clients with few backend connections. Session pooling preserves session state but limits concurrency. Configure pool_size based on CPU cores, not client count.',
 'databases'),

('Write-Ahead Logging and MVCC',
 'PostgreSQL WAL ensures durability by writing changes to a log before modifying data pages. MVCC (Multi-Version Concurrency Control) provides snapshot isolation without read locks. Each transaction sees a consistent snapshot. Vacuum reclaims dead tuples. Autovacuum should never be disabled in production.',
 'databases'),

('Partitioning Strategies for Large Tables',
 'Table partitioning splits large tables into smaller physical pieces while maintaining a single logical table. Range partitioning (by date) is most common. List partitioning groups by category. Hash partitioning distributes evenly. Partition pruning eliminates irrelevant partitions during query planning.',
 'databases'),

('EXPLAIN ANALYZE Query Optimization',
 'EXPLAIN ANALYZE executes the query and shows actual vs estimated row counts, timing per node, and buffer usage. Key metrics: actual loops, rows removed by filter, heap fetches after index scan. Sequential scans on large tables usually indicate missing indexes. Nested loop joins with high outer rows signal optimization opportunities.',
 'databases'),

('Materialized Views for Query Performance',
 'Materialized views pre-compute expensive queries and store results physically. REFRESH MATERIALIZED VIEW updates the data. CONCURRENTLY allows refresh without locking reads. Use for dashboards, reporting, and complex aggregations where slight staleness is acceptable. Index the materialized view like any table.',
 'databases'),

('JSONB Querying and Indexing in PostgreSQL',
 'PostgreSQL JSONB stores binary JSON with efficient querying. Operators: -> (get key), ->> (get as text), @> (contains), ? (key exists). GIN indexes on JSONB support containment and existence queries. jsonb_path_query implements SQL/JSON path language for complex document queries.',
 'databases'),

('Database Migration Best Practices',
 'Migrations should be idempotent (IF NOT EXISTS), reversible, and tested against production-size data. Never add NOT NULL columns without defaults to existing tables. Use CREATE INDEX CONCURRENTLY in production. Separate schema changes from data migrations. Always run in transactions.',
 'databases'),

-- INFORMATION RETRIEVAL (10 docs) - core topic for this repo
('BM25 Scoring Algorithm',
 'BM25 (Best Matching 25) is the standard probabilistic retrieval model. It extends TF-IDF with document length normalization and term frequency saturation. Parameters k1 (term frequency scaling, typically 1.2-2.0) and b (length normalization, typically 0.75) control the scoring. BM25 remains competitive with neural methods for keyword-heavy queries.',
 'information_retrieval'),

('Reciprocal Rank Fusion for Hybrid Search',
 'Reciprocal Rank Fusion (RRF) combines multiple ranked lists into a single ranking. The formula rrf_score = sum(1/(k+rank_i)) with k=60 is simple yet remarkably effective. RRF outperforms learned combination methods in many benchmarks because it is rank-based rather than score-based, avoiding calibration issues across different scoring functions.',
 'information_retrieval'),

('Dense Retrieval with Bi-Encoders',
 'Dense retrieval encodes queries and documents into embedding vectors, using cosine similarity or dot product for matching. Bi-encoder architectures (like sentence-transformers) encode query and document independently, enabling pre-computation of document embeddings. This enables sub-millisecond retrieval over millions of documents with approximate nearest neighbor indexes.',
 'information_retrieval'),

('Approximate Nearest Neighbor Search',
 'ANN algorithms trade exact accuracy for dramatic speed improvements. HNSW builds a navigable graph for O(log n) queries. IVFFlat partitions the space into Voronoi cells. Product Quantization compresses vectors for memory efficiency. Choosing between them depends on dataset size, dimensionality, and recall requirements.',
 'information_retrieval'),

('Cross-Encoder Reranking',
 'Cross-encoders jointly encode query-document pairs, producing more accurate relevance scores than bi-encoders but at O(n) cost per query. The retrieve-then-rerank pattern uses a fast bi-encoder for initial retrieval (top 100) followed by cross-encoder reranking (top 10). This combines retrieval speed with ranking accuracy.',
 'information_retrieval'),

('Query Expansion and Reformulation',
 'Query expansion adds related terms to improve recall. Pseudo-relevance feedback uses top results to identify expansion terms. Neural query expansion uses language models to generate alternative phrasings. HyDE (Hypothetical Document Embeddings) generates a hypothetical answer and uses its embedding for retrieval.',
 'information_retrieval'),

('Evaluation Metrics for Search Systems',
 'Search quality metrics include Precision@k (fraction of relevant results in top k), Recall@k (fraction of relevant documents retrieved), MRR (Mean Reciprocal Rank of first relevant result), NDCG (Normalized Discounted Cumulative Gain accounting for graded relevance), and MAP (Mean Average Precision across queries).',
 'information_retrieval'),

('Semantic Search vs Keyword Search',
 'Keyword search (BM25, TF-IDF) excels at exact term matching and is interpretable. Semantic search (embeddings, dense retrieval) captures meaning and handles synonyms, paraphrases, and conceptual queries. Neither dominates across all query types. Hybrid approaches combining both consistently outperform either alone.',
 'information_retrieval'),

('RAG: Retrieval-Augmented Generation',
 'RAG grounds language model responses in retrieved documents, reducing hallucination. The pipeline: encode query, retrieve relevant chunks, inject into LLM prompt as context. Key design decisions: chunk size (512-1024 tokens), overlap (10-20%), retrieval method (hybrid search recommended), and context window management.',
 'information_retrieval'),

('Inverted Index Architecture',
 'Inverted indexes map terms to document lists (postings). Each posting contains document ID, term frequency, and positional information. Skip lists accelerate boolean query evaluation. Compression (variable-byte, PForDelta) reduces index size. PostgreSQL GIN indexes implement a generalized inverted index supporting full-text, arrays, and JSONB.',
 'information_retrieval'),

-- DISTRIBUTED SYSTEMS (10 docs) - tests cross-domain retrieval
('CAP Theorem and Consistency Models',
 'The CAP theorem states that distributed systems can provide at most two of: Consistency, Availability, Partition tolerance. In practice, partitions are inevitable, so the choice is between CP (strong consistency, may reject writes) and AP (always available, eventually consistent). PACELC extends this to include latency tradeoffs.',
 'distributed_systems'),

('Consensus Algorithms: Raft and Paxos',
 'Raft provides understandable distributed consensus through leader election, log replication, and safety guarantees. A leader accepts client requests, replicates to followers, and commits when a majority acknowledges. Paxos is theoretically elegant but notoriously difficult to implement correctly. Both ensure agreement despite node failures.',
 'distributed_systems'),

('Event Sourcing and CQRS Patterns',
 'Event sourcing stores state as a sequence of immutable events rather than mutable current state. CQRS (Command Query Responsibility Segregation) separates read and write models. Together they enable audit trails, temporal queries, and replay-based debugging. The event store becomes the system of record.',
 'distributed_systems'),

('Message Queues: Kafka vs RabbitMQ',
 'Kafka is a distributed log optimized for high-throughput, ordered event streaming. RabbitMQ is a message broker supporting complex routing (exchanges, bindings, queues). Use Kafka for event sourcing, change data capture, and stream processing. Use RabbitMQ for task queues, request-reply, and pub-sub with flexible routing.',
 'distributed_systems'),

('Circuit Breaker and Retry Patterns',
 'The circuit breaker pattern prevents cascading failures by stopping requests to unhealthy services. States: closed (normal), open (failing, reject requests), half-open (testing recovery). Retry with exponential backoff handles transient failures. Combine with timeout budgets and bulkhead isolation for resilient systems.',
 'distributed_systems'),

('Consistent Hashing for Data Distribution',
 'Consistent hashing maps both servers and data to positions on a hash ring. When servers are added or removed, only K/n keys need to be remapped (vs all keys with modular hashing). Virtual nodes improve distribution uniformity. Used in DynamoDB, Cassandra, and CDN routing.',
 'distributed_systems'),

('Vector Clocks and Conflict Resolution',
 'Vector clocks track causal ordering of events across distributed nodes. Each node maintains a vector of logical timestamps. Concurrent events (neither causally before the other) require conflict resolution strategies: last-writer-wins, merge functions, or CRDTs (Conflict-free Replicated Data Types).',
 'distributed_systems'),

('Service Mesh Architecture with Envoy',
 'A service mesh provides infrastructure-level networking for microservices: load balancing, service discovery, TLS termination, and observability. Envoy proxy runs as a sidecar alongside each service. Istio and Linkerd are common control planes. The mesh abstracts networking concerns from application code.',
 'distributed_systems'),

('Sharding Strategies and Trade-offs',
 'Horizontal sharding distributes data across multiple database instances. Key-based sharding (hash of primary key) distributes evenly but complicates range queries. Range-based sharding supports ordered access but creates hotspots. Directory-based sharding offers flexibility but adds a lookup step. Cross-shard queries are expensive.',
 'distributed_systems'),

('Observability: Metrics, Logs, and Traces',
 'The three pillars of observability: metrics (counters, gauges, histograms for system health), logs (structured events for debugging), and distributed traces (request paths across services). OpenTelemetry provides a unified framework. Correlate all three using trace IDs for effective incident response.',
 'distributed_systems'),

-- NATURAL LANGUAGE PROCESSING (10 docs)
('Tokenization Strategies: BPE, WordPiece, Unigram',
 'Subword tokenization balances vocabulary size with coverage. BPE (Byte-Pair Encoding) iteratively merges the most frequent character pairs. WordPiece maximizes likelihood of training data. Unigram starts with a large vocabulary and prunes. SentencePiece provides language-agnostic tokenization without pre-tokenization assumptions.',
 'nlp'),

('Named Entity Recognition Methods',
 'NER identifies and classifies named entities (persons, organizations, locations, dates) in text. Modern approaches use transformer encoders with token classification heads. SpaCy provides fast pipeline NER. Few-shot NER with large language models enables extraction without task-specific training data.',
 'nlp'),

('Sentence Embeddings and Semantic Similarity',
 'Sentence-transformers generate fixed-size embeddings capturing semantic meaning. Models like all-MiniLM-L6-v2 produce 384-dimensional vectors optimized for cosine similarity. Training uses contrastive learning on sentence pairs. Applications include semantic search, clustering, duplicate detection, and zero-shot classification.',
 'nlp'),

('Text Chunking for RAG Systems',
 'Effective chunking balances context preservation with retrieval granularity. Strategies: fixed-size (simple, may split sentences), recursive character splitting (respects paragraphs and sentences), semantic chunking (split at topic boundaries using embeddings). Overlap between chunks (10-20%) maintains context across boundaries.',
 'nlp'),

('Language Model Prompting Techniques',
 'Prompt engineering techniques include zero-shot (direct instruction), few-shot (examples in prompt), chain-of-thought (step-by-step reasoning), and tree-of-thought (exploring multiple reasoning paths). System prompts set behavioral constraints. Structured output (JSON mode) ensures parseable responses.',
 'nlp'),

('Text Classification and Sentiment Analysis',
 'Text classification assigns categories to documents. Traditional approaches use TF-IDF features with SVM or logistic regression. Modern approaches fine-tune pre-trained transformers or use zero-shot classification via NLI models. Sentiment analysis is a special case classifying positive/negative/neutral polarity.',
 'nlp'),

('Coreference Resolution in Documents',
 'Coreference resolution identifies when different expressions refer to the same entity ("the company", "it", "Microsoft"). Neural models use span representations and antecedent scoring. Document-level coreference is essential for question answering, summarization, and information extraction from multi-sentence contexts.',
 'nlp'),

('Extractive vs Abstractive Summarization',
 'Extractive summarization selects important sentences from the source text. Abstractive summarization generates new text capturing key information. Modern LLMs excel at abstractive summarization but may hallucinate details. Hybrid approaches extract key facts then generate fluent summaries constrained by the extractions.',
 'nlp'),

('Multilingual NLP and Cross-Lingual Transfer',
 'Multilingual models (mBERT, XLM-RoBERTa) learn shared representations across languages, enabling zero-shot cross-lingual transfer. Train on English, evaluate on other languages. Multilingual sentence embeddings (LaBSE, multilingual-e5) enable cross-language semantic search without translation.',
 'nlp'),

('Document Layout Analysis and OCR',
 'Document layout analysis identifies structural elements (headers, paragraphs, tables, figures) in document images. Modern approaches use vision transformers (LayoutLM, Donut) that jointly process text and layout. OCR extracts text from images. Combined pipelines enable structured information extraction from scanned documents.',
 'nlp'),

-- SECURITY AND CRYPTOGRAPHY (10 docs)
('TLS Handshake and Certificate Chains',
 'TLS 1.3 reduces handshake latency to one round trip (1-RTT) vs two in TLS 1.2. The handshake establishes a shared secret using Diffie-Hellman key exchange, authenticates the server via X.509 certificate chains, and derives session keys. Certificate transparency logs and OCSP stapling improve trust verification.',
 'security'),

('OAuth 2.0 and OpenID Connect',
 'OAuth 2.0 delegates authorization via access tokens without sharing credentials. Grant types: authorization code (web apps), client credentials (service-to-service), device code (IoT). OpenID Connect adds identity layer with ID tokens (JWT). PKCE prevents authorization code interception in public clients.',
 'security'),

('Password Hashing: bcrypt, Argon2, scrypt',
 'Password hashing must be computationally expensive to resist brute force. bcrypt uses Blowfish with configurable cost factor. Argon2 (winner of Password Hashing Competition) adds memory-hardness, resisting GPU attacks. scrypt is memory-hard but less configurable. Never use MD5 or SHA-256 alone for passwords.',
 'security'),

('SQL Injection Prevention Techniques',
 'SQL injection occurs when user input is concatenated into queries. Prevention: parameterized queries (prepared statements), ORM query builders, input validation, least-privilege database accounts. Stored procedures provide an additional layer. WAFs catch common patterns but are not sufficient alone. OWASP #1 vulnerability.',
 'security'),

('JWT Token Security Best Practices',
 'JWTs encode claims as signed JSON. Best practices: use short expiration (15 min for access tokens), store refresh tokens server-side, validate all claims (iss, aud, exp, nbf), use RS256 or EdDSA (not HS256 with shared secrets), never store sensitive data in payloads (they are base64, not encrypted).',
 'security'),

('Zero Trust Architecture Principles',
 'Zero trust assumes no implicit trust based on network location. Principles: verify explicitly (authenticate and authorize every request), use least privilege access, assume breach (segment, monitor, encrypt). Implementation: identity-aware proxy, micro-segmentation, continuous verification, device posture assessment.',
 'security'),

('API Rate Limiting and DDoS Mitigation',
 'Rate limiting protects APIs from abuse: token bucket (smooth traffic), sliding window (accurate counts), fixed window (simple). DDoS mitigation: anycast routing disperses traffic, CDN edge filtering, challenge-response (CAPTCHAs), behavioral analysis. Layer 7 attacks require application-level defenses.',
 'security'),

('Secrets Management with Vault',
 'HashiCorp Vault provides centralized secrets management with dynamic secrets (generated on-demand, auto-revoked), encryption as a service, PKI certificate management, and detailed audit logging. Secrets engines generate database credentials, cloud IAM keys, and TLS certificates with automatic rotation.',
 'security'),

('Container Security Scanning',
 'Container security spans the lifecycle: scan base images for CVEs (Trivy, Grype), enforce minimal base images (distroless, Alpine), run as non-root user, use read-only filesystems, sign images (cosign, Notary). Runtime security: seccomp profiles, AppArmor/SELinux, network policies, runtime anomaly detection.',
 'security'),

('Encryption at Rest and in Transit',
 'Encryption in transit (TLS, mTLS) protects data on the wire. Encryption at rest protects stored data: full-disk encryption (LUKS, BitLocker), database-level (PostgreSQL pgcrypto, TDE), application-level (encrypt before storing). Key management is the hard part: use KMS services, rotate keys, maintain key hierarchy.',
 'security')

ON CONFLICT DO NOTHING;
