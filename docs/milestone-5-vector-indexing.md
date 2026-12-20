# Milestone 5 — Vector indexing and optimisation

**Goal:** make vector search fast without losing too much accuracy, and be able to prove it with numbers.

| Milestone item | Where you do it |
|---|---|
| Understand exact nearest-neighbour search | Part 1, Exercise 1 |
| Implement HNSW indexing | Exercise 2, Part 4 |
| Implement IVFFlat indexing | Exercise 3 |
| Compare query performance | Exercise 4 |
| Experiment with index parameters | Exercises 2 and 3 |
| Evaluate recall versus latency | Exercise 4 |
| Use EXPLAIN ANALYZE to inspect queries | Every exercise, plus Part 4.4 |

**Files you'll create or change**

```
backend/
├── scripts/
│   ├── __init__.py               NEW (empty)
│   └── benchmark/
│       ├── __init__.py           NEW (empty)
│       ├── common.py             NEW: DB connection + constants
│       ├── seed.py               NEW: synthetic dataset + exact ground truth
│       └── bench.py              NEW: build index, measure latency + recall
├── app/
│   ├── models.py                 CHANGE: declare the HNSW index
│   └── services/search/
│       └── search_service.py     CHANGE: set hnsw.ef_search per query
migrations/versions/
└── xxxx_add_hnsw_index.py        NEW: Alembic migration
```

Your setup: PostgreSQL 17 + **pgvector 1.0.0** (Docker image `pgvector/pgvector:pg17`), `nomic-embed-text` with 768 dimensions, cosine distance (`<=>`).

---

## Part 1 — Concepts

### 1.1 Exact nearest-neighbour search (what you have now)

Your current query in `search_service.py` becomes this SQL:

```sql
SELECT ...
FROM document_chunks JOIN documents ON ...
WHERE embedding_model = 'nomic-embed-text'
ORDER BY embedding <=> '[0.012, -0.034, ...]'   -- cosine distance
LIMIT 5;
```

Without an index, Postgres does this:

1. **Seq Scan**: reads *every* row in the table.
2. Computes the cosine distance between the query and each row's 768-number vector.
3. **Top-N heapsort**: keeps the 5 smallest distances.

The cost is `rows × dimensions`. That's 100% accurate (**recall = 1.0**), but it grows linearly. With 13 chunks it's instant. At 50,000 chunks it already takes tens of milliseconds, and at millions it takes seconds.

### 1.2 Approximate nearest-neighbour (ANN) indexes

An ANN index answers "which vectors are closest?" without looking at all of them. It trades a little accuracy for a lot of speed.

| | **HNSW** | **IVFFlat** |
|---|---|---|
| Idea | A layered graph. Each vector links to its nearest neighbours, and search walks the graph towards the query. | k-means splits vectors into `lists` (clusters). Search only looks inside the closest `probes` lists. |
| Build time | Slower | Fast |
| Index size / memory | Larger | Smaller |
| Speed vs recall | Usually better | Good, but more sensitive to tuning |
| Needs data before building? | No, works on an empty table | **Yes.** k-means needs representative data, or the clusters are bad. |
| Build options | `m` (default 16), `ef_construction` (default 64) | `lists` (default 100) |
| Query-time knob | `hnsw.ef_search` (default 40) | `ivfflat.probes` (default `sqrt(lists)`) |

### 1.3 Recall@k: how you measure "accuracy"

```
recall@10 = |ANN top-10  ∩  exact top-10| / 10
```

If the index returns 9 of the true 10 nearest neighbours, recall@10 = 0.9. You get the "true" top-10 by running the exact search once and storing the result (**ground truth**).

### 1.4 Three rules for Postgres to actually use the index

1. **The operator class must match the operator.** You search with `<=>` (cosine), so the index must use `vector_cosine_ops`. An index with `vector_l2_ops` is silently ignored.
2. **The query must be `ORDER BY <distance expression> ASC LIMIT k`.** Your code's `order_by(cosine_distance.asc()).limit(top_k)` is correct. Ordering by similarity (`1 - distance`) or `DESC` makes Postgres skip the index.
3. **The table must be big enough.** On a small table a seq scan is cheaper, so the planner ignores the index. This is why you need a benchmark dataset (Part 2).

---

## Part 2 — The benchmark harness

Your real table has about 13 chunks, so you can't see any index effect on it. Embedding 50,000 real chunks with Ollama would take a long time. Instead you'll create **separate benchmark tables** (`bench_chunks`, `bench_queries`, `bench_truth`) filled with synthetic 768-dimension vectors. Your real tables are never touched.

You don't need to install anything new: `numpy` and `pgvector.psycopg` are already in your venv (pgvector pulls in numpy).

Create the two empty package files first:

```bash
cd backend
mkdir -p scripts/benchmark
touch scripts/__init__.py scripts/benchmark/__init__.py
```

### 2.1 `backend/scripts/benchmark/common.py`

```python
import psycopg
from pgvector.psycopg import register_vector

from app.database import settings

DIM = 768
K = 10


def connect() -> psycopg.Connection:
    # SQLAlchemy URLs look like postgresql+psycopg://...; psycopg wants postgresql://...
    url = settings.DATABASE_URL.replace("postgresql+psycopg://", "postgresql://")
    conn = psycopg.connect(url, autocommit=True)
    register_vector(conn)  # lets psycopg send/receive numpy arrays as `vector`
    return conn
```

### 2.2 `backend/scripts/benchmark/seed.py`

This script creates the data, the test queries and the exact ground truth.

```python
"""Seed a synthetic benchmark dataset and compute exact ground truth.

Run from backend/:
    python -m scripts.benchmark.seed --rows 50000
"""
import argparse
import time

import numpy as np

from scripts.benchmark.common import DIM, K, connect


def make_vectors(rng, projection, n, noise):
    """Embedding-like vectors: real text embeddings use 768 numbers but vary
    along far fewer directions. So we draw points in a small "latent" space,
    project them up to 768 dimensions, add a little noise, and normalise."""
    latent = rng.normal(0, 1, (n, projection.shape[0]))
    vectors = latent @ projection
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors += rng.normal(0, noise / np.sqrt(DIM), (n, DIM))
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors.astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=50_000)
    parser.add_argument("--queries", type=int, default=100)
    parser.add_argument("--latent-dims", type=int, default=32)
    parser.add_argument("--noise", type=float, default=0.2)
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    projection = rng.normal(0, 1, (args.latent_dims, DIM))

    data = make_vectors(rng, projection, args.rows, args.noise)
    queries = make_vectors(rng, projection, args.queries, args.noise)

    conn = connect()

    # 1. Fresh tables, same vector size as document_chunks.
    conn.execute("DROP TABLE IF EXISTS bench_truth, bench_queries, bench_chunks")
    conn.execute(f"CREATE TABLE bench_chunks (id bigint PRIMARY KEY, embedding vector({DIM}) NOT NULL)")
    conn.execute(f"CREATE TABLE bench_queries (id int PRIMARY KEY, embedding vector({DIM}) NOT NULL)")
    conn.execute("CREATE TABLE bench_truth (query_id int PRIMARY KEY, ids bigint[] NOT NULL)")

    # 2. Bulk-load with binary COPY (much faster than INSERTs).
    start = time.perf_counter()
    with conn.cursor().copy("COPY bench_chunks (id, embedding) FROM STDIN WITH (FORMAT BINARY)") as copy:
        copy.set_types(["int8", "vector"])
        for i, vector in enumerate(data):
            copy.write_row((i, vector))
    with conn.cursor().copy("COPY bench_queries (id, embedding) FROM STDIN WITH (FORMAT BINARY)") as copy:
        copy.set_types(["int4", "vector"])
        for i, vector in enumerate(queries):
            copy.write_row((i, vector))
    conn.execute("VACUUM ANALYZE bench_chunks")
    print(f"Loaded {args.rows} rows and {args.queries} queries in {time.perf_counter() - start:.1f}s")

    # 3. Ground truth: exact top-K for every query.
    #    enable_indexscan = off forces a sequential scan, so the answer is
    #    exact even if an ANN index exists on the table.
    start = time.perf_counter()
    conn.execute("SET enable_indexscan = off")
    conn.execute(
        f"""
        INSERT INTO bench_truth (query_id, ids)
        SELECT q.id,
               ARRAY(SELECT c.id FROM bench_chunks c
                     ORDER BY c.embedding <=> q.embedding
                     LIMIT {K})
        FROM bench_queries q
        """
    )
    conn.execute("RESET enable_indexscan")
    print(f"Computed exact top-{K} for {args.queries} queries in {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
```

> **Why synthetic data looks like this:** purely random 768-dimension vectors are unrealistically hard for ANN indexes, because every point is about equally far from every other. Well-separated clusters are unrealistically easy, and IVFFlat gets perfect recall with `probes=1`. Real embeddings vary along relatively few directions, so the "latent space + projection" trick gives you a tradeoff curve that behaves more like real data. You can change `--latent-dims` and `--noise` to make the data harder or easier.

### 2.3 `backend/scripts/benchmark/bench.py`

This script builds an index, then measures latency and recall for a list of parameter values.

```python
"""Build an index on bench_chunks and measure latency and recall.

Run from backend/:
    python -m scripts.benchmark.bench exact
    python -m scripts.benchmark.bench hnsw --m 16 --ef-construction 64 --sweep 10 20 40 80 160
    python -m scripts.benchmark.bench ivfflat --lists 50 --sweep 1 2 4 8 16
    python -m scripts.benchmark.bench hnsw --keep-index --explain --sweep 40
"""
import argparse
import statistics
import time

from scripts.benchmark.common import K, connect

SEARCH_SQL = f"SELECT id FROM bench_chunks ORDER BY embedding <=> %s LIMIT {K}"


def drop_indexes(conn):
    conn.execute("DROP INDEX IF EXISTS bench_chunks_hnsw, bench_chunks_ivfflat")


def build_index(conn, args):
    drop_indexes(conn)
    if args.mode == "hnsw":
        sql = (
            "CREATE INDEX bench_chunks_hnsw ON bench_chunks "
            f"USING hnsw (embedding vector_cosine_ops) "
            f"WITH (m = {args.m}, ef_construction = {args.ef_construction})"
        )
        name = "bench_chunks_hnsw"
    else:
        sql = (
            "CREATE INDEX bench_chunks_ivfflat ON bench_chunks "
            f"USING ivfflat (embedding vector_cosine_ops) WITH (lists = {args.lists})"
        )
        name = "bench_chunks_ivfflat"

    # More memory lets the HNSW graph be built in RAM, which is much faster.
    conn.execute("SET maintenance_work_mem = '1GB'")
    start = time.perf_counter()
    conn.execute(sql)
    build_seconds = time.perf_counter() - start
    size = conn.execute(f"SELECT pg_size_pretty(pg_relation_size('{name}'))").fetchone()[0]
    print(f"Built {name} in {build_seconds:.1f}s, size {size}")


def set_search_param(conn, mode, value):
    # SET can't take bind parameters; set_config() can.
    if mode == "hnsw":
        conn.execute("SELECT set_config('hnsw.ef_search', %s, false)", (str(value),))
    elif mode == "ivfflat":
        conn.execute("SELECT set_config('ivfflat.probes', %s, false)", (str(value),))


def measure(conn, queries, truth):
    latencies, recalls = [], []
    for query_id, embedding in queries:
        start = time.perf_counter()
        ids = [row[0] for row in conn.execute(SEARCH_SQL, (embedding,))]
        latencies.append((time.perf_counter() - start) * 1000)
        recalls.append(len(set(ids) & truth[query_id]) / K)

    latencies.sort()
    p50 = statistics.median(latencies)
    p95 = latencies[int(len(latencies) * 0.95) - 1]
    return p50, p95, statistics.mean(recalls)


def explain(conn, query_id):
    # The query vector comes from a subquery so the plan doesn't print 768 numbers.
    sql = f"""
        EXPLAIN (ANALYZE, BUFFERS)
        SELECT id FROM bench_chunks
        ORDER BY embedding <=> (SELECT embedding FROM bench_queries WHERE id = %s)
        LIMIT {K}
    """
    for (line,) in conn.execute(sql, (query_id,)):
        print(line)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["exact", "hnsw", "ivfflat"])
    parser.add_argument("--m", type=int, default=16)
    parser.add_argument("--ef-construction", type=int, default=64)
    parser.add_argument("--lists", type=int, default=100)
    parser.add_argument("--sweep", type=int, nargs="*", default=[])
    parser.add_argument("--explain", action="store_true")
    parser.add_argument("--keep-index", action="store_true", help="reuse the existing index")
    args = parser.parse_args()

    conn = connect()
    queries = conn.execute("SELECT id, embedding FROM bench_queries ORDER BY id").fetchall()
    truth = {qid: set(ids) for qid, ids in conn.execute("SELECT query_id, ids FROM bench_truth")}

    if args.mode == "exact":
        drop_indexes(conn)
    elif not args.keep_index:
        build_index(conn, args)

    if args.explain:
        if args.sweep:
            set_search_param(conn, args.mode, args.sweep[0])
        explain(conn, queries[0][0])
        return

    measure(conn, queries[:10], truth)  # warm-up: load pages into cache

    print(f"{'param':>8} {'p50 ms':>8} {'p95 ms':>8} {'recall@' + str(K):>10}")
    for value in args.sweep or [None]:
        if value is not None:
            set_search_param(conn, args.mode, value)
        p50, p95, recall = measure(conn, queries, truth)
        label = "-" if value is None else str(value)
        print(f"{label:>8} {p50:>8.2f} {p95:>8.2f} {recall:>10.3f}")


if __name__ == "__main__":
    main()
```

### 2.4 Seed the data

Make sure Docker is up, then:

```bash
cd backend
source .venv/bin/activate
python -m scripts.benchmark.seed --rows 50000
```

This takes a few seconds to load and around 10 seconds for the ground truth. That 10 seconds is 100 exact searches, which is your first taste of why exact search doesn't scale.

---

## Part 3 — Exercises

Keep a results file open (see the template in Exercise 4) and write down every number.

### Exercise 1 — Exact search baseline + reading EXPLAIN ANALYZE

```bash
python -m scripts.benchmark.bench exact
python -m scripts.benchmark.bench exact --explain
```

Recall is 1.0 by definition. Note the p50 and p95 latency.

The plan looks like this (trimmed):

```
Limit  (actual time=112.111..112.112 rows=10 loops=1)
  ->  Sort  (actual time=112.110..112.110 rows=10 loops=1)
        Sort Key: ((embedding <=> (InitPlan 1).col1))
        Sort Method: top-N heapsort  Memory: 25kB
        ->  Seq Scan on bench_chunks  (actual time=0.036..108.729 rows=50000 loops=1)
              Buffers: shared hit=124822 read=25569
Execution Time: 112.124 ms
```

How to read it, from the bottom up:

| Line | Meaning |
|---|---|
| `Seq Scan ... rows=50000` | Read all 50,000 rows. This is the expensive part. |
| `Buffers: shared hit / read` | 8 KB pages taken from cache (`hit`) or from disk (`read`). Each 768-dimension vector is about 3 KB, so this number is large. |
| `Sort Method: top-N heapsort` | Computed a distance for every row and kept the best 10. |
| `actual time=A..B` | A = time to the first row, B = time to the last row, in ms. |
| `cost=...` (if shown) | The planner's *estimate*. `actual` is what really happened. |
| `Execution Time` | The total. This is the number you compare. |

**Try:** reseed with `--rows 100000` (or 200000) and rerun. Latency should roughly double each time, because exact search is linear.

### Exercise 2 — HNSW

**Step 1: build with the defaults and sweep `ef_search`.**

```bash
python -m scripts.benchmark.bench hnsw --m 16 --ef-construction 64 --sweep 10 20 40 80 160
```

Output shape (your numbers will differ):

```
Built bench_chunks_hnsw in 14.9s, size 195 MB
   param   p50 ms   p95 ms  recall@10
      10     0.6      0.8      0.86
      20     ...
      40     ...
      80     ...
     160     ...
```

What to notice:
- Latency drops from tens of ms (exact) to around 1 ms, more than 50x faster.
- Recall rises as `ef_search` grows, and latency rises slowly with it.
- `hnsw.ef_search` is the size of the candidate list kept during the graph walk. Bigger means more nodes visited, which gives better recall and slower queries. Keep it at or above `LIMIT`.

**Step 2: look at the plan.**

```bash
python -m scripts.benchmark.bench hnsw --keep-index --explain --sweep 40
```

```
Limit  (actual time=... rows=10 loops=1)
  ->  Index Scan using bench_chunks_hnsw on bench_chunks  (actual time=... rows=10 loops=1)
        Order By: (embedding <=> (InitPlan 1).col1)
        Buffers: shared hit=...
Execution Time: ~1 ms
```

The `Seq Scan` and `Sort` are gone. The index returns rows *already ordered by distance*, and `Buffers` is a tiny fraction of Exercise 1.

**Step 3: experiment with build parameters.** Rebuild with different `m` and `ef_construction`. The rule is `ef_construction >= 2 * m`.

```bash
python -m scripts.benchmark.bench hnsw --m 8  --ef-construction 32  --sweep 20 40 80
python -m scripts.benchmark.bench hnsw --m 16 --ef-construction 64  --sweep 20 40 80
python -m scripts.benchmark.bench hnsw --m 16 --ef-construction 128 --sweep 20 40 80
python -m scripts.benchmark.bench hnsw --m 32 --ef-construction 128 --sweep 20 40 80
```

| Parameter | What it controls | Higher value means |
|---|---|---|
| `m` | Max links per node in the graph | Better recall, bigger index, slower build and inserts |
| `ef_construction` | Candidate list size while *building* | Better-quality graph (better recall), slower build |
| `hnsw.ef_search` | Candidate list size while *searching* | Better recall, slower queries (and it's free to change per query) |

Write down **build time and index size** too, not just query speed. In my test run, `m=8, ef_construction=32` built twice as fast as the defaults but recall at `ef_search=40` dropped sharply.

### Exercise 3 — IVFFlat

Starting points from the pgvector docs: `lists = rows / 1000` for up to 1M rows (`sqrt(rows)` above that), and `probes = sqrt(lists)`.

For 50,000 rows, start with `lists = 50`:

```bash
python -m scripts.benchmark.bench ivfflat --lists 50  --sweep 1 2 4 7 16 50
python -m scripts.benchmark.bench ivfflat --lists 100 --sweep 1 2 4 10 20
python -m scripts.benchmark.bench ivfflat --lists 200 --sweep 1 4 14 30
python -m scripts.benchmark.bench ivfflat --keep-index --explain --sweep 4
```

What to notice:
- **Build time is much faster than HNSW** (around 1 s vs 15 s in my test).
- `probes=1` searches only the single closest list. It's fast, but it misses neighbours that sit just across a list boundary.
- Each extra probe scans one more list, so latency grows roughly **linearly** with `probes`.
- With `probes = lists` you scan everything. That's exact search again, and the planner stops using the index.
- More `lists` means smaller lists, so each probe is cheaper, but you need more probes for the same recall.

**Try the "IVFFlat on empty table" mistake on purpose:** create the index first, then insert data, and compare recall. The lists are k-means centroids computed *at build time*. If the table was empty or tiny, the centroids are meaningless. HNSW doesn't have this problem.

```sql
-- in psql (docker exec -it devdocs-postgres psql -U devdocs_user -d devdocs)
CREATE TABLE bench_empty (LIKE bench_chunks);
CREATE INDEX bench_empty_ivf ON bench_empty USING ivfflat (embedding vector_cosine_ops) WITH (lists = 50);
INSERT INTO bench_empty SELECT * FROM bench_chunks;
-- now EXPLAIN ANALYZE a query on bench_empty and compare with bench_chunks
DROP TABLE bench_empty;
```

### Exercise 4 — Compare: recall vs latency

Fill in a table like this (put it in your README; it's great interview material):

```markdown
Dataset: 50,000 synthetic vectors, 768 dims, cosine, k = 10, 100 queries

| Method  | Build params              | Query param    | Build (s) | Size  | p50 (ms) | p95 (ms) | Recall@10 |
|---------|---------------------------|----------------|-----------|-------|----------|----------|-----------|
| Exact   | -                         | -              | -         | -     |          |          | 1.000     |
| HNSW    | m=16, ef_construction=64  | ef_search=20   |           |       |          |          |           |
| HNSW    | m=16, ef_construction=64  | ef_search=40   |           |       |          |          |           |
| HNSW    | m=16, ef_construction=64  | ef_search=80   |           |       |          |          |           |
| HNSW    | m=32, ef_construction=128 | ef_search=40   |           |       |          |          |           |
| IVFFlat | lists=50                  | probes=1       |           |       |          |          |           |
| IVFFlat | lists=50                  | probes=7       |           |       |          |          |           |
| IVFFlat | lists=100                 | probes=10      |           |       |          |          |           |
```

Then answer these questions in writing:

1. What is the **cheapest setting that reaches recall ≥ 0.95** for each index type, and what's its p95 latency?
2. How many times faster than exact is that?
3. If you double the rows, how does each method's latency change? (Reseed with `--rows 100000` and repeat a few rows of the table.)
4. Which would you choose for this project, and why?

Optional: plot **recall (x-axis) vs p50 latency (y-axis)**, one line per index config. The curve closest to the bottom-right corner (high recall, low latency) is the best tradeoff.

Benchmarking hygiene:
- The script runs a warm-up pass, so the first query doesn't pay for loading pages from disk.
- Run each configuration twice. If the numbers vary more than about 10%, close other heavy apps.
- Client-side timings include the network round trip to Docker. `EXPLAIN ANALYZE`'s `Execution Time` excludes it, so expect it to be slightly lower.

---

## Part 4 — Apply it to your app

The benchmarks tell you HNSW (with the defaults) is the right default for this project. It works on an empty table, it doesn't need rebuilding as documents are added, and it has the best recall-latency curve. Now add it to `document_chunks`.

### 4.1 Declare the index on the model: `backend/app/models.py`

Declaring it here keeps Alembic autogenerate in sync, so a future autogenerate won't try to drop it.

```python
from sqlalchemy import (
    String,
    Text,
    Integer,
    DateTime,
    ForeignKey,
    UniqueConstraint,
    Index,                      # <-- ADD
)
```

```python
class DocumentChunkRecord(Base):

    __tablename__ = "document_chunks"

    __table_args__ = (
        UniqueConstraint(
            "document_id",
            "chunk_index",
            name="uq_document_chunk_index"
        ),
        # ADD: HNSW index for cosine distance (<=>)
        Index(
            "ix_document_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
    )
```

### 4.2 Migration: `migrations/versions/xxxx_add_hnsw_index.py`

Generate an empty revision (run it from the project root, where `alembic.ini` lives):

```bash
alembic revision -m "add hnsw index on chunk embeddings"
```

Fill in `upgrade` and `downgrade`. Keep the `revision` and `down_revision` values Alembic generated; `down_revision` should be `'4dd09e09c480'`.

```python
from alembic import op


def upgrade() -> None:
    op.create_index(
        "ix_document_chunks_embedding_hnsw",
        "document_chunks",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_with={"m": 16, "ef_construction": 64},
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )


def downgrade() -> None:
    op.drop_index("ix_document_chunks_embedding_hnsw", table_name="document_chunks")
```

```bash
alembic upgrade head
```

Check it in psql:

```sql
\d document_chunks
-- "ix_document_chunks_embedding_hnsw" hnsw (embedding vector_cosine_ops) WITH (m='16', ef_construction='64')
```

> With a big production table, you'd use `CREATE INDEX CONCURRENTLY` so writes aren't blocked during the build. That needs to run outside a transaction (`with op.get_context().autocommit_block():` in Alembic). It isn't needed for your table.

### 4.3 Tune `ef_search` per query: `backend/app/services/search/search_service.py`

`ef_search` is a query-time setting. Set it with `set_config(..., true)`, where `true` means "local to this transaction". That matters because database connections are **pooled**. A plain `SET` would stick to the connection and leak into whatever request uses it next.

```python
import os                                   # <-- ADD
from sqlalchemy import select, text         # <-- ADD text
from sqlalchemy.orm import Session
from uuid import UUID

...

HNSW_EF_SEARCH = int(os.getenv("HNSW_EF_SEARCH", "40"))   # <-- ADD (pick from your Exercise 4 results)


def semantic_search(db: Session, query: str, top_k: int = 5, ...) -> list[SearchResult]:
    ...
    statement = (
        select(...)
        ...
        .order_by(cosine_distance.asc())     # keep: ASC distance + LIMIT = index-friendly
        .limit(top_k)
    )

    # ADD: applies only to this transaction (the request's session)
    db.execute(
        text("SELECT set_config('hnsw.ef_search', :value, true)"),
        {"value": str(max(HNSW_EF_SEARCH, top_k))},
    )

    rows = db.execute(statement).all()
    ...
```

Why `max(HNSW_EF_SEARCH, top_k)`: if a user asks for `top_k=50` and `ef_search` is 40, the graph walk keeps only 40 candidates. The candidate list should always be at least as big as the result size.

Add it to `backend/.env.example` so it's documented:

```
HNSW_EF_SEARCH=40
```

### 4.4 Filters + ANN indexes (important for your metadata filtering)

Your search adds `WHERE` filters (`embedding_model`, `document_id`, `page_number`, `source`). With an ANN index, Postgres:

1. walks the HNSW graph to get the nearest candidates, then
2. **applies the WHERE filter afterwards.**

So if `ef_search = 40` and only 1 of those 40 candidates belongs to the document you filtered on, you get **1 result instead of 5**. That's the classic filtered-ANN problem.

pgvector solves this with **iterative index scans**. In pgvector 1.0 they're **on by default** (`hnsw.iterative_scan = strict_order`). When the filter removes too many rows, the scan continues into the graph until it finds enough, up to `hnsw.max_scan_tuples` (default 20,000). Check yours:

```sql
SHOW hnsw.iterative_scan;     -- strict_order
SHOW hnsw.max_scan_tuples;    -- 20000
```

(IVFFlat's equivalent, `ivfflat.iterative_scan`, is **off** by default.)

Other tools:
- **Very selective filter** (for example, one small document out of thousands): an ordinary B-tree index on `document_id` lets the planner fetch just that document's chunks and sort them exactly. That's often faster *and* exact. Your `uq_document_chunk_index (document_id, chunk_index)` constraint already gives you a usable B-tree on `document_id`.
- **One embedding model per index:** if you ever store several models in the same table, use a partial index such as `CREATE INDEX ... USING hnsw (embedding vector_cosine_ops) WHERE embedding_model = 'nomic-embed-text'`.

**Stretch exercise:** add a `category int` column to `bench_chunks` (`UPDATE bench_chunks SET category = id % 100`), then benchmark `WHERE category = 7 ORDER BY embedding <=> ... LIMIT 10`. Compare results with `hnsw.iterative_scan` set to `off` vs `strict_order`, and count the rows returned and the recall each time.

### 4.5 EXPLAIN your real app query

Your table is tiny, so the planner will choose a seq scan, which is correct. To check that your app's SQL *is able to* use the index, disable seq scans for one transaction:

```sql
BEGIN;
SET LOCAL enable_seqscan = off;

EXPLAIN ANALYZE
SELECT c.id, d.filename, c.embedding <=> q.embedding AS cosine_distance
FROM document_chunks c
JOIN documents d ON d.id = c.document_id,
     (SELECT embedding FROM document_chunks LIMIT 1) AS q
WHERE c.embedding_model = 'nomic-embed-text'
ORDER BY c.embedding <=> q.embedding
LIMIT 5;

ROLLBACK;
```

You want to see `Index Scan using ix_document_chunks_embedding_hnsw`. If you still see `Seq Scan` + `Sort`, check the three rules in Part 1.4.

You can also print the exact SQL your SQLAlchemy code generates, which is useful for debugging:

```python
print(statement.compile(dialect=db.bind.dialect))
```

---

## Part 5 — Gotchas

| Symptom | Cause | Fix |
|---|---|---|
| Index exists but the plan shows `Seq Scan` | Table too small, so the planner thinks a seq scan is cheaper | Expected behaviour. Test with `SET LOCAL enable_seqscan = off` |
| Index never used, even on a big table | Wrong opclass (`vector_l2_ops` with `<=>`), or `ORDER BY` similarity / `DESC` | Use `vector_cosine_ops` and `ORDER BY distance ASC LIMIT k` |
| Fewer results than `top_k` with filters | ANN filters *after* the graph walk | Iterative scans (on by default for HNSW in pgvector 1.0), raise `ef_search` |
| `NOTICE: hnsw graph no longer fits into maintenance_work_mem` | Build is spilling and gets much slower | `SET maintenance_work_mem = '1GB'` before `CREATE INDEX` (the bench script does this) |
| `could not resize shared memory segment` during build | Parallel build workers + Docker's 64 MB `/dev/shm` | Add `shm_size: 1gb` under the `postgres` service in `docker-compose.yml`, or `SET max_parallel_maintenance_workers = 0` |
| IVFFlat recall is terrible | Index built on an empty or tiny table | Build after loading data, and `REINDEX` after large data changes |
| Uploads got slower | Every insert also updates the HNSW graph | Normal. For bulk loads: drop index, load, recreate |
| Benchmark numbers jump around | Cold cache, other apps running | Warm-up pass, repeat runs, compare p50 not single runs |

---

## Part 6 — Clean up

When you're done benchmarking:

```sql
DROP TABLE IF EXISTS bench_truth, bench_queries, bench_chunks;
```

You might want to keep the `scripts/benchmark/` code. It's how you'll re-tune when your real data grows.

---

## Deliverable checklist

- [ ] `scripts/benchmark/` seeds data, computes ground truth, and benchmarks exact / HNSW / IVFFlat
- [ ] You can explain the exact search plan (`Seq Scan` + `top-N heapsort`) and why it's linear
- [ ] HNSW sweep: `ef_search` vs recall and latency recorded
- [ ] HNSW build-parameter experiment: `m` / `ef_construction` vs build time, size and recall
- [ ] IVFFlat sweep: `lists` / `probes` vs recall and latency recorded
- [ ] Results table + written answers to the 4 questions in Exercise 4
- [ ] `EXPLAIN ANALYZE` output captured for exact, HNSW and IVFFlat
- [ ] HNSW index added to `document_chunks` via the model + Alembic migration
- [ ] `search_service.py` sets `hnsw.ef_search` per transaction with `set_config(..., true)`
- [ ] You can explain the filtered-ANN problem and how iterative scans fix it

**Deliverable:** a measured, documented recall-versus-latency tradeoff, and an HNSW-indexed search endpoint tuned from those measurements.
