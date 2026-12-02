# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""PostgreSQL + pgvector client for the RAG Vector DB (Layer 1, in-boundary).

Role
----
Stores TOKENIZED (PII-free) document chunks and their embeddings, and does
semantic (cosine) retrieval of that tokenized context for RAG. It runs on the
existing Vault host's PostgreSQL (``pgvector`` extension) -- no new infra. Because
the orchestrator tokenizes text before it is chunked/embedded, only
``<PII:TYPE:HASH>``-masked content is ever persisted here; the token->value
mapping stays in Vault. **Callers MUST pass already-tokenized text.**

Backends
--------
* PostgreSQL + pgvector when ``VECTORDB_URL`` is set (production / integration).
* An in-process, brute-force cosine store otherwise (dev / CI), mirroring the
  prototype's other dev fallbacks (S3->local dir, Vault->in-memory dict). The
  public API is identical, so nothing downstream changes when the URL is set.

Schema (created by :meth:`VectorDBClient.ensure_schema`)
--------------------------------------------------------
``rag_documents(doc_id PK, tokenized_text, metadata jsonb, created_at)``
``rag_chunks(id, doc_id FK, chunk_index, chunk_text, embedding vector(DIM), created_at)``
The ``vector(DIM)`` width is fixed at create time and MUST match the embedding
model (see ``vectordb/embeddings.py``); changing models means recreating the table.

Environment
-----------
VECTORDB_URL   libpq URL, e.g. ``postgres://user:pass@vault-host:5432/pii_firewall``.
               Unset -> in-memory fallback (dev only; not durable across restarts).
VECTORDB_DIM   Override the vector column width (defaults to embeddings.default_dim()).

Failure posture
---------------
Reads (``search_similar``/``get_document``) fail soft: on a DB error they log and
return an empty result so a Vector DB outage degrades RAG to "no context" rather
than breaking the request. Writes surface errors to the caller.

Security
--------
All SQL is a fixed string literal with ``%s`` bound parameters -- table and index
names are compile-time constants, never built from configuration or user input, so
there is no identifier interpolation anywhere in this module. Embedding vectors are
rendered to a pgvector literal only from validated floats, so no untrusted string is
interpolated.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional, Sequence

import db_connection
from db_connection import DB_ERRORS

from . import embeddings


logger = logging.getLogger("pii_firewall.vectordb.client")

# Table and index names are fixed constants, not configuration. Every statement in
# this module is therefore a plain string literal (values still travel as %s bound
# parameters), which keeps identifier interpolation out of the SQL entirely.
_DOCUMENTS_TABLE = "rag_documents"
_CHUNKS_TABLE = "rag_chunks"
_RULES_TABLE = "rag_semantic_rules"

# Semantic PII rules are embedded with nomic-embed-text (768-dim) by default.
# Kept separate from the RAG chunks dimension (VECTORDB_DIM) because the two use
# different embedding models and pgvector sets a column's width at CREATE time.
_DEFAULT_RULES_DIM = 768

_CREATE_EXTENSION_VECTOR_SQL = "CREATE EXTENSION IF NOT EXISTS vector;"

_CREATE_DOCUMENTS_TABLE_SQL = (
    "CREATE TABLE IF NOT EXISTS rag_documents ("
    "  doc_id TEXT PRIMARY KEY,"
    "  tokenized_text TEXT,"
    "  metadata JSONB NOT NULL DEFAULT '{}'::jsonb,"
    "  created_at TIMESTAMPTZ NOT NULL DEFAULT now()"
    ");"
)


def _create_chunks_table_sql(dim: int) -> str:
    """DDL for ``rag_chunks``. ``dim`` is coerced to ``int``, so only a number is
    ever formatted into the ``vector(N)`` column type (pgvector sets the width at
    CREATE time and it cannot be supplied as a bound parameter)."""
    return (
        "CREATE TABLE IF NOT EXISTS rag_chunks ("
        "  id BIGSERIAL PRIMARY KEY,"
        "  doc_id TEXT NOT NULL REFERENCES rag_documents(doc_id)"
        "    ON DELETE CASCADE,"
        "  chunk_index INTEGER NOT NULL,"
        "  chunk_text TEXT NOT NULL,"
        "  embedding vector(" + str(int(dim)) + ") NOT NULL,"
        "  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),"
        "  UNIQUE (doc_id, chunk_index)"
        ");"
    )


def _create_rules_table_sql(dim: int) -> str:
    """DDL for ``rag_semantic_rules`` (see :func:`_create_chunks_table_sql`)."""
    return (
        "CREATE TABLE IF NOT EXISTS rag_semantic_rules ("
        "  rule_id TEXT PRIMARY KEY,"
        "  example_text TEXT NOT NULL,"
        "  action TEXT NOT NULL,"
        "  description TEXT NOT NULL DEFAULT '',"
        "  embedding vector(" + str(int(dim)) + ") NOT NULL,"
        "  metadata JSONB NOT NULL DEFAULT '{}'::jsonb,"
        "  created_at TIMESTAMPTZ NOT NULL DEFAULT now()"
        ");"
    )


# Pre-baked ANN index DDL per table, HNSW first then IVFFlat (older pgvector builds
# lack HNSW). Looked up by table name so the statements stay literal constants.
_ANN_INDEX_SQL: Dict[str, Sequence[tuple]] = {
    _CHUNKS_TABLE: (
        (
            "hnsw",
            "CREATE INDEX IF NOT EXISTS rag_chunks_embedding_idx ON rag_chunks "
            "USING hnsw (embedding vector_cosine_ops);",
        ),
        (
            "ivfflat",
            "CREATE INDEX IF NOT EXISTS rag_chunks_embedding_idx ON rag_chunks "
            "USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);",
        ),
    ),
    _RULES_TABLE: (
        (
            "hnsw",
            "CREATE INDEX IF NOT EXISTS rag_semantic_rules_embedding_idx "
            "ON rag_semantic_rules USING hnsw (embedding vector_cosine_ops);",
        ),
        (
            "ivfflat",
            "CREATE INDEX IF NOT EXISTS rag_semantic_rules_embedding_idx "
            "ON rag_semantic_rules USING ivfflat (embedding vector_cosine_ops) "
            "WITH (lists = 100);",
        ),
    ),
}


def _to_vector_literal(vector: Sequence[float]) -> str:
    """Render an embedding as a pgvector text literal, e.g. ``[0.1,-0.2,0.3]``.

    Each component is coerced to ``float`` (raising on non-numeric input), so the
    resulting string contains only numbers and is safe to bind via ``%s::vector``.
    """
    return "[" + ",".join(format(float(component), ".8g") for component in vector) + "]"


def _cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine distance (1 - cosine similarity); matches pgvector's ``<=>``."""
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 1.0
    return 1.0 - (dot / (math.sqrt(norm_a) * math.sqrt(norm_b)))


def _is_pgvector_missing_error(exc: BaseException) -> bool:
    """Heuristically decide whether ``exc`` is a "pgvector not installed" failure.

    ``CREATE EXTENSION vector`` fails when the extension's files are not on the
    server (SQLSTATE 58P01 / undefined_file, "could not open extension control
    file") or the role may not create it (42501 / insufficient_privilege), and any
    later ``vector(N)`` / ``::vector`` reference fails with 42704 / undefined_object
    ("type \"vector\" does not exist"). We match on the SQLSTATE when psycopg
    exposes it, else fall back to the message text, so callers can downgrade these
    to a warning instead of crashing.
    """
    sqlstate = getattr(exc, "sqlstate", None) or getattr(exc, "pgcode", None)
    if sqlstate in {"58P01", "42501", "42704", "0A000"}:
        return True
    text = str(exc).lower()
    if "vector" not in text:
        return False
    return any(
        marker in text
        for marker in (
            "extension",
            "control file",
            'type "vector" does not exist',
            "type vector does not exist",
            "could not open",
        )
    )


# ==========================================================================
# In-memory backend (dev / CI)
# ==========================================================================
class _MemoryVectorBackend:
    """Brute-force cosine store. Not durable; for local dev and unit tests."""

    persistent = False

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._docs: Dict[str, Dict[str, Any]] = {}
        # doc_id -> list of {"chunk_index","chunk_text","embedding"}
        self._chunks: Dict[str, List[Dict[str, Any]]] = {}
        # rule_id -> {"rule_id","example_text","action","description","embedding","metadata"}
        self._rules: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def ensure_schema(self) -> None:  # no-op; nothing to create in memory
        return None

    def ensure_rules_schema(self, rules_dim: Optional[int] = None) -> None:
        return None  # no-op; nothing to create in memory

    def store_document(
        self,
        doc_id: str,
        tokenized_text: str,
        chunks: Sequence[str],
        embeddings_: Sequence[Sequence[float]],
        metadata: Optional[Dict[str, Any]],
    ) -> None:
        with self._lock:
            self._docs[doc_id] = {
                "doc_id": doc_id,
                "tokenized_text": tokenized_text,
                "metadata": dict(metadata or {}),
            }
            self._chunks[doc_id] = [
                {
                    "chunk_index": index,
                    "chunk_text": chunk,
                    "embedding": [float(x) for x in embedding],
                }
                for index, (chunk, embedding) in enumerate(zip(chunks, embeddings_))
            ]

    def search_similar(
        self, query_embedding: Sequence[float], top_k: int
    ) -> List[Dict[str, Any]]:
        query = [float(x) for x in query_embedding]
        scored: List[Dict[str, Any]] = []
        with self._lock:
            for doc_id, chunk_rows in self._chunks.items():
                for row in chunk_rows:
                    distance = _cosine_distance(query, row["embedding"])
                    scored.append(
                        {
                            "doc_id": doc_id,
                            "chunk_index": row["chunk_index"],
                            "chunk_text": row["chunk_text"],
                            "distance": distance,
                            "similarity": 1.0 - distance,
                        }
                    )
        scored.sort(key=lambda item: item["distance"])
        return scored[: max(top_k, 0)]

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            doc = self._docs.get(doc_id)
            if not doc:
                return None
            chunk_rows = sorted(
                self._chunks.get(doc_id, []), key=lambda item: item["chunk_index"]
            )
            return {
                "doc_id": doc["doc_id"],
                "tokenized_text": doc["tokenized_text"],
                "metadata": dict(doc["metadata"]),
                "chunks": [row["chunk_text"] for row in chunk_rows],
                "chunk_count": len(chunk_rows),
            }

    # -- semantic rules ----------------------------------------------------
    def store_rule(
        self,
        rule_id: str,
        embedding: Sequence[float],
        example_text: str,
        action: str,
        description: str,
        metadata: Optional[Dict[str, Any]],
    ) -> None:
        with self._lock:
            self._rules[rule_id] = {
                "rule_id": rule_id,
                "example_text": example_text,
                "action": action,
                "description": description,
                "embedding": [float(x) for x in embedding],
                "metadata": dict(metadata or {}),
            }

    def search_rules(
        self, query_embedding: Sequence[float], top_k: int
    ) -> List[Dict[str, Any]]:
        query = [float(x) for x in query_embedding]
        scored: List[Dict[str, Any]] = []
        with self._lock:
            for rule in self._rules.values():
                if rule["metadata"].get("enabled") is False:
                    continue  # switched off by an admin
                distance = _cosine_distance(query, rule["embedding"])
                scored.append(
                    {
                        "rule_id": rule["rule_id"],
                        "example_text": rule["example_text"],
                        "action": rule["action"],
                        "description": rule["description"],
                        "metadata": dict(rule["metadata"]),
                        "distance": distance,
                        "similarity": 1.0 - distance,
                    }
                )
        scored.sort(key=lambda item: item["distance"])
        return scored[: max(top_k, 0)]

    def list_rules(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [
                {
                    "rule_id": rule["rule_id"],
                    "example_text": rule["example_text"],
                    "action": rule["action"],
                    "description": rule["description"],
                    "metadata": dict(rule["metadata"]),
                }
                for rule in self._rules.values()
            ]

    def update_rule_metadata(self, rule_id: str, patch: Dict[str, Any]) -> bool:
        with self._lock:
            rule = self._rules.get(rule_id)
            if rule is None:
                return False
            rule["metadata"] = {**rule["metadata"], **dict(patch)}
            return True

    def delete_rule(self, rule_id: str) -> bool:
        with self._lock:
            return self._rules.pop(rule_id, None) is not None

    def count_rules(self) -> int:
        with self._lock:
            return len(self._rules)

    def close(self) -> None:
        return None


# ==========================================================================
# PostgreSQL + pgvector backend
# ==========================================================================
class _PostgresVectorBackend:
    """pgvector-backed store. psycopg is optional: this module loads
    (and the in-memory backend works) without the driver installed."""

    persistent = True

    def __init__(self, url: str, dim: int) -> None:
        self.url = url
        self.dim = dim
        self.documents_table = _DOCUMENTS_TABLE
        self.chunks_table = _CHUNKS_TABLE
        # Semantic PII rules live in their OWN table so they can use a different
        # embedding width (e.g. nomic-embed-text is 768-dim) than the RAG chunks
        # table without a pgvector column-dimension conflict. Its dimension is
        # fixed at ensure_rules_schema() time.
        self.rules_table = _RULES_TABLE
        self.rules_dim: Optional[int] = None
        self._pool = None
        self._no_pool = False
        self._psycopg = None
        self._lock = threading.Lock()

    # -- connection management --------------------------------------------
    def _driver(self):
        if self._psycopg is None:
            try:
                import psycopg  # psycopg 3
            except ImportError as exc:
                raise RuntimeError(
                    "psycopg (v3) is required for the PostgreSQL Vector DB backend "
                    "(pip install 'psycopg[binary]'). Unset VECTORDB_URL to use the "
                    "in-memory dev fallback."
                ) from exc
            self._psycopg = psycopg
        return self._psycopg

    def _ensure_pool(self):
        if self._pool is not None or self._no_pool:
            return self._pool
        with self._lock:
            if self._pool is not None or self._no_pool:
                return self._pool
            self._driver()  # fail fast with a clear message if psycopg is missing
            try:
                from psycopg_pool import ConnectionPool

                # connection_class supplies a freshly-minted Cognito M2M access
                # token as the password for every NEW connection the pool opens,
                # including replacements made hours after start-up.
                pool = ConnectionPool(
                    self.url,
                    min_size=1,
                    max_size=8,
                    open=False,
                    **db_connection.pool_kwargs(self._psycopg),
                )
                pool.open()
                self._pool = pool
                logger.info("Vector DB connection pool opened.")
            except ImportError:
                # psycopg_pool is optional; fall back to per-call connections
                # (flagged so the import is not retried on every call).
                logger.info(
                    "psycopg_pool not installed; using per-call Vector DB connections."
                )
                self._no_pool = True
        return self._pool

    @contextmanager
    def _connection(self) -> Iterator[Any]:
        """Yield a connection (pooled if available), committing on success."""
        pool = self._ensure_pool()
        if pool is not None:
            with pool.connection() as conn:
                yield conn  # psycopg_pool commits/rolls back on context exit
            return
        conn = db_connection.connect(self._driver(), self.url)
        committed = False
        try:
            yield conn
            conn.commit()
            committed = True
        finally:
            # Any failure, of any type, rolls the transaction back before close.
            if not committed:
                conn.rollback()
            conn.close()

    # -- schema ------------------------------------------------------------
    def ensure_schema(self) -> None:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(_CREATE_EXTENSION_VECTOR_SQL)
                cur.execute(_CREATE_DOCUMENTS_TABLE_SQL)
                cur.execute(_create_chunks_table_sql(self.dim))
            self._create_vector_index(conn, self.chunks_table)
        logger.info(
            "Vector DB schema ready (%s, %s; dim=%d).",
            self.documents_table,
            self.chunks_table,
            self.dim,
        )

    def _create_vector_index(self, conn, table: str) -> None:
        """Create an ANN index on ``table``, preferring HNSW, then IVFFlat, else
        a sequential scan.

        Older pgvector builds lack HNSW; each attempt is isolated in its own
        transaction so a failure does not poison later statements.
        """
        for label, statement in _ANN_INDEX_SQL[table]:
            try:
                with conn.cursor() as cur:
                    cur.execute(statement)
                conn.commit()
                logger.info("Vector DB ANN index ready (%s).", label)
                return
            except DB_ERRORS as exc:  # opclass/version dependent
                conn.rollback()
                logger.warning("Could not create %s index: %s", label, type(exc).__name__)
        logger.warning(
            "No ANN index created; cosine search will use a sequential scan "
            "(fine for a prototype-sized corpus)."
        )

    # -- operations --------------------------------------------------------
    def store_document(
        self,
        doc_id: str,
        tokenized_text: str,
        chunks: Sequence[str],
        embeddings_: Sequence[Sequence[float]],
        metadata: Optional[Dict[str, Any]],
    ) -> None:
        metadata_json = json.dumps(metadata or {})
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO rag_documents "
                    "(doc_id, tokenized_text, metadata) VALUES (%s, %s, %s::jsonb) "
                    "ON CONFLICT (doc_id) DO UPDATE SET "
                    "tokenized_text = EXCLUDED.tokenized_text, "
                    "metadata = EXCLUDED.metadata;",
                    (doc_id, tokenized_text, metadata_json),
                )
                # Replace any prior chunks so re-storing a doc_id is idempotent.
                cur.execute(
                    "DELETE FROM rag_chunks WHERE doc_id = %s;",
                    (doc_id,),
                )
                for index, (chunk, embedding) in enumerate(zip(chunks, embeddings_)):
                    cur.execute(
                        "INSERT INTO rag_chunks "
                        "(doc_id, chunk_index, chunk_text, embedding) "
                        "VALUES (%s, %s, %s, %s::vector);",
                        (doc_id, index, chunk, _to_vector_literal(embedding)),
                    )

    def search_similar(
        self, query_embedding: Sequence[float], top_k: int
    ) -> List[Dict[str, Any]]:
        literal = _to_vector_literal(query_embedding)
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT doc_id, chunk_index, chunk_text, "
                    "       embedding <=> %s::vector AS distance "
                    "FROM rag_chunks "
                    "ORDER BY embedding <=> %s::vector "
                    "LIMIT %s;",
                    (literal, literal, int(top_k)),
                )
                rows = cur.fetchall()
        results: List[Dict[str, Any]] = []
        for doc_id, chunk_index, chunk_text, distance in rows:
            dist = float(distance)
            results.append(
                {
                    "doc_id": doc_id,
                    "chunk_index": chunk_index,
                    "chunk_text": chunk_text,
                    "distance": dist,
                    "similarity": 1.0 - dist,
                }
            )
        return results

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT doc_id, tokenized_text, metadata FROM rag_documents "
                    "WHERE doc_id = %s;",
                    (doc_id,),
                )
                doc_row = cur.fetchone()
                if not doc_row:
                    return None
                cur.execute(
                    "SELECT chunk_text FROM rag_chunks "
                    "WHERE doc_id = %s ORDER BY chunk_index;",
                    (doc_id,),
                )
                chunk_rows = cur.fetchall()
        metadata = doc_row[2]
        if isinstance(metadata, str):  # some drivers return JSONB as text
            try:
                metadata = json.loads(metadata)
            except json.JSONDecodeError:
                metadata = {}
        chunks = [row[0] for row in chunk_rows]
        return {
            "doc_id": doc_row[0],
            "tokenized_text": doc_row[1],
            "metadata": metadata or {},
            "chunks": chunks,
            "chunk_count": len(chunks),
        }

    # -- semantic rules ----------------------------------------------------
    def ensure_rules_schema(self, rules_dim: int) -> None:
        """Create the semantic-rules table (its own ``vector(rules_dim)`` width)."""
        self.rules_dim = int(rules_dim)
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(_CREATE_EXTENSION_VECTOR_SQL)
                cur.execute(_create_rules_table_sql(self.rules_dim))
            self._create_vector_index(conn, self.rules_table)
        logger.info(
            "Vector DB semantic-rules schema ready (%s; dim=%d).",
            self.rules_table,
            self.rules_dim,
        )

    def store_rule(
        self,
        rule_id: str,
        embedding: Sequence[float],
        example_text: str,
        action: str,
        description: str,
        metadata: Optional[Dict[str, Any]],
    ) -> None:
        metadata_json = json.dumps(metadata or {})
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO rag_semantic_rules "
                    "(rule_id, example_text, action, description, embedding, metadata) "
                    "VALUES (%s, %s, %s, %s, %s::vector, %s::jsonb) "
                    "ON CONFLICT (rule_id) DO UPDATE SET "
                    "example_text = EXCLUDED.example_text, "
                    "action = EXCLUDED.action, "
                    "description = EXCLUDED.description, "
                    "embedding = EXCLUDED.embedding, "
                    "metadata = EXCLUDED.metadata;",
                    (
                        rule_id,
                        example_text,
                        action,
                        description,
                        _to_vector_literal(embedding),
                        metadata_json,
                    ),
                )

    def search_rules(
        self, query_embedding: Sequence[float], top_k: int
    ) -> List[Dict[str, Any]]:
        literal = _to_vector_literal(query_embedding)
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT rule_id, example_text, action, description, metadata, "
                    "       embedding <=> %s::vector AS distance "
                    "FROM rag_semantic_rules "
                    "WHERE NOT (metadata @> '{\"enabled\": false}'::jsonb) "
                    "ORDER BY embedding <=> %s::vector "
                    "LIMIT %s;",
                    (literal, literal, int(top_k)),
                )
                rows = cur.fetchall()
        return [self._rule_row(row, include_distance=True) for row in rows]

    def list_rules(self) -> List[Dict[str, Any]]:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT rule_id, example_text, action, description, metadata "
                    "FROM rag_semantic_rules ORDER BY created_at;"
                )
                rows = cur.fetchall()
        return [self._rule_row(row, include_distance=False) for row in rows]

    def update_rule_metadata(self, rule_id: str, patch: Dict[str, Any]) -> bool:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE rag_semantic_rules SET metadata = metadata || %s::jsonb "
                    "WHERE rule_id = %s RETURNING rule_id;",
                    (json.dumps(dict(patch)), rule_id),
                )
                return cur.fetchone() is not None

    def delete_rule(self, rule_id: str) -> bool:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM rag_semantic_rules WHERE rule_id = %s;",
                    (rule_id,),
                )
                return cur.rowcount > 0

    def count_rules(self) -> int:
        with self._connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT count(*) FROM rag_semantic_rules;")
                row = cur.fetchone()
        return int(row[0]) if row else 0

    @staticmethod
    def _rule_row(row: Sequence[Any], *, include_distance: bool) -> Dict[str, Any]:
        metadata = row[4]
        if isinstance(metadata, str):  # some drivers return JSONB as text
            try:
                metadata = json.loads(metadata)
            except json.JSONDecodeError:
                metadata = {}
        result: Dict[str, Any] = {
            "rule_id": row[0],
            "example_text": row[1],
            "action": row[2],
            "description": row[3],
            "metadata": metadata or {},
        }
        if include_distance:
            distance = float(row[5])
            result["distance"] = distance
            result["similarity"] = 1.0 - distance
        return result

    def close(self) -> None:
        if self._pool is not None:
            try:
                self._pool.close()
            except DB_ERRORS as exc:
                logger.error("Error closing the Vector DB connection pool (%s).",
                             type(exc).__name__)
            self._pool = None


# ==========================================================================
# Public client
# ==========================================================================
class VectorDBClient:
    """RAG Vector DB facade over PostgreSQL+pgvector, with an in-memory fallback.

    Parameters
    ----------
    url:
        libpq URL. Defaults to ``VECTORDB_URL``. Unset -> in-memory dev backend.
    dim:
        Vector width. Defaults to ``VECTORDB_DIM`` or ``embeddings.default_dim()``
        and MUST match the embedding model used to produce the vectors.
    backend:
        Inject a backend directly (tests). Overrides ``url``.
    """

    def __init__(
        self,
        url: Optional[str] = None,
        *,
        dim: Optional[int] = None,
        rules_dim: Optional[int] = None,
        backend: Any = None,
    ) -> None:
        self.url = url if url is not None else os.environ.get("VECTORDB_URL")
        resolved_dim = dim or _env_int("VECTORDB_DIM") or embeddings.default_dim()
        self.dim = resolved_dim
        # Independent width for the semantic-rules table (nomic-embed-text = 768).
        self.rules_dim = rules_dim or _env_int("SEMANTIC_RULES_DIM") or _DEFAULT_RULES_DIM

        if backend is not None:
            self._backend = backend
        elif self.url:
            self._backend = _PostgresVectorBackend(self.url, resolved_dim)
        else:
            self._backend = _MemoryVectorBackend(resolved_dim)

    # -- status ------------------------------------------------------------
    @property
    def enabled(self) -> bool:
        """True when backed by a persistent PostgreSQL store (not the dev fallback)."""
        return bool(getattr(self._backend, "persistent", False))

    def ensure_schema(self) -> bool:
        """Create the pgvector extension, tables, and ANN index (idempotent).

        The RAG tables require pgvector. If the ``vector`` extension is not
        installed on the server, this logs a WARNING and returns ``False`` instead
        of raising, so a missing pgvector degrades RAG to "unavailable" rather than
        crashing app startup. Returns ``True`` when the schema is ready.
        """
        try:
            self._backend.ensure_schema()
            return True
        except DB_ERRORS as exc:  # never crash startup on pgvector
            if _is_pgvector_missing_error(exc):
                logger.warning(
                    "Vector DB schema skipped: the pgvector 'vector' extension is "
                    "not available on the server, so the RAG document store is "
                    "DISABLED until it is installed (%s).",
                    type(exc).__name__,
                )
            else:
                logger.error("Vector DB schema initialization failed (%s).", type(exc).__name__)
            return False

    # -- operations --------------------------------------------------------
    def store_document(
        self,
        doc_id: str,
        tokenized_text: str,
        chunks: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        *,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Store a document's TOKENIZED chunks and their embeddings.

        ``chunks[i]`` is stored with ``embeddings[i]``; the two sequences must be
        the same length. Re-storing an existing ``doc_id`` replaces its chunks.

        The caller MUST pass tokenized (PII-free) text: this store is inside the
        sovereign boundary but is designed to hold only ``<PII:TYPE:HASH>`` tokens.
        """
        if not doc_id:
            raise ValueError("doc_id is required.")
        chunks = list(chunks)
        embeddings = [list(vector) for vector in embeddings]
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"chunks ({len(chunks)}) and embeddings ({len(embeddings)}) "
                "must have the same length."
            )
        for vector in embeddings:
            if len(vector) != self.dim:
                raise ValueError(
                    f"embedding width {len(vector)} != configured dim {self.dim}; "
                    "the embedding model and Vector DB schema must agree."
                )
        self._backend.store_document(
            doc_id, tokenized_text, chunks, embeddings, metadata
        )

    def search_similar(
        self, query_embedding: Sequence[float], top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Return up to ``top_k`` nearest tokenized chunks by cosine distance.

        Each result: ``{doc_id, chunk_index, chunk_text, distance, similarity}``.
        Fails soft: on a backend error this logs and returns ``[]`` so a Vector DB
        outage degrades RAG to "no retrieved context" instead of failing the call.
        """
        if top_k <= 0:
            return []
        try:
            return self._backend.search_similar(query_embedding, top_k)
        except DB_ERRORS as exc:  # read path fails soft
            logger.error("Vector DB search_similar failed; returning [] (%s).", type(exc).__name__)
            return []

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Return a stored document (``{doc_id, tokenized_text, metadata, chunks,
        chunk_count}``) or ``None``. Fails soft to ``None`` on a backend error."""
        if not doc_id:
            return None
        try:
            return self._backend.get_document(doc_id)
        except DB_ERRORS as exc:  # read path fails soft
            logger.error("Vector DB get_document failed; returning None (%s).", type(exc).__name__)
            return None

    # -- semantic rules ----------------------------------------------------
    def ensure_rules_schema(self) -> bool:
        """Create the semantic-rules table (``vector(rules_dim)``) + ANN index.

        Separate from :meth:`ensure_schema` so the rules table can be sized to a
        different embedding model (nomic-embed-text = 768) than the RAG chunks.
        Idempotent; a no-op on the in-memory dev backend.

        If the ``vector`` extension is not installed, this logs a WARNING and
        returns ``False`` instead of raising, so semantic matching degrades to
        "disabled" rather than crashing app startup. Returns ``True`` when ready.
        """
        try:
            self._backend.ensure_rules_schema(self.rules_dim)
            return True
        except DB_ERRORS as exc:  # never crash startup on pgvector
            if _is_pgvector_missing_error(exc):
                logger.warning(
                    "Vector DB semantic-rules schema skipped: the pgvector 'vector' "
                    "extension is not available on the server, so semantic PII "
                    "matching is DISABLED until it is installed (%s).",
                    type(exc).__name__,
                )
            else:
                logger.error("Vector DB semantic-rules schema init failed (%s).",
                             type(exc).__name__)
            return False

    def store_rule(
        self,
        rule_id: str,
        embedding: Sequence[float],
        *,
        example_text: str,
        action: str,
        description: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Upsert a semantic rule (its example's embedding + action/description).

        The embedding width MUST equal ``rules_dim`` (the rules table's fixed
        pgvector column width). Re-storing an existing ``rule_id`` replaces it.
        """
        if not rule_id:
            raise ValueError("rule_id is required.")
        vector = [float(x) for x in embedding]
        if len(vector) != self.rules_dim:
            raise ValueError(
                f"rule embedding width {len(vector)} != configured rules_dim "
                f"{self.rules_dim}; the embedding model and rules table must agree."
            )
        self._backend.store_rule(
            rule_id, vector, example_text, action, description, metadata
        )

    def search_rules(
        self, query_embedding: Sequence[float], top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Return up to ``top_k`` nearest rules by cosine distance.

        Each result: ``{rule_id, example_text, action, description, metadata,
        distance, similarity}``. Fails soft to ``[]`` on a backend error so a
        Vector DB outage degrades semantic matching to "no match" rather than
        failing the request.
        """
        if top_k <= 0:
            return []
        try:
            return self._backend.search_rules(query_embedding, top_k)
        except DB_ERRORS as exc:  # read path fails soft
            logger.error("Vector DB search_rules failed; returning [] (%s).", type(exc).__name__)
            return []

    def list_rules(self) -> List[Dict[str, Any]]:
        """Return all stored semantic rules (no embeddings). Fails soft to ``[]``."""
        try:
            return self._backend.list_rules()
        except DB_ERRORS as exc:  # read path fails soft
            logger.error("Vector DB list_rules failed; returning [] (%s).", type(exc).__name__)
            return []

    def update_rule_metadata(self, rule_id: str, patch: Dict[str, Any]) -> bool:
        """Merge ``patch`` into a rule's metadata (``enabled``, ``entity_type``).

        ``True`` if the rule exists. Fails soft to ``False``. A rule whose metadata
        holds ``"enabled": false`` is skipped by :meth:`search_rules`.
        """
        if not rule_id:
            return False
        try:
            return bool(self._backend.update_rule_metadata(rule_id, dict(patch)))
        except DB_ERRORS as exc:  # admin write reports "not found"
            logger.error("Vector DB update_rule_metadata failed; returning False (%s).",
                         type(exc).__name__)
            return False

    def delete_rule(self, rule_id: str) -> bool:
        """Delete a rule by id; ``True`` if a row was removed. Fails soft to ``False``."""
        if not rule_id:
            return False
        try:
            return self._backend.delete_rule(rule_id)
        except DB_ERRORS as exc:  # read path fails soft
            logger.error("Vector DB delete_rule failed; returning False (%s).", type(exc).__name__)
            return False

    def count_rules(self) -> int:
        """Return the number of stored semantic rules. Fails soft to ``0``."""
        try:
            return self._backend.count_rules()
        except DB_ERRORS as exc:  # read path fails soft
            logger.error("Vector DB count_rules failed; returning 0 (%s).", type(exc).__name__)
            return 0

    def close(self) -> None:
        """Release backend resources (connection pool), if any."""
        close = getattr(self._backend, "close", None)
        if callable(close):
            close()


def _env_int(name: str) -> Optional[int]:
    raw = os.environ.get(name)
    if not raw:
        return None
    try:
        value = int(raw)
        return value if value > 0 else None
    except ValueError:
        logger.warning("%s=%r is not a positive int; ignoring.", name, raw)
        return None
