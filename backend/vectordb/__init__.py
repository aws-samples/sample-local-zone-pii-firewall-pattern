# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""RAG Vector DB (PostgreSQL + pgvector) for the PII Firewall.

Stores TOKENIZED (PII-free) document chunks and their embeddings on the existing
Vault host's PostgreSQL and does cosine similarity retrieval for RAG. See
``vectordb/client.py`` for the store/search API and ``vectordb/embeddings.py`` for
embedding generation (default: sentence-transformers all-MiniLM-L6-v2, CPU).
"""

from .client import VectorDBClient
from .embeddings import (
    Embedder,
    chunk_text,
    default_dim,
    embed_text,
    embed_texts,
    get_default_embedder,
)

__all__ = [
    "VectorDBClient",
    "Embedder",
    "embed_text",
    "embed_texts",
    "chunk_text",
    "default_dim",
    "get_default_embedder",
]
