-- PII Firewall — chat session / conversation-history schema (PostgreSQL).
--
-- This file is provided for operators who provision the database manually (e.g.
-- during db-tier setup on the Vault host). It is OPTIONAL: the backend also
-- creates these tables idempotently at startup via
-- ``SessionStore.ensure_schema()`` (see backend/sessionsdb/models.py, which is
-- the authoritative source — keep the two in sync).
--
-- Sovereignty note: everything sent to Bedrock is tokenized, and messages.content
-- stores that same tokenized text, so this store never becomes a second copy of
-- raw PII. Raw values live only in token_mappings (the session-scoped "vault",
-- deleted with the session), which in production is HashiCorp Vault.
--
-- gen_random_uuid() is built into PostgreSQL 13+ core (no pgcrypto needed); the
-- backend also generates the UUID in Python and inserts it explicitly, so this
-- default is a convenience for manual INSERTs only.

CREATE TABLE IF NOT EXISTS sessions (
    id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id    TEXT NOT NULL,        -- Cognito user id (the 'sub' claim)
    title      TEXT,                 -- tokenized first-message preview (re-hydrated for display)
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS sessions_user_updated_idx
    ON sessions (user_id, updated_at DESC);

CREATE TABLE IF NOT EXISTS messages (
    id           BIGSERIAL PRIMARY KEY,
    session_id   UUID NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role         TEXT NOT NULL,      -- 'user' or 'assistant'
    content      TEXT NOT NULL,      -- PII-free (tokenized/masked) turn text
    pii_detected JSONB NOT NULL DEFAULT '[]'::jsonb,  -- PII-SAFE summary (type/action/offsets)
    action_taken TEXT,              -- Layer 1 outcome summary (e.g. 'TOKENIZE', 'BLOCK')
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    blocked_layer  TEXT,            -- blocked user turn only: 'L1' | 'L2' | 'L3'
    blocked_reason TEXT,            -- short PII-free reason (never a matched value)
    blocked_types  JSONB NOT NULL DEFAULT '[]'::jsonb  -- entity types the blocking layer named
);

-- Upgrade a database created before the blocked_* columns (no-op afterwards).
ALTER TABLE messages ADD COLUMN IF NOT EXISTS blocked_layer TEXT;
ALTER TABLE messages ADD COLUMN IF NOT EXISTS blocked_reason TEXT;
ALTER TABLE messages ADD COLUMN IF NOT EXISTS blocked_types JSONB NOT NULL DEFAULT '[]'::jsonb;

CREATE INDEX IF NOT EXISTS messages_session_idx ON messages (session_id, id);
