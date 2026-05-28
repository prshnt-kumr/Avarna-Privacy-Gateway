-- ═══════════════════════════════════════════════════════════════
-- Privacy Gateway — Metadata Store Schema  v0.6.0
-- ═══════════════════════════════════════════════════════════════
-- Stores:
--   1. Parent chunks (full record content for hierarchical retrieval)
--   2. Chunk metadata (record_id, section_type, entity_hints, linkage)
--   3. Identity graph clusters (cross-session persistence)
--   4. Ingestion audit log
-- ═══════════════════════════════════════════════════════════════

-- ─── 1. Parent Chunks ────────────────────────────────────────
-- Full-text parent records. Leaf chunks in vector DB reference
-- these by parent_id for context expansion during RAG retrieval.

CREATE TABLE IF NOT EXISTS parent_chunks (
    parent_id       TEXT PRIMARY KEY,
    doc_id          TEXT NOT NULL,
    source          TEXT NOT NULL,         -- original filename
    content         TEXT NOT NULL,         -- full parent record text
    record_id       TEXT,                  -- e.g. "NW-008"
    char_count      INTEGER DEFAULT 0,
    children_count  INTEGER DEFAULT 0,     -- how many leaf chunks reference this
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_parent_doc ON parent_chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_parent_record ON parent_chunks(record_id);

-- ─── 2. Chunk Metadata ──────────────────────────────────────
-- Rich metadata for every leaf chunk stored in the vector DB.
-- Enables filtering, linkage, and audit without querying vector DB.

CREATE TABLE IF NOT EXISTS chunk_metadata (
    chunk_id        TEXT PRIMARY KEY,      -- matches vector DB id
    doc_id          TEXT NOT NULL,
    parent_id       TEXT REFERENCES parent_chunks(parent_id) ON DELETE SET NULL,
    source          TEXT NOT NULL,
    chunk_index     INTEGER NOT NULL,
    record_id       TEXT,
    section_type    TEXT,
    page            INTEGER DEFAULT 0,
    char_count      INTEGER DEFAULT 0,
    entity_hints    TEXT[],                -- array of detected entity hints
    is_leaf         BOOLEAN DEFAULT TRUE,
    content_preview TEXT,                  -- first 200 chars
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_chunk_doc ON chunk_metadata(doc_id);
CREATE INDEX IF NOT EXISTS idx_chunk_parent ON chunk_metadata(parent_id);
CREATE INDEX IF NOT EXISTS idx_chunk_record ON chunk_metadata(record_id);

-- ─── 3. Identity Graph ──────────────────────────────────────
-- Persists identity clusters across sessions. Each cluster
-- has an anchor (PERSON token) and linked attribute tokens.

CREATE TABLE IF NOT EXISTS identity_clusters (
    cluster_id      SERIAL PRIMARY KEY,
    session_id      TEXT NOT NULL,
    anchor_token    TEXT NOT NULL,         -- e.g. "[PERSON_1]"
    anchor_value    TEXT NOT NULL,         -- e.g. "David L. Kim" (encrypted at app layer)
    anchor_category TEXT DEFAULT 'PERSON',
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_cluster_session ON identity_clusters(session_id);
CREATE INDEX IF NOT EXISTS idx_cluster_anchor ON identity_clusters(anchor_token);

CREATE TABLE IF NOT EXISTS identity_attributes (
    attribute_id    SERIAL PRIMARY KEY,
    cluster_id      INTEGER REFERENCES identity_clusters(cluster_id) ON DELETE CASCADE,
    token           TEXT NOT NULL,         -- e.g. "[EMAIL_1]"
    category        TEXT NOT NULL,         -- e.g. "EMAIL"
    created_at      TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_attr_cluster ON identity_attributes(cluster_id);

-- ─── 4. Ingestion Audit Log ─────────────────────────────────
-- Tracks every document ingestion for compliance and debugging.

CREATE TABLE IF NOT EXISTS ingestion_log (
    log_id          SERIAL PRIMARY KEY,
    doc_id          TEXT NOT NULL,
    source          TEXT NOT NULL,
    format          TEXT,
    char_count      INTEGER DEFAULT 0,
    chunk_count     INTEGER DEFAULT 0,
    parent_count    INTEGER DEFAULT 0,
    detected_strategy TEXT,
    embedding_provider TEXT,
    vector_db_provider TEXT,
    status          TEXT DEFAULT 'success',  -- success, partial, failed
    errors          TEXT[],
    ingested_at     TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_log_doc ON ingestion_log(doc_id);
CREATE INDEX IF NOT EXISTS idx_log_time ON ingestion_log(ingested_at);

-- ─── 5. Entity Audit Log ────────────────────────────────────
-- Per-entity audit trail for every PII detection across the pipeline.
-- Tracks detect → classify → mask → LLM → unmask for each entity.

CREATE TABLE IF NOT EXISTS entity_audit_log (
    audit_id        BIGSERIAL PRIMARY KEY,
    request_id      TEXT NOT NULL,           -- links to a single proxy request
    chain_id        TEXT,                    -- links to agent chain (multi-step)
    session_id      TEXT NOT NULL,
    timestamp       TIMESTAMPTZ DEFAULT NOW(),

    -- Entity Detection
    entity_type     TEXT NOT NULL,           -- PERSON, EMAIL, SSN, etc.
    original_value  TEXT NOT NULL,           -- raw PII (encrypted at app layer for prod)
    mask_token      TEXT NOT NULL,           -- [PERSON_1], [EMAIL_2], etc.
    confidence      FLOAT DEFAULT 1.0,      -- detection confidence 0.0–1.0
    char_start      INT DEFAULT 0,
    char_end        INT DEFAULT 0,
    sensitivity     TEXT DEFAULT 'HIGH',     -- CRITICAL / HIGH / MEDIUM / LOW

    -- Classification
    classifier_is_pii   BOOLEAN,            -- context classifier decision
    classifier_method   TEXT,               -- rules / llm / fallback / skipped
    classifier_reason   TEXT,

    -- Policy
    policy_id       TEXT,                   -- which policy was applied
    policy_name     TEXT,
    policy_action   TEXT DEFAULT 'MASK',    -- MASK / BLOCK / ALLOW / PASSTHROUGH

    -- Round-Trip Tracking
    masked_in_request   BOOLEAN DEFAULT TRUE,  -- was token in the LLM request?
    present_in_response BOOLEAN,               -- did LLM return this token?
    unmasked_in_response BOOLEAN,              -- was it restored in final response?
    round_trip_success  BOOLEAN,               -- full cycle worked correctly?

    -- Performance
    detection_ms    FLOAT DEFAULT 0,
    masking_ms      FLOAT DEFAULT 0,
    unmask_ms       FLOAT DEFAULT 0,
    total_latency_ms FLOAT DEFAULT 0,

    -- LLM Context
    agent_label     TEXT DEFAULT '',
    provider        TEXT DEFAULT '',
    model           TEXT DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_audit_request ON entity_audit_log(request_id);
CREATE INDEX IF NOT EXISTS idx_audit_session ON entity_audit_log(session_id);
CREATE INDEX IF NOT EXISTS idx_audit_chain ON entity_audit_log(chain_id);
CREATE INDEX IF NOT EXISTS idx_audit_time ON entity_audit_log(timestamp);
CREATE INDEX IF NOT EXISTS idx_audit_entity_type ON entity_audit_log(entity_type);
CREATE INDEX IF NOT EXISTS idx_audit_policy ON entity_audit_log(policy_name);
CREATE INDEX IF NOT EXISTS idx_audit_round_trip ON entity_audit_log(round_trip_success);

-- ─── 6. Evaluation Runs ─────────────────────────────────────
-- Tracks batch evaluation runs (triggered from dashboard or API).

CREATE TABLE IF NOT EXISTS evaluation_runs (
    run_id          TEXT PRIMARY KEY,
    timestamp       TIMESTAMPTZ DEFAULT NOW(),
    status          TEXT DEFAULT 'running',    -- running / completed / failed
    total_scenarios INT DEFAULT 0,
    passed          INT DEFAULT 0,
    failed          INT DEFAULT 0,
    total_entities  INT DEFAULT 0,
    entities_masked INT DEFAULT 0,
    entities_unmasked INT DEFAULT 0,
    round_trip_success_rate FLOAT DEFAULT 0,
    detection_accuracy FLOAT DEFAULT 0,
    avg_latency_ms  FLOAT DEFAULT 0,
    duration_seconds FLOAT DEFAULT 0,
    report_json     TEXT,                      -- full JSON report
    triggered_by    TEXT DEFAULT 'api'         -- api / dashboard / schedule
);
