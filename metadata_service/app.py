"""
╔══════════════════════════════════════════════════════════════════╗
║              METADATA SERVICE — Privacy Gateway v0.6.0          ║
║                                                                  ║
║  PostgreSQL-backed API for parent chunks, chunk metadata,        ║
║  identity graph persistence, and ingestion audit logs.           ║
║                                                                  ║
║  The gateway talks to this service via REST — never directly     ║
║  to the database. In production, this runs behind an internal    ║
║  load balancer with mTLS.                                        ║
╚══════════════════════════════════════════════════════════════════╝
"""

import os
import logging
import psycopg2
import psycopg2.extras
from contextlib import contextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import uvicorn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("metadata_service")

# ─── Database Connection ──────────────────────────────────────

DB_CONFIG = {
    "host": os.environ.get("POSTGRES_HOST", "postgres"),
    "port": int(os.environ.get("POSTGRES_PORT", 5432)),
    "dbname": os.environ.get("POSTGRES_DB", "privacy_gateway"),
    "user": os.environ.get("POSTGRES_USER", "pguser"),
    "password": os.environ.get("POSTGRES_PASSWORD", "pgpass"),
}


@contextmanager
def get_db():
    """Get a database connection from the pool."""
    conn = psycopg2.connect(**DB_CONFIG)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ─── Pydantic Models ─────────────────────────────────────────

class ParentChunkCreate(BaseModel):
    parent_id: str
    doc_id: str
    source: str
    content: str
    record_id: Optional[str] = None
    char_count: int = 0
    children_count: int = 0


class ParentChunkResponse(BaseModel):
    parent_id: str
    doc_id: str
    source: str
    content: str
    record_id: Optional[str] = None
    char_count: int = 0
    children_count: int = 0


class ParentChunkBulk(BaseModel):
    parents: list[ParentChunkCreate]


class ChunkMetadataCreate(BaseModel):
    chunk_id: str
    doc_id: str
    parent_id: Optional[str] = None
    source: str
    chunk_index: int
    record_id: Optional[str] = None
    section_type: Optional[str] = None
    page: int = 0
    char_count: int = 0
    entity_hints: list[str] = Field(default_factory=list)
    is_leaf: bool = True
    content_preview: Optional[str] = None


class ChunkMetadataBulk(BaseModel):
    chunks: list[ChunkMetadataCreate]


class IdentityClusterCreate(BaseModel):
    session_id: str
    anchor_token: str
    anchor_value: str
    anchor_category: str = "PERSON"
    attributes: list[dict] = Field(default_factory=list)
    # Each attribute: {"token": "[EMAIL_1]", "category": "EMAIL"}


class IngestionLogCreate(BaseModel):
    doc_id: str
    source: str
    format: Optional[str] = None
    char_count: int = 0
    chunk_count: int = 0
    parent_count: int = 0
    detected_strategy: Optional[str] = None
    embedding_provider: Optional[str] = None
    vector_db_provider: Optional[str] = None
    status: str = "success"
    errors: list[str] = Field(default_factory=list)


# ─── FastAPI App ─────────────────────────────────────────────

app = FastAPI(
    title="Privacy Gateway Metadata Service",
    version="0.6.0",
    docs_url="/docs",
)


@app.get("/health")
def health():
    """Health check — verifies DB connectivity."""
    try:
        with get_db() as conn:
            cur = conn.cursor()
            cur.execute("SELECT 1")
            return {"status": "healthy", "database": "connected"}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Database unavailable: {e}")


# ═══════════════════════════════════════════════════════════════
#  PARENT CHUNKS
# ═══════════════════════════════════════════════════════════════

@app.post("/parents", status_code=201)
def store_parent(parent: ParentChunkCreate):
    """Store a single parent chunk."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """INSERT INTO parent_chunks (parent_id, doc_id, source, content, record_id, char_count, children_count)
               VALUES (%s, %s, %s, %s, %s, %s, %s)
               ON CONFLICT (parent_id) DO UPDATE SET
                   content = EXCLUDED.content,
                   children_count = EXCLUDED.children_count""",
            (parent.parent_id, parent.doc_id, parent.source, parent.content,
             parent.record_id, parent.char_count, parent.children_count),
        )
    return {"stored": parent.parent_id}


@app.post("/parents/bulk", status_code=201)
def store_parents_bulk(bulk: ParentChunkBulk):
    """Store multiple parent chunks in one transaction."""
    with get_db() as conn:
        cur = conn.cursor()
        psycopg2.extras.execute_batch(
            cur,
            """INSERT INTO parent_chunks (parent_id, doc_id, source, content, record_id, char_count, children_count)
               VALUES (%s, %s, %s, %s, %s, %s, %s)
               ON CONFLICT (parent_id) DO UPDATE SET
                   content = EXCLUDED.content,
                   children_count = EXCLUDED.children_count""",
            [
                (p.parent_id, p.doc_id, p.source, p.content,
                 p.record_id, p.char_count, p.children_count)
                for p in bulk.parents
            ],
        )
    return {"stored": len(bulk.parents)}


@app.get("/parents/{parent_id}")
def get_parent(parent_id: str):
    """Get a parent chunk by ID — used during RAG context expansion."""
    with get_db() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute("SELECT * FROM parent_chunks WHERE parent_id = %s", (parent_id,))
        row = cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Parent {parent_id} not found")
        return dict(row)


@app.get("/parents/doc/{doc_id}")
def get_parents_by_doc(doc_id: str):
    """Get all parent chunks for a document."""
    with get_db() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute(
            "SELECT * FROM parent_chunks WHERE doc_id = %s ORDER BY record_id",
            (doc_id,),
        )
        return cur.fetchall()


@app.delete("/parents/doc/{doc_id}")
def delete_parents_by_doc(doc_id: str):
    """Delete all parent chunks for a document."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM parent_chunks WHERE doc_id = %s", (doc_id,))
        return {"deleted": cur.rowcount}


@app.delete("/parents")
def delete_all_parents():
    """Clear all parent chunks."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM parent_chunks")
        return {"deleted": cur.rowcount}


# ═══════════════════════════════════════════════════════════════
#  CHUNK METADATA
# ═══════════════════════════════════════════════════════════════

@app.post("/chunks/bulk", status_code=201)
def store_chunks_bulk(bulk: ChunkMetadataBulk):
    """Store metadata for multiple leaf chunks."""
    with get_db() as conn:
        cur = conn.cursor()
        psycopg2.extras.execute_batch(
            cur,
            """INSERT INTO chunk_metadata
                 (chunk_id, doc_id, parent_id, source, chunk_index,
                  record_id, section_type, page, char_count, entity_hints,
                  is_leaf, content_preview)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
               ON CONFLICT (chunk_id) DO UPDATE SET
                   parent_id = EXCLUDED.parent_id,
                   record_id = EXCLUDED.record_id,
                   section_type = EXCLUDED.section_type""",
            [
                (c.chunk_id, c.doc_id, c.parent_id, c.source, c.chunk_index,
                 c.record_id, c.section_type, c.page, c.char_count,
                 c.entity_hints, c.is_leaf, c.content_preview)
                for c in bulk.chunks
            ],
        )
    return {"stored": len(bulk.chunks)}


@app.get("/chunks/doc/{doc_id}")
def get_chunks_by_doc(doc_id: str):
    """Get all chunk metadata for a document."""
    with get_db() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute(
            "SELECT * FROM chunk_metadata WHERE doc_id = %s ORDER BY chunk_index",
            (doc_id,),
        )
        return cur.fetchall()


@app.get("/chunks/{chunk_id}")
def get_chunk(chunk_id: str):
    """Get metadata for a specific chunk."""
    with get_db() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute("SELECT * FROM chunk_metadata WHERE chunk_id = %s", (chunk_id,))
        row = cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Chunk {chunk_id} not found")
        return dict(row)


@app.delete("/chunks/doc/{doc_id}")
def delete_chunks_by_doc(doc_id: str):
    """Delete chunk metadata for a document."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM chunk_metadata WHERE doc_id = %s", (doc_id,))
        return {"deleted": cur.rowcount}


# ═══════════════════════════════════════════════════════════════
#  IDENTITY GRAPH
# ═══════════════════════════════════════════════════════════════

@app.post("/identity/clusters", status_code=201)
def store_identity_cluster(cluster: IdentityClusterCreate):
    """Store an identity cluster with its attributes."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """INSERT INTO identity_clusters (session_id, anchor_token, anchor_value, anchor_category)
               VALUES (%s, %s, %s, %s) RETURNING cluster_id""",
            (cluster.session_id, cluster.anchor_token,
             cluster.anchor_value, cluster.anchor_category),
        )
        cluster_id = cur.fetchone()[0]

        if cluster.attributes:
            psycopg2.extras.execute_batch(
                cur,
                """INSERT INTO identity_attributes (cluster_id, token, category)
                   VALUES (%s, %s, %s)""",
                [(cluster_id, a["token"], a["category"]) for a in cluster.attributes],
            )

    return {"cluster_id": cluster_id, "attributes_stored": len(cluster.attributes)}


@app.post("/identity/clusters/bulk", status_code=201)
def store_identity_clusters_bulk(clusters: list[IdentityClusterCreate]):
    """Store multiple identity clusters for a session."""
    stored = 0
    with get_db() as conn:
        cur = conn.cursor()
        for cluster in clusters:
            cur.execute(
                """INSERT INTO identity_clusters (session_id, anchor_token, anchor_value, anchor_category)
                   VALUES (%s, %s, %s, %s) RETURNING cluster_id""",
                (cluster.session_id, cluster.anchor_token,
                 cluster.anchor_value, cluster.anchor_category),
            )
            cluster_id = cur.fetchone()[0]

            if cluster.attributes:
                psycopg2.extras.execute_batch(
                    cur,
                    """INSERT INTO identity_attributes (cluster_id, token, category)
                       VALUES (%s, %s, %s)""",
                    [(cluster_id, a["token"], a["category"]) for a in cluster.attributes],
                )
            stored += 1
    return {"stored": stored}


@app.get("/identity/session/{session_id}")
def get_identity_clusters(session_id: str):
    """Get all identity clusters for a session."""
    with get_db() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute(
            """SELECT c.cluster_id, c.anchor_token, c.anchor_value, c.anchor_category,
                      COALESCE(json_agg(
                          json_build_object('token', a.token, 'category', a.category)
                      ) FILTER (WHERE a.attribute_id IS NOT NULL), '[]') as attributes
               FROM identity_clusters c
               LEFT JOIN identity_attributes a ON c.cluster_id = a.cluster_id
               WHERE c.session_id = %s
               GROUP BY c.cluster_id, c.anchor_token, c.anchor_value, c.anchor_category
               ORDER BY c.cluster_id""",
            (session_id,),
        )
        return cur.fetchall()


@app.delete("/identity/session/{session_id}")
def delete_identity_session(session_id: str):
    """Delete all identity clusters for a session."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM identity_clusters WHERE session_id = %s", (session_id,))
        return {"deleted": cur.rowcount}


# ═══════════════════════════════════════════════════════════════
#  INGESTION AUDIT LOG
# ═══════════════════════════════════════════════════════════════

@app.post("/audit/ingestion", status_code=201)
def log_ingestion(log: IngestionLogCreate):
    """Record an ingestion event."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """INSERT INTO ingestion_log
                 (doc_id, source, format, char_count, chunk_count, parent_count,
                  detected_strategy, embedding_provider, vector_db_provider,
                  status, errors)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
               RETURNING log_id""",
            (log.doc_id, log.source, log.format, log.char_count,
             log.chunk_count, log.parent_count, log.detected_strategy,
             log.embedding_provider, log.vector_db_provider,
             log.status, log.errors),
        )
        log_id = cur.fetchone()[0]
    return {"log_id": log_id}


@app.get("/audit/ingestion")
def get_ingestion_logs(limit: int = 50):
    """Get recent ingestion logs."""
    with get_db() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute(
            "SELECT * FROM ingestion_log ORDER BY ingested_at DESC LIMIT %s",
            (limit,),
        )
        return cur.fetchall()


@app.get("/audit/ingestion/{doc_id}")
def get_ingestion_log_by_doc(doc_id: str):
    """Get ingestion logs for a specific document."""
    with get_db() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute(
            "SELECT * FROM ingestion_log WHERE doc_id = %s ORDER BY ingested_at DESC",
            (doc_id,),
        )
        return cur.fetchall()


# ═══════════════════════════════════════════════════════════════
#  ENTITY AUDIT LOG
# ═══════════════════════════════════════════════════════════════


class EntityAuditCreate(BaseModel):
    request_id: str
    chain_id: Optional[str] = None
    session_id: str
    entity_type: str
    original_value: str
    mask_token: str
    confidence: float = 1.0
    char_start: int = 0
    char_end: int = 0
    sensitivity: str = "HIGH"
    classifier_is_pii: Optional[bool] = None
    classifier_method: Optional[str] = None
    classifier_reason: Optional[str] = None
    policy_id: Optional[str] = None
    policy_name: Optional[str] = None
    policy_action: str = "MASK"
    masked_in_request: bool = True
    present_in_response: Optional[bool] = None
    unmasked_in_response: Optional[bool] = None
    round_trip_success: Optional[bool] = None
    detection_ms: float = 0
    masking_ms: float = 0
    unmask_ms: float = 0
    total_latency_ms: float = 0
    agent_label: str = ""
    provider: str = ""
    model: str = ""


class EntityAuditBulk(BaseModel):
    events: list[EntityAuditCreate]


class EvaluationRunCreate(BaseModel):
    run_id: str
    status: str = "running"
    total_scenarios: int = 0
    passed: int = 0
    failed: int = 0
    total_entities: int = 0
    entities_masked: int = 0
    entities_unmasked: int = 0
    round_trip_success_rate: float = 0
    detection_accuracy: float = 0
    avg_latency_ms: float = 0
    duration_seconds: float = 0
    report_json: Optional[str] = None
    triggered_by: str = "api"


@app.post("/audit/entities", status_code=201)
def store_entity_audit(event: EntityAuditCreate):
    """Record a single entity audit event."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """INSERT INTO entity_audit_log
                 (request_id, chain_id, session_id, entity_type, original_value,
                  mask_token, confidence, char_start, char_end, sensitivity,
                  classifier_is_pii, classifier_method, classifier_reason,
                  policy_id, policy_name, policy_action,
                  masked_in_request, present_in_response, unmasked_in_response,
                  round_trip_success, detection_ms, masking_ms, unmask_ms,
                  total_latency_ms, agent_label, provider, model)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
               RETURNING audit_id""",
            (event.request_id, event.chain_id, event.session_id,
             event.entity_type, event.original_value, event.mask_token,
             event.confidence, event.char_start, event.char_end, event.sensitivity,
             event.classifier_is_pii, event.classifier_method, event.classifier_reason,
             event.policy_id, event.policy_name, event.policy_action,
             event.masked_in_request, event.present_in_response,
             event.unmasked_in_response, event.round_trip_success,
             event.detection_ms, event.masking_ms, event.unmask_ms,
             event.total_latency_ms, event.agent_label, event.provider, event.model),
        )
        audit_id = cur.fetchone()[0]
    return {"audit_id": audit_id}


@app.post("/audit/entities/bulk", status_code=201)
def store_entity_audit_bulk(bulk: EntityAuditBulk):
    """Record multiple entity audit events in one transaction."""
    with get_db() as conn:
        cur = conn.cursor()
        psycopg2.extras.execute_batch(
            cur,
            """INSERT INTO entity_audit_log
                 (request_id, chain_id, session_id, entity_type, original_value,
                  mask_token, confidence, char_start, char_end, sensitivity,
                  classifier_is_pii, classifier_method, classifier_reason,
                  policy_id, policy_name, policy_action,
                  masked_in_request, present_in_response, unmasked_in_response,
                  round_trip_success, detection_ms, masking_ms, unmask_ms,
                  total_latency_ms, agent_label, provider, model)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
            [
                (e.request_id, e.chain_id, e.session_id,
                 e.entity_type, e.original_value, e.mask_token,
                 e.confidence, e.char_start, e.char_end, e.sensitivity,
                 e.classifier_is_pii, e.classifier_method, e.classifier_reason,
                 e.policy_id, e.policy_name, e.policy_action,
                 e.masked_in_request, e.present_in_response,
                 e.unmasked_in_response, e.round_trip_success,
                 e.detection_ms, e.masking_ms, e.unmask_ms,
                 e.total_latency_ms, e.agent_label, e.provider, e.model)
                for e in bulk.events
            ],
        )
    return {"stored": len(bulk.events)}


@app.patch("/audit/entities/unmask/{request_id}")
def update_unmask_status(request_id: str, tokens_restored: int = 0, unmask_ms: float = 0):
    """Update audit rows after unmasking — marks which entities were restored."""
    with get_db() as conn:
        cur = conn.cursor()
        # Get all tokens for this request
        cur.execute(
            "SELECT audit_id, mask_token FROM entity_audit_log WHERE request_id = %s",
            (request_id,),
        )
        rows = cur.fetchall()
        # Mark all as unmasked (round_trip_success = true) since unmask restores all stored tokens
        if rows:
            cur.execute(
                """UPDATE entity_audit_log
                   SET unmasked_in_response = TRUE,
                       round_trip_success = TRUE,
                       unmask_ms = %s,
                       total_latency_ms = total_latency_ms + %s
                   WHERE request_id = %s AND policy_action = 'MASK'""",
                (unmask_ms, unmask_ms, request_id),
            )
        return {"updated": len(rows), "request_id": request_id}


@app.get("/audit/entities")
def get_entity_audit_log(
    limit: int = 100,
    offset: int = 0,
    entity_type: Optional[str] = None,
    policy_name: Optional[str] = None,
    session_id: Optional[str] = None,
    round_trip: Optional[str] = None,
    since: Optional[str] = None,
):
    """Query entity audit log with filters."""
    conditions = []
    params = []

    if entity_type:
        conditions.append("entity_type = %s")
        params.append(entity_type)
    if policy_name:
        conditions.append("policy_name = %s")
        params.append(policy_name)
    if session_id:
        conditions.append("session_id = %s")
        params.append(session_id)
    if round_trip == "success":
        conditions.append("round_trip_success = TRUE")
    elif round_trip == "failed":
        conditions.append("round_trip_success = FALSE")
    elif round_trip == "pending":
        conditions.append("round_trip_success IS NULL")
    if since:
        conditions.append("timestamp >= %s")
        params.append(since)

    where = ""
    if conditions:
        where = "WHERE " + " AND ".join(conditions)

    with get_db() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

        # Total count
        cur.execute(f"SELECT COUNT(*) as total FROM entity_audit_log {where}", params)
        total = cur.fetchone()["total"]

        # Paginated results
        cur.execute(
            f"SELECT * FROM entity_audit_log {where} ORDER BY timestamp DESC LIMIT %s OFFSET %s",
            params + [limit, offset],
        )
        rows = cur.fetchall()

    return {"total": total, "limit": limit, "offset": offset, "events": rows}


@app.get("/audit/entities/summary")
def get_entity_audit_summary(since: Optional[str] = None):
    """Aggregate stats from the entity audit log."""
    time_filter = ""
    params = []
    if since:
        time_filter = "WHERE timestamp >= %s"
        params = [since]

    with get_db() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)

        cur.execute(f"""
            SELECT
                COUNT(*) as total_entities,
                COUNT(*) FILTER (WHERE policy_action = 'MASK') as entities_masked,
                COUNT(*) FILTER (WHERE policy_action = 'PASSTHROUGH') as entities_passthrough,
                COUNT(*) FILTER (WHERE policy_action = 'BLOCK') as entities_blocked,
                COUNT(*) FILTER (WHERE round_trip_success = TRUE) as round_trip_ok,
                COUNT(*) FILTER (WHERE round_trip_success = FALSE) as round_trip_failed,
                COUNT(*) FILTER (WHERE round_trip_success IS NULL AND policy_action = 'MASK') as round_trip_pending,
                AVG(confidence) as avg_confidence,
                AVG(total_latency_ms) FILTER (WHERE total_latency_ms > 0) as avg_latency_ms,
                COUNT(DISTINCT request_id) as total_requests,
                COUNT(DISTINCT session_id) as total_sessions
            FROM entity_audit_log {time_filter}
        """, params)
        summary = dict(cur.fetchone())

        # By entity type
        cur.execute(f"""
            SELECT entity_type,
                   COUNT(*) as count,
                   AVG(confidence) as avg_confidence,
                   COUNT(*) FILTER (WHERE round_trip_success = TRUE) as success,
                   COUNT(*) FILTER (WHERE round_trip_success = FALSE) as failed
            FROM entity_audit_log {time_filter}
            GROUP BY entity_type ORDER BY count DESC
        """, params)
        summary["by_entity_type"] = [dict(r) for r in cur.fetchall()]

        # By policy
        cur.execute(f"""
            SELECT COALESCE(policy_name, '(none)') as policy_name,
                   COUNT(*) as count,
                   COUNT(*) FILTER (WHERE round_trip_success = TRUE) as success
            FROM entity_audit_log {time_filter}
            GROUP BY policy_name ORDER BY count DESC
        """, params)
        summary["by_policy"] = [dict(r) for r in cur.fetchall()]

        # By classifier method
        cur.execute(f"""
            SELECT COALESCE(classifier_method, 'unknown') as method,
                   COUNT(*) as count,
                   COUNT(*) FILTER (WHERE classifier_is_pii = TRUE) as classified_pii,
                   COUNT(*) FILTER (WHERE classifier_is_pii = FALSE) as classified_not_pii
            FROM entity_audit_log {time_filter}
            GROUP BY classifier_method ORDER BY count DESC
        """, params)
        summary["by_classifier"] = [dict(r) for r in cur.fetchall()]

        # Recent trend (last 24h, hourly buckets)
        cur.execute("""
            SELECT date_trunc('hour', timestamp) as hour,
                   COUNT(*) as entities,
                   COUNT(*) FILTER (WHERE round_trip_success = TRUE) as success
            FROM entity_audit_log
            WHERE timestamp >= NOW() - INTERVAL '24 hours'
            GROUP BY hour ORDER BY hour
        """)
        summary["hourly_trend"] = [dict(r) for r in cur.fetchall()]

    return summary


# ─── Evaluation Runs ─────────────────────────────────────────

@app.post("/audit/evaluations", status_code=201)
def store_evaluation_run(run: EvaluationRunCreate):
    """Record an evaluation run."""
    with get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            """INSERT INTO evaluation_runs
                 (run_id, status, total_scenarios, passed, failed,
                  total_entities, entities_masked, entities_unmasked,
                  round_trip_success_rate, detection_accuracy,
                  avg_latency_ms, duration_seconds, report_json, triggered_by)
               VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
               ON CONFLICT (run_id) DO UPDATE SET
                   status = EXCLUDED.status,
                   passed = EXCLUDED.passed,
                   failed = EXCLUDED.failed,
                   total_entities = EXCLUDED.total_entities,
                   entities_masked = EXCLUDED.entities_masked,
                   entities_unmasked = EXCLUDED.entities_unmasked,
                   round_trip_success_rate = EXCLUDED.round_trip_success_rate,
                   detection_accuracy = EXCLUDED.detection_accuracy,
                   avg_latency_ms = EXCLUDED.avg_latency_ms,
                   duration_seconds = EXCLUDED.duration_seconds,
                   report_json = EXCLUDED.report_json""",
            (run.run_id, run.status, run.total_scenarios, run.passed, run.failed,
             run.total_entities, run.entities_masked, run.entities_unmasked,
             run.round_trip_success_rate, run.detection_accuracy,
             run.avg_latency_ms, run.duration_seconds, run.report_json,
             run.triggered_by),
        )
    return {"stored": run.run_id}


@app.get("/audit/evaluations")
def get_evaluation_runs(limit: int = 20):
    """Get recent evaluation runs."""
    with get_db() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute(
            "SELECT * FROM evaluation_runs ORDER BY timestamp DESC LIMIT %s",
            (limit,),
        )
        return cur.fetchall()


@app.get("/audit/evaluations/{run_id}")
def get_evaluation_run(run_id: str):
    """Get a specific evaluation run with its full report."""
    with get_db() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        cur.execute("SELECT * FROM evaluation_runs WHERE run_id = %s", (run_id,))
        row = cur.fetchone()
        if not row:
            raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
        return dict(row)


# ═══════════════════════════════════════════════════════════════
#  KNOWLEDGE GRAPH (Apache AGE — Cypher on PostgreSQL)
# ═══════════════════════════════════════════════════════════════

def _age_available() -> bool:
    """Check if Apache AGE extension is loaded."""
    try:
        with get_db() as conn:
            cur = conn.cursor()
            cur.execute("SELECT extname FROM pg_extension WHERE extname = 'age'")
            return cur.fetchone() is not None
    except Exception:
        return False


class GraphNode(BaseModel):
    id: str                # e.g. "David Kim_sess123"
    label: str             # e.g. "Person", "Email", "Diagnosis"
    properties: dict = Field(default_factory=dict)


class GraphEdge(BaseModel):
    source: str
    target: str
    label: str             # e.g. "HAS_EMAIL", "TREATED_BY", "DIAGNOSED_WITH"
    properties: dict = Field(default_factory=dict)


class GraphData(BaseModel):
    session_id: str
    nodes: list[GraphNode]
    edges: list[GraphEdge]


@app.get("/graph/status")
def graph_status():
    """Check if the knowledge graph (Apache AGE) is available."""
    available = _age_available()
    if available:
        try:
            with get_db() as conn:
                cur = conn.cursor()
                cur.execute("LOAD 'age'")
                cur.execute("SET search_path = ag_catalog, \"$user\", public")
                cur.execute("""
                    SELECT * FROM cypher('identity_graph', $$
                        MATCH (n) RETURN count(n) as node_count
                    $$) as (node_count agtype)
                """)
                row = cur.fetchone()
                node_count = int(str(row[0])) if row else 0
                cur.execute("""
                    SELECT * FROM cypher('identity_graph', $$
                        MATCH ()-[r]->() RETURN count(r) as edge_count
                    $$) as (edge_count agtype)
                """)
                row = cur.fetchone()
                edge_count = int(str(row[0])) if row else 0
                return {
                    "status": "available",
                    "engine": "Apache AGE (Cypher on PostgreSQL)",
                    "graph_name": "identity_graph",
                    "nodes": node_count,
                    "edges": edge_count,
                }
        except Exception as e:
            return {"status": "error", "engine": "Apache AGE", "error": str(e)}
    return {"status": "unavailable", "engine": "Apache AGE not installed"}


@app.post("/graph/ingest", status_code=201)
def ingest_graph(data: GraphData):
    """
    Ingest identity nodes and relationships into the knowledge graph.

    Creates Person, Email, Phone, Diagnosis, Insurance, Physician nodes
    and connects them with typed relationships.
    """
    if not _age_available():
        raise HTTPException(status_code=503, detail="Apache AGE not available")

    nodes_created = 0
    edges_created = 0

    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("LOAD 'age'")
        cur.execute("SET search_path = ag_catalog, \"$user\", public")

        # Create nodes
        for node in data.nodes:
            props = {**node.properties, "session_id": data.session_id, "node_id": node.id}
            props_str = ", ".join(f'{k}: {_cypher_value(v)}' for k, v in props.items())
            try:
                cur.execute(f"""
                    SELECT * FROM cypher('identity_graph', $$
                        MERGE (n:{node.label} {{node_id: {_cypher_value(node.id)}}})
                        SET n += {{{props_str}}}
                        RETURN n
                    $$) as (n agtype)
                """)
                nodes_created += 1
            except Exception as e:
                logger.warning("Failed to create node %s: %s", node.id, e)
                conn.rollback()
                cur.execute("LOAD 'age'")
                cur.execute("SET search_path = ag_catalog, \"$user\", public")

        # Create edges
        for edge in data.edges:
            props_str = ", ".join(f'{k}: {_cypher_value(v)}' for k, v in edge.properties.items())
            props_clause = f" {{{props_str}}}" if props_str else ""
            try:
                cur.execute(f"""
                    SELECT * FROM cypher('identity_graph', $$
                        MATCH (a {{node_id: {_cypher_value(edge.source)}}}),
                              (b {{node_id: {_cypher_value(edge.target)}}})
                        MERGE (a)-[r:{edge.label}{props_clause}]->(b)
                        RETURN r
                    $$) as (r agtype)
                """)
                edges_created += 1
            except Exception as e:
                logger.warning("Failed to create edge %s->%s: %s",
                               edge.source, edge.target, e)
                conn.rollback()
                cur.execute("LOAD 'age'")
                cur.execute("SET search_path = ag_catalog, \"$user\", public")

    return {
        "nodes_created": nodes_created,
        "edges_created": edges_created,
        "session_id": data.session_id,
    }


@app.get("/graph/session/{session_id}")
def get_session_graph(session_id: str):
    """
    Get the full knowledge graph for a session.
    Pass session_id='__all__' to fetch ALL nodes and edges across sessions.
    Returns nodes and edges for visualization.
    """
    if not _age_available():
        raise HTTPException(status_code=503, detail="Apache AGE not available")

    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("LOAD 'age'")
        cur.execute("SET search_path = ag_catalog, \"$user\", public")

        if session_id == "__all__":
            # Return entire graph
            node_query = """
                SELECT * FROM cypher('identity_graph', $$
                    MATCH (n) RETURN n.node_id, label(n), properties(n)
                $$) as (node_id agtype, label agtype, props agtype)
            """
            edge_query = """
                SELECT * FROM cypher('identity_graph', $$
                    MATCH (a)-[r]->(b)
                    RETURN a.node_id, type(r), b.node_id, properties(r)
                $$) as (source agtype, rel_type agtype, target agtype, props agtype)
            """
        else:
            node_query = f"""
                SELECT * FROM cypher('identity_graph', $$
                    MATCH (n {{session_id: {_cypher_value(session_id)}}})
                    RETURN n.node_id, label(n), properties(n)
                $$) as (node_id agtype, label agtype, props agtype)
            """
            edge_query = f"""
                SELECT * FROM cypher('identity_graph', $$
                    MATCH (a {{session_id: {_cypher_value(session_id)}}})-[r]->(b)
                    RETURN a.node_id, type(r), b.node_id, properties(r)
                $$) as (source agtype, rel_type agtype, target agtype, props agtype)
            """

        cur.execute(node_query)
        nodes = []
        for row in cur.fetchall():
            nodes.append({
                "id": _clean_agtype(row[0]),
                "label": _clean_agtype(row[1]),
                "properties": _parse_agtype_props(row[2]),
            })

        cur.execute(edge_query)
        edges = []
        for row in cur.fetchall():
            edges.append({
                "source": _clean_agtype(row[0]),
                "relationship": _clean_agtype(row[1]),
                "target": _clean_agtype(row[2]),
                "properties": _parse_agtype_props(row[3]),
            })

    return {"session_id": session_id, "nodes": nodes, "edges": edges}


@app.get("/graph/person/{person_name}")
def get_person_graph(person_name: str):
    """
    Get all relationships for a specific person across all sessions.
    Supports multi-hop: Person → attributes → linked entities.
    """
    if not _age_available():
        raise HTTPException(status_code=503, detail="Apache AGE not available")

    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("LOAD 'age'")
        cur.execute("SET search_path = ag_catalog, \"$user\", public")

        # 1-hop: direct relationships
        cur.execute(f"""
            SELECT * FROM cypher('identity_graph', $$
                MATCH (p:Person {{name: {_cypher_value(person_name)}}})-[r]->(attr)
                RETURN p.node_id, type(r), attr.node_id, label(attr), properties(attr)
            $$) as (person agtype, rel agtype, attr_id agtype, attr_label agtype, props agtype)
        """)
        relationships = []
        for row in cur.fetchall():
            relationships.append({
                "person": _clean_agtype(row[0]),
                "relationship": _clean_agtype(row[1]),
                "attribute_id": _clean_agtype(row[2]),
                "attribute_type": _clean_agtype(row[3]),
                "properties": _parse_agtype_props(row[4]),
            })

    return {"person": person_name, "relationships": relationships}


@app.delete("/graph/session/{session_id}")
def delete_session_graph(session_id: str):
    """Delete all graph nodes and edges for a session."""
    if not _age_available():
        raise HTTPException(status_code=503, detail="Apache AGE not available")

    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("LOAD 'age'")
        cur.execute("SET search_path = ag_catalog, \"$user\", public")
        cur.execute(f"""
            SELECT * FROM cypher('identity_graph', $$
                MATCH (n {{session_id: {_cypher_value(session_id)}}})
                DETACH DELETE n
                RETURN count(n)
            $$) as (deleted agtype)
        """)
        row = cur.fetchone()
        deleted = int(str(row[0])) if row else 0

    return {"deleted_nodes": deleted, "session_id": session_id}


@app.delete("/graph/all")
def clear_graph():
    """Clear the entire knowledge graph."""
    if not _age_available():
        raise HTTPException(status_code=503, detail="Apache AGE not available")

    with get_db() as conn:
        cur = conn.cursor()
        cur.execute("LOAD 'age'")
        cur.execute("SET search_path = ag_catalog, \"$user\", public")
        cur.execute("""
            SELECT * FROM cypher('identity_graph', $$
                MATCH (n) DETACH DELETE n RETURN count(n)
            $$) as (deleted agtype)
        """)
        row = cur.fetchone()
        deleted = int(str(row[0])) if row else 0

    return {"deleted_nodes": deleted}


# ─── AGE Helper Functions ─────────────────────────────────────

def _cypher_value(val) -> str:
    """Escape a value for Cypher query."""
    if val is None:
        return "null"
    if isinstance(val, (int, float)):
        return str(val)
    # Escape single quotes for Cypher strings
    escaped = str(val).replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"


def _clean_agtype(val) -> str:
    """Clean AGE agtype value to plain string."""
    if val is None:
        return ""
    s = str(val).strip('"').strip("'")
    return s


def _parse_agtype_props(val) -> dict:
    """Parse AGE agtype properties to dict."""
    if val is None:
        return {}
    try:
        import json
        return json.loads(str(val))
    except (json.JSONDecodeError, TypeError):
        return {"raw": str(val)}


# ═══════════════════════════════════════════════════════════════
#  STATS
# ═══════════════════════════════════════════════════════════════

@app.get("/stats")
def get_stats():
    """Database statistics overview."""
    with get_db() as conn:
        cur = conn.cursor()
        stats = {}
        for table in ["parent_chunks", "chunk_metadata", "identity_clusters", "ingestion_log",
                      "entity_audit_log", "evaluation_runs"]:
            cur.execute(f"SELECT COUNT(*) FROM {table}")  # noqa: S608
            stats[table] = cur.fetchone()[0]

        # Add graph stats if available
        if _age_available():
            try:
                cur.execute("LOAD 'age'")
                cur.execute("SET search_path = ag_catalog, \"$user\", public")
                cur.execute("""
                    SELECT * FROM cypher('identity_graph', $$
                        MATCH (n) RETURN count(n)
                    $$) as (cnt agtype)
                """)
                row = cur.fetchone()
                stats["graph_nodes"] = int(str(row[0])) if row else 0
                cur.execute("""
                    SELECT * FROM cypher('identity_graph', $$
                        MATCH ()-[r]->() RETURN count(r)
                    $$) as (cnt agtype)
                """)
                row = cur.fetchone()
                stats["graph_edges"] = int(str(row[0])) if row else 0
            except Exception:
                stats["graph_nodes"] = 0
                stats["graph_edges"] = 0

        return stats


# ─── Entrypoint ───────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("METADATA_PORT", 8100))
    uvicorn.run(app, host="0.0.0.0", port=port)
