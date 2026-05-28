"""
╔══════════════════════════════════════════════════════════════════╗
║                    PRIVACY GATEWAY v0.7.0                       ║
║                                                                  ║
║   "PII never leaves your perimeter —                            ║
║    the LLM only sees anonymized tokens"                         ║
║                                                                  ║
║   Five Layers of Defence → Agent Level (v3.0)                   ║
╚══════════════════════════════════════════════════════════════════╝

Install (first time):
    ./install_avarna_privacy_gateway.sh

Run (after install):
    docker compose up -d
    # or locally: python main.py
    # or locally: uvicorn main:app --reload --port 7860

Endpoints:
    GET  /                              — Product UI
    POST /api/v1/mask                   — Outbound: detect & mask PII
    POST /api/v1/unmask                 — Inbound: restore PII from vault
    POST /api/v1/process                — Full round-trip demo
    GET  /api/v1/health                 — Health check
    GET  /api/v1/stats                  — Vault statistics
    POST /proxy/v1/chat/completions     — OpenAI-compatible proxy (Agent Level)
    GET  /proxy/v1/models               — List models (Agent Level)
    GET  /proxy/stats                   — Proxy session stats (Agent Level)
    GET  /dashboard/ui                  — Privacy Gateway Dashboard
    GET  /dashboard/logs                — Request audit logs (JSON)
    GET  /dashboard/logs/{id}           — Single request detail (JSON)
    GET  /dashboard/summary             — Aggregate stats (JSON)
    GET  /docs                          — Swagger UI
"""

import os
import logging
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, RedirectResponse
from gateway.api.routes import router, connection_store, gateway as privacy_gateway
from gateway.api.connections_routes import router as connections_router, init_store
from gateway.api.proxy_routes import proxy_router, init_proxy_handler
from gateway.api.dashboard_routes import dashboard_router, init_dashboard
from gateway.api.policies_routes import router as policies_router, init_policies
from gateway.api.api_keys_routes import router as api_keys_router, init_api_keys
from gateway.api.evaluate_routes import evaluate_router, init_evaluate
from gateway.api.audit_routes import audit_router, init_audit
from gateway.api.license_routes import router as license_router, init_license
from gateway.api.setup_routes import router as setup_router, is_setup_complete, load_config
from gateway.core.audit_store import AuditStore
from gateway.core.proxy_handler import ProxyHandler
from gateway.core.agent_session import AgentSessionManager
from gateway.core.request_log import RequestLogStore
from gateway.core.policies import PolicyStore
from gateway.core.api_keys import APIKeyStore
from gateway.core.auth import APIKeyMiddleware
from gateway.core.license import LicenseManager

logger = logging.getLogger("privacy_gateway")

app = FastAPI(
    title="Avarna.ai — PII Data Protection Gateway",
    description=(
        "A PII detection & masking proxy that sits between your application "
        "and external LLM providers. Detects personal data, replaces it with "
        "anonymized tokens, stores encrypted mappings in a secure vault, and "
        "restores real values when the LLM responds. PII never leaves your "
        "security perimeter."
    ),
    version="0.7.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Wire the shared ConnectionStore into the connections route module.
init_store(connection_store)

# ─── License System ──────────────────────────────────────────────
license_manager = LicenseManager()

# ─── Policy + API Key infrastructure ──────────────────────────────
policy_store = PolicyStore()
api_key_store = APIKeyStore()
init_policies(policy_store, api_key_store)
init_api_keys(api_key_store, policy_store, license_manager)

# Enforce API key + policy resolution on protected paths
# license_manager is passed so middleware can block requests when trial expires
app.add_middleware(
    APIKeyMiddleware,
    key_store=api_key_store,
    policy_store=policy_store,
    license_manager=license_manager,
)

# ─── Agent-Level Proxy Setup ──────────────────────────────────────
# Initialize the OpenAI-compatible proxy that sits between agents and LLMs.
# Reuses the existing PrivacyGateway pipeline (detect/mask/unmask).
agent_session_manager = AgentSessionManager(session_ttl=7200)
request_log_store = RequestLogStore(max_entries=200)
audit_store = AuditStore()
proxy_handler = ProxyHandler(
    gateway=privacy_gateway,
    session_manager=agent_session_manager,
    connection_store=connection_store,
    request_log=request_log_store,
    audit_store=audit_store,
)
init_proxy_handler(proxy_handler, license_manager)
init_dashboard(request_log_store)
init_evaluate(privacy_gateway, policy_store, api_key_store)
init_audit(audit_store)

# ─── License Routes ─────────────────────────────────────────────
init_license(license_manager)

# ─── Database Initialization (database-agnostic) ─────────────────
@app.on_event("startup")
async def init_database():
    """
    Initialize the database-agnostic persistence layer.
    Priority: config.json (from install) → GATEWAY_DATABASE_URL env var.
    If neither is set, operates in memory-only mode (setup wizard will be shown).

    Auto-config: if env vars are set but config.json doesn't exist,
    auto-generate config.json so the setup wizard is never shown on
    subsequent starts/rebuilds.
    """
    # Priority 1: config.json from install script / setup wizard
    setup_config = load_config()
    db_url = setup_config.get("database_url", "")

    # Priority 2: environment variable (docker-compose)
    if not db_url:
        db_url = os.environ.get("GATEWAY_DATABASE_URL", "")

        # Auto-generate config.json from env vars so the setup wizard
        # is never shown on normal rebuilds. Install is a one-time event.
        if db_url and not is_setup_complete():
            from gateway.api.setup_routes import save_config
            auto_config = {
                "version": 1,
                "database_url": db_url,
                "classifier_model": os.environ.get("CLASSIFIER_LLM_MODEL", "qwen2.5:7b"),
                "ollama_url": os.environ.get("CLASSIFIER_LLM_URL", "http://ollama:11434"),
                "setup_complete": True,
                "auto_configured": True,  # Flag: auto-generated from env vars
            }
            try:
                save_config(auto_config)
                setup_config = auto_config
                logger.info(
                    "Auto-generated config.json from environment variables — "
                    "setup wizard will not appear on future starts."
                )
            except Exception as e:
                logger.warning("Could not auto-save config.json: %s", e)

    # Also load classifier model from config if available
    if setup_config.get("classifier_model"):
        os.environ.setdefault("CLASSIFIER_LLM_MODEL", setup_config["classifier_model"])
    if setup_config.get("ollama_url"):
        os.environ.setdefault("CLASSIFIER_LLM_URL", setup_config["ollama_url"])

    if db_url:
        try:
            from gateway.db.engine import init_db
            db_manager = init_db(db_url)
            if db_manager.is_available:
                db_manager.create_tables()  # Safe to call multiple times

                # Attach DB to vault for persistent session storage
                privacy_gateway.vault.attach_db(db_manager=db_manager)

                # Attach DB to API key store (migrates file-based keys to DB)
                api_key_store.attach_db(db_manager)

                # Attach DB to classification cache (cross-instance persistence)
                privacy_gateway.classification_cache.attach_db(db_manager)

                # Attach DB to agent session manager (cross-instance sessions)
                agent_session_manager.attach_db(db_manager)

                # Attach DB to license manager (persistent licensing + trial tracking)
                license_manager.attach_db(db_manager)

                # Initialize runtime settings (DB-backed, UI-editable)
                from gateway.core.runtime_settings import runtime_settings
                runtime_settings.init_defaults()

                logger.info(
                    "Database initialized: %s — all stateful components persistence ENABLED",
                    db_manager.db_type,
                )
            else:
                logger.warning("Database connection failed — operating in memory-only mode")
                # Still init trial in memory so expiry works this session
                license_manager.init_trial()
        except Exception as e:
            logger.warning("Database init failed: %s — operating in memory-only mode", e)
            license_manager.init_trial()
    else:
        logger.info(
            "GATEWAY_DATABASE_URL not set — operating in memory-only mode. "
            "Set this env var to enable persistent vault storage and multi-instance scaling."
        )
        # Init trial in memory — won't persist across restarts without DB,
        # but at least tracks within this process lifetime
        license_manager.init_trial()


# ─── Setup Wizard (always registered — guards itself if already configured) ──
app.include_router(setup_router, prefix="/api/v1", tags=["setup"])

# API routes
app.include_router(router, prefix="/api/v1")
app.include_router(connections_router, prefix="/api/v1", tags=["connections"])
app.include_router(policies_router, prefix="/api/v1", tags=["policies"])
app.include_router(api_keys_router, prefix="/api/v1", tags=["api-keys"])
app.include_router(license_router, prefix="/api/v1", tags=["license"])

# Runtime settings: DB-backed tunable parameters
from gateway.api.settings_routes import settings_router
app.include_router(settings_router, prefix="/api/v1", tags=["settings"])

# Agent-Level: OpenAI-compatible proxy routes
app.include_router(proxy_router, prefix="/proxy", tags=["agent-proxy"])

# Dashboard: monitoring & audit trail
app.include_router(dashboard_router, prefix="/dashboard", tags=["dashboard"])

# Evaluation: self-evaluation suite + dashboard
app.include_router(evaluate_router, prefix="/api/v1", tags=["evaluation"])
app.include_router(evaluate_router, prefix="/dashboard", tags=["evaluation-ui"])

# Audit: entity-level audit trail + evaluation dashboard
app.include_router(audit_router, prefix="/api/v1", tags=["audit"])
app.include_router(audit_router, prefix="/dashboard", tags=["audit-ui"])

# Static files directory
STATIC_DIR = Path(__file__).parent / "static"


@app.get("/")
async def root():
    """
    Root URL: redirect to setup wizard if first time, dashboard otherwise.
    """
    if not is_setup_complete():
        return RedirectResponse(url="/setup", status_code=307)
    return RedirectResponse(url="/dashboard/ui", status_code=307)


@app.get("/setup")
async def setup_page():
    """First-time setup wizard UI."""
    if is_setup_complete():
        return RedirectResponse(url="/dashboard/ui", status_code=307)
    return FileResponse(STATIC_DIR / "setup.html")


@app.get("/playground")
async def playground():
    """Legacy Playground UI — kept accessible for quick PII-masking tests."""
    return FileResponse(STATIC_DIR / "index.html")


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)
