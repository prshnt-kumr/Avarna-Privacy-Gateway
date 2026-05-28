"""
First-Time Setup Wizard API
============================
Endpoints used by the setup wizard UI (setup.html) to:
  1. Test a database connection
  2. Test Ollama reachability + list models
  3. Run the full installation (create tables, save config, init trial)

These endpoints are ONLY active before setup is complete.
Once config.json exists, they return 403.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import httpx
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

logger = logging.getLogger(__name__)

router = APIRouter()

# Config file path — lives in the persistent data volume
CONFIG_DIR = Path(os.environ.get("GATEWAY_DATA_DIR", "/app/data"))
CONFIG_FILE = CONFIG_DIR / "config.json"


# ─── Helpers ─────────────────────────────────────────────────────

def is_setup_complete() -> bool:
    """Check if the gateway has been set up (config.json exists)."""
    return CONFIG_FILE.exists()


def load_config() -> dict:
    """Load config from file. Returns empty dict if not found."""
    if not CONFIG_FILE.exists():
        return {}
    try:
        return json.loads(CONFIG_FILE.read_text())
    except Exception:
        return {}


def save_config(config: dict):
    """Save config to persistent file."""
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    CONFIG_FILE.write_text(json.dumps(config, indent=2))
    logger.info("Configuration saved to %s", CONFIG_FILE)


# ─── Request Models ──────────────────────────────────────────────

class TestDbRequest(BaseModel):
    database_url: str


class TestOllamaRequest(BaseModel):
    ollama_url: str


class InstallRequest(BaseModel):
    database_url: str
    classifier_model: str = "qwen2.5:7b"
    ollama_url: str = "http://ollama:11434"


# ─── Guard: block if already set up ─────────────────────────────

def _guard_setup():
    """Raise 403 if setup is already complete."""
    if is_setup_complete():
        raise HTTPException(403, "Setup already complete. Delete config.json to re-run setup.")


# ─── Endpoints ───────────────────────────────────────────────────

@router.get("/setup/status")
async def setup_status():
    """Check whether first-time setup has been completed."""
    return {
        "setup_complete": is_setup_complete(),
        "config_path": str(CONFIG_FILE),
    }


@router.get("/database/status")
async def database_status():
    """
    Return detailed database connection status for the dashboard.
    Always accessible (in PUBLIC_PREFIXES via /api/v1/database).

    Checks three sources in order:
      1. The live DatabaseManager singleton (set by init_db at startup)
      2. config.json (setup wizard)
      3. GATEWAY_DATABASE_URL env var (docker-compose fallback)
    """
    debug = {}  # Diagnostic info to help troubleshoot

    try:
        # ── Source 1: Live DatabaseManager singleton ──────────────
        manager = None
        try:
            import gateway.db.engine as db_module
            manager = db_module._manager
            debug["manager_exists"] = manager is not None
            if manager is not None:
                debug["manager_available"] = manager.is_available
                debug["manager_has_url"] = bool(getattr(manager, "_database_url", ""))
                if manager.is_available:
                    result = manager.detailed_status()
                    result["_debug"] = debug
                    return result
        except Exception as mgr_err:
            debug["manager_error"] = str(mgr_err)

        # ── Source 2 & 3: config.json + env var ───────────────────
        config = load_config()
        config_url = config.get("database_url", "")
        env_url = os.environ.get("GATEWAY_DATABASE_URL", "")
        db_url = config_url or env_url

        debug["config_has_url"] = bool(config_url)
        debug["env_has_url"] = bool(env_url)
        debug["resolved_url"] = bool(db_url)

        if not db_url:
            return {
                "status": "not_configured",
                "type": None,
                "host": None,
                "server_version": None,
                "pool": None,
                "_debug": debug,
            }

        # ── Live probe: we have a URL, test connectivity ──────────
        db_type = _detect_db_type_from_url(db_url)
        sanitized = _sanitize_db_url(db_url)

        try:
            from sqlalchemy import create_engine, text as sa_text
            engine = create_engine(db_url, pool_pre_ping=True)
            with engine.connect() as conn:
                result = conn.execute(sa_text("SELECT version()"))
                server_version = result.scalar() or "unknown"
                conn.commit()
            engine.dispose()

            return {
                "status": "connected",
                "type": db_type,
                "host": sanitized,
                "server_version": server_version,
                "pool": None,
                "_debug": debug,
            }
        except Exception as probe_err:
            debug["probe_error"] = str(probe_err)
            return {
                "status": "disconnected",
                "type": db_type,
                "host": sanitized,
                "server_version": None,
                "pool": None,
                "_debug": debug,
            }

    except Exception as e:
        debug["outer_error"] = str(e)
        return {
            "status": "error",
            "error": str(e),
            "type": None,
            "host": None,
            "server_version": None,
            "pool": None,
            "_debug": debug,
        }


def _detect_db_type_from_url(url: str) -> str:
    """Detect DB type from URL string."""
    url_lower = url.lower()
    if url_lower.startswith("postgresql") or url_lower.startswith("postgres"):
        return "postgresql"
    elif url_lower.startswith("mysql"):
        return "mysql"
    elif url_lower.startswith("mssql"):
        return "mssql"
    elif url_lower.startswith("sqlite"):
        return "sqlite"
    return "unknown"


def _sanitize_db_url(url: str) -> str:
    """Remove password from URL for display."""
    try:
        from sqlalchemy.engine.url import make_url
        parsed = make_url(url)
        return str(parsed.set(password="***"))
    except Exception:
        return "***"


@router.post("/setup/test-db")
async def test_db_connection(req: TestDbRequest):
    """Test a database connection string. Returns success + server version."""
    _guard_setup()

    try:
        from sqlalchemy import create_engine, text

        engine = create_engine(req.database_url, pool_pre_ping=True)
        with engine.connect() as conn:
            result = conn.execute(text("SELECT version()"))
            version = result.scalar()
        engine.dispose()

        return {
            "success": True,
            "server_version": version,
        }
    except Exception as e:
        error_msg = str(e)
        # Clean up common SQLAlchemy error messages
        if "could not translate host name" in error_msg:
            error_msg = f"Cannot resolve host. Check the hostname is correct."
        elif "password authentication failed" in error_msg:
            error_msg = "Authentication failed. Check username and password."
        elif "Connection refused" in error_msg:
            error_msg = "Connection refused. Is PostgreSQL running on this host:port?"
        elif "does not exist" in error_msg and "database" in error_msg:
            error_msg = "Database does not exist. Create it first or check the name."

        return {
            "success": False,
            "error": error_msg,
        }


@router.post("/setup/test-ollama")
async def test_ollama_connection(req: TestOllamaRequest):
    """Test Ollama reachability and list available models."""
    _guard_setup()

    try:
        url = req.ollama_url.rstrip("/")
        async with httpx.AsyncClient(timeout=10.0) as client:
            r = await client.get(f"{url}/api/tags")
            if r.status_code == 200:
                data = r.json()
                models = [m.get("name", "") for m in data.get("models", [])]
                return {
                    "success": True,
                    "models": models,
                }
            else:
                return {
                    "success": False,
                    "error": f"Ollama returned status {r.status_code}",
                }
    except httpx.ConnectError:
        return {
            "success": False,
            "error": f"Cannot connect to Ollama at {req.ollama_url}. Is it running?",
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e),
        }


@router.post("/setup/install")
async def run_install(req: InstallRequest):
    """
    Full installation:
      1. Test & connect to database
      2. Create all tables
      3. Save config.json
      4. Initialize trial period

    After this, the gateway will boot normally on next restart.
    The current process also picks up the new config via hot-reload.
    """
    _guard_setup()

    # Step 1: Test database connection
    try:
        from sqlalchemy import create_engine, text
        from gateway.db.engine import init_db

        engine = create_engine(req.database_url, pool_pre_ping=True)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        engine.dispose()
    except Exception as e:
        return {
            "success": False,
            "step": "database",
            "error": f"Database connection failed: {e}",
        }

    # Step 2: Create tables (safe if they already exist)
    try:
        db_manager = init_db(req.database_url)
        if not db_manager.is_available:
            return {
                "success": False,
                "step": "database",
                "error": "Database manager not available after init",
            }
        db_manager.create_tables()
    except Exception as e:
        # "already exists" errors are fine — the DB was previously set up
        err_msg = str(e).lower()
        if "already exists" in err_msg or "duplicate" in err_msg:
            logger.info("Tables/indexes already exist — continuing setup (existing DB)")
        else:
            return {
                "success": False,
                "step": "tables",
                "error": f"Failed to create tables: {e}",
            }

    # Step 3: Save config
    try:
        config = {
            "version": 1,
            "database_url": req.database_url,
            "classifier_model": req.classifier_model,
            "ollama_url": req.ollama_url,
            "setup_complete": True,
        }
        save_config(config)
    except Exception as e:
        return {
            "success": False,
            "step": "config",
            "error": f"Failed to save configuration: {e}",
        }

    # Step 4: Initialize trial
    try:
        from gateway.core.license import LicenseManager
        mgr = LicenseManager()
        mgr.attach_db(db_manager)
        # init_trial is called inside attach_db → _load_trial_info
        # If no trial exists yet, it creates one
    except Exception as e:
        logger.warning("Trial init during setup: %s (non-fatal)", e)

    logger.info(
        "Setup complete! DB=%s, Model=%s, Ollama=%s",
        req.database_url.split("@")[-1] if "@" in req.database_url else req.database_url,
        req.classifier_model,
        req.ollama_url,
    )

    return {
        "success": True,
        "message": "Privacy Gateway setup complete. Restart to apply all changes.",
    }
