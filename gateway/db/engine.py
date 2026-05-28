"""
Database Engine Factory
========================
Creates a SQLAlchemy engine from any supported connection string.
Supports: PostgreSQL, MySQL, SQL Server, Oracle, SQLite.

Usage:
    # From environment variable
    db = DatabaseManager()  # reads GATEWAY_DATABASE_URL

    # From explicit URL
    db = DatabaseManager("postgresql://user:pass@host:5432/dbname")
    db = DatabaseManager("mysql+pymysql://user:pass@host:3306/dbname")
    db = DatabaseManager("mssql+pyodbc://user:pass@host/dbname?driver=ODBC+Driver+17")
    db = DatabaseManager("sqlite:///./gateway.db")

    # Initialize tables
    db.create_tables()

    # Get a session
    with db.session() as session:
        session.add(record)
        session.commit()
"""

import os
import logging
from contextlib import contextmanager
from typing import Optional

from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import sessionmaker, Session
from sqlalchemy.pool import QueuePool

from .models import Base

logger = logging.getLogger(__name__)

# Module-level singleton
_manager: Optional["DatabaseManager"] = None


class DatabaseManager:
    """
    Manages database connections for the Privacy Gateway.
    Database-agnostic — works with any SQLAlchemy-supported backend.
    """

    def __init__(self, database_url: Optional[str] = None):
        self._database_url = database_url or os.environ.get(
            "GATEWAY_DATABASE_URL", ""
        )
        self._engine = None
        self._session_factory = None
        self._available = None

        if self._database_url:
            self._init_engine()

    def _init_engine(self):
        """Create the SQLAlchemy engine with appropriate settings."""
        try:
            # Detect database type for driver-specific tweaks
            db_type = self._detect_db_type()

            engine_kwargs = {
                "echo": os.environ.get("GATEWAY_DB_ECHO", "false").lower() == "true",
                "pool_pre_ping": True,  # Verify connections before use
            }

            # SQLite doesn't support connection pooling the same way
            if db_type == "sqlite":
                engine_kwargs["connect_args"] = {"check_same_thread": False}
            else:
                engine_kwargs["poolclass"] = QueuePool
                engine_kwargs["pool_size"] = int(
                    os.environ.get("GATEWAY_DB_POOL_SIZE", "10")
                )
                engine_kwargs["max_overflow"] = int(
                    os.environ.get("GATEWAY_DB_MAX_OVERFLOW", "20")
                )
                engine_kwargs["pool_timeout"] = int(
                    os.environ.get("GATEWAY_DB_POOL_TIMEOUT", "30")
                )
                engine_kwargs["pool_recycle"] = int(
                    os.environ.get("GATEWAY_DB_POOL_RECYCLE", "1800")
                )

            self._engine = create_engine(self._database_url, **engine_kwargs)
            self._session_factory = sessionmaker(bind=self._engine)

            # Test connectivity
            with self._engine.connect() as conn:
                conn.execute(text("SELECT 1"))
                conn.commit()

            self._available = True
            logger.info(
                "Database connected: %s (%s)",
                db_type,
                self._sanitize_url(self._database_url),
            )

        except Exception as e:
            logger.warning("Database connection failed: %s", e)
            self._engine = None
            self._session_factory = None
            self._available = False

    def _detect_db_type(self) -> str:
        """Detect database type from connection URL."""
        url = self._database_url.lower()
        if url.startswith("postgresql") or url.startswith("postgres"):
            return "postgresql"
        elif url.startswith("mysql"):
            return "mysql"
        elif url.startswith("mssql") or url.startswith("mssql+pyodbc"):
            return "mssql"
        elif url.startswith("oracle"):
            return "oracle"
        elif url.startswith("sqlite"):
            return "sqlite"
        return "unknown"

    @property
    def db_type(self) -> str:
        return self._detect_db_type()

    @staticmethod
    def _sanitize_url(url: str) -> str:
        """Remove password from URL for logging."""
        try:
            from sqlalchemy.engine.url import make_url
            parsed = make_url(url)
            return str(parsed.set(password="***"))
        except Exception:
            return "***"

    @property
    def is_available(self) -> bool:
        """Check if database is connected and available."""
        if self._available is None and self._database_url:
            self._init_engine()
        return self._available or False

    @property
    def engine(self):
        return self._engine

    @contextmanager
    def session(self):
        """
        Provide a transactional session scope.
        Usage:
            with db.session() as session:
                session.add(record)
                session.commit()
        """
        if not self._session_factory:
            raise RuntimeError(
                "Database not configured. Set GATEWAY_DATABASE_URL or pass a connection string."
            )

        session = self._session_factory()
        try:
            yield session
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def create_tables(self):
        """
        Create all tables defined in models.py.
        Safe to call multiple times — handles pre-existing tables and indexes.
        This is the 'avarana db create' equivalent.
        """
        if not self._engine:
            raise RuntimeError("Database not connected.")

        try:
            Base.metadata.create_all(self._engine, checkfirst=True)
        except Exception as e:
            # Handle "already exists" errors for indexes/constraints
            # (tables use IF NOT EXISTS, but indexes may not on all backends)
            err_msg = str(e).lower()
            if "already exists" in err_msg or "duplicate" in err_msg:
                logger.info(
                    "Some tables/indexes already exist — this is normal for "
                    "existing databases. Verifying individually..."
                )
                # Create tables one by one, skipping those that already exist
                for table in Base.metadata.sorted_tables:
                    try:
                        table.create(self._engine, checkfirst=True)
                    except Exception as table_err:
                        if "already exists" in str(table_err).lower():
                            continue
                        logger.warning("Table %s: %s", table.name, table_err)
            else:
                raise

        logger.info("All database tables created/verified for %s", self.db_type)

    def drop_tables(self):
        """Drop all tables. USE WITH EXTREME CAUTION."""
        if not self._engine:
            raise RuntimeError("Database not connected.")
        Base.metadata.drop_all(self._engine)
        logger.warning("All database tables DROPPED")

    def health_check(self) -> dict:
        """Return database health status for the /health endpoint."""
        if not self.is_available:
            return {
                "database": "disconnected",
                "type": self._detect_db_type() if self._database_url else "not_configured",
            }

        try:
            with self._engine.connect() as conn:
                conn.execute(text("SELECT 1"))
                conn.commit()

            pool = self._engine.pool
            return {
                "database": "connected",
                "type": self.db_type,
                "pool_size": pool.size() if hasattr(pool, "size") else "n/a",
                "pool_checked_out": pool.checkedout() if hasattr(pool, "checkedout") else "n/a",
            }
        except Exception as e:
            return {"database": "error", "error": str(e)}

    def detailed_status(self) -> dict:
        """Return detailed database status for the dashboard."""
        if not self._database_url:
            return {
                "status": "not_configured",
                "type": None,
                "host": None,
                "server_version": None,
                "pool": None,
            }

        if not self.is_available:
            return {
                "status": "disconnected",
                "type": self._detect_db_type(),
                "host": self._sanitize_url(self._database_url),
                "server_version": None,
                "pool": None,
            }

        try:
            with self._engine.connect() as conn:
                result = conn.execute(text("SELECT version()"))
                server_version = result.scalar() or "unknown"
                conn.commit()

            pool = self._engine.pool
            pool_info = {
                "size": pool.size() if hasattr(pool, "size") else None,
                "checked_out": pool.checkedout() if hasattr(pool, "checkedout") else None,
                "overflow": pool.overflow() if hasattr(pool, "overflow") else None,
            }

            return {
                "status": "connected",
                "type": self.db_type,
                "host": self._sanitize_url(self._database_url),
                "server_version": server_version,
                "pool": pool_info,
            }
        except Exception as e:
            return {
                "status": "error",
                "type": self._detect_db_type(),
                "host": self._sanitize_url(self._database_url),
                "server_version": None,
                "error": str(e),
                "pool": None,
            }

    def close(self):
        """Close all connections."""
        if self._engine:
            self._engine.dispose()
            logger.info("Database connections closed")


# ─── Module-Level Convenience Functions ──────────────────────────

def get_db_manager() -> DatabaseManager:
    """Get or create the singleton DatabaseManager."""
    global _manager
    if _manager is None:
        _manager = DatabaseManager()
    return _manager


def init_db(database_url: Optional[str] = None) -> DatabaseManager:
    """Initialize the database manager (call once at startup)."""
    global _manager
    _manager = DatabaseManager(database_url)
    return _manager


def get_engine():
    """Get the SQLAlchemy engine."""
    return get_db_manager().engine


def get_session():
    """Get a new database session."""
    return get_db_manager().session()
