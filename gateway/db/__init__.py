"""
Database Abstraction Layer
===========================
Database-agnostic persistence using SQLAlchemy.
Supports PostgreSQL, MySQL, SQL Server, Oracle, SQLite — any database
the customer already runs. Configured via a single connection string.
"""

from .engine import get_engine, get_session, init_db, DatabaseManager
from .models import (
    Base,
    VaultSessionModel,
    VaultAuditLogModel,
    TokenRegistryModel,
    APIKeyModel,
    AgentSessionModel,
    ClassificationCacheModel,
)

__all__ = [
    "get_engine",
    "get_session",
    "init_db",
    "DatabaseManager",
    "Base",
    "VaultSessionModel",
    "VaultAuditLogModel",
    "TokenRegistryModel",
    "APIKeyModel",
    "AgentSessionModel",
    "ClassificationCacheModel",
]
