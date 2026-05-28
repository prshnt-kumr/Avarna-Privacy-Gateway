"""
Database CLI Tool
==================
Command-line interface for database setup and management.

Usage:
    # Create all tables
    python -m gateway.db.cli setup --db-url "postgresql://user:pass@host:5432/dbname"
    python -m gateway.db.cli setup --db-url "mysql+pymysql://user:pass@host:3306/dbname"
    python -m gateway.db.cli setup --db-url "sqlite:///./gateway.db"

    # Check database status
    python -m gateway.db.cli status --db-url "..."

    # Drop all tables (DANGEROUS)
    python -m gateway.db.cli drop --db-url "..." --confirm
"""

import argparse
import sys
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def cmd_setup(args):
    """Create all database tables."""
    from .engine import DatabaseManager

    logger.info("Connecting to database...")
    db = DatabaseManager(args.db_url)

    if not db.is_available:
        logger.error("Cannot connect to database. Check your connection string.")
        sys.exit(1)

    logger.info("Creating tables...")
    db.create_tables()
    logger.info("All tables created successfully on %s.", db.db_type)

    # Verify by listing tables
    from .models import Base
    table_names = list(Base.metadata.tables.keys())
    logger.info("Tables: %s", ", ".join(table_names))
    db.close()


def cmd_status(args):
    """Check database connectivity and table status."""
    from .engine import DatabaseManager

    db = DatabaseManager(args.db_url)

    if not db.is_available:
        logger.error("Database is NOT reachable.")
        sys.exit(1)

    health = db.health_check()
    logger.info("Database: %s", health.get("database"))
    logger.info("Type: %s", health.get("type"))

    # Check which tables exist
    from sqlalchemy import inspect
    inspector = inspect(db.engine)
    existing = inspector.get_table_names()
    from .models import Base
    expected = list(Base.metadata.tables.keys())

    for table in expected:
        status = "EXISTS" if table in existing else "MISSING"
        logger.info("  %s: %s", table, status)

    missing = [t for t in expected if t not in existing]
    if missing:
        logger.warning("Missing tables: %s. Run 'setup' to create them.", ", ".join(missing))
    else:
        logger.info("All tables present.")

    db.close()


def cmd_drop(args):
    """Drop all database tables."""
    if not args.confirm:
        logger.error("This will DELETE ALL DATA. Add --confirm to proceed.")
        sys.exit(1)

    from .engine import DatabaseManager

    db = DatabaseManager(args.db_url)
    if not db.is_available:
        logger.error("Cannot connect to database.")
        sys.exit(1)

    logger.warning("Dropping ALL tables...")
    db.drop_tables()
    logger.warning("All tables dropped.")
    db.close()


def main():
    parser = argparse.ArgumentParser(
        description="Avarana Privacy Gateway — Database Management"
    )
    parser.add_argument(
        "--db-url",
        required=True,
        help="Database connection string (e.g., postgresql://user:pass@host:5432/db)",
    )

    subparsers = parser.add_subparsers(dest="command", help="Command")

    subparsers.add_parser("setup", help="Create all database tables")
    subparsers.add_parser("status", help="Check database status")

    drop_parser = subparsers.add_parser("drop", help="Drop all tables (DANGEROUS)")
    drop_parser.add_argument("--confirm", action="store_true", help="Confirm destructive operation")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    commands = {
        "setup": cmd_setup,
        "status": cmd_status,
        "drop": cmd_drop,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
