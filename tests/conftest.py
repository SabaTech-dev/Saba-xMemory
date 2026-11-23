"""
Pytest fixtures for xMemory tests.
"""

import shutil
import subprocess
from pathlib import Path
from typing import Dict, Any
from unittest.mock import MagicMock

import pytest

# Ephemeral integration database (created/dropped per session; isolated from
# other services' databases on the local PostgreSQL instance).
F3_DB_NAME = "xmemory_f3_smoke"
F3_DB_URL = f"postgresql://joker@/{F3_DB_NAME}?host=/var/run/postgresql"


def _sudo_psql(db: str, sql: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "sudo",
            "-n",
            "-u",
            "postgres",
            "psql",
            "-d",
            db,
            "-v",
            "ON_ERROR_STOP=1",
            "-At",
            "-c",
            sql,
        ],
        capture_output=True,
        text=True,
        check=check,
    )


@pytest.fixture(scope="session")
def f3_db_url():
    """Ephemeral PostgreSQL database with the full schema applied.

    Skips the tests that use it when the local integration setup (psql +
    passwordless sudo -u postgres) is not available, so the suite stays
    green on machines without a database.
    """
    if not (shutil.which("sudo") and shutil.which("psql")):
        pytest.skip("psql/sudo not available for integration database")
    probe = subprocess.run(
        ["sudo", "-n", "-u", "postgres", "psql", "-At", "-c", "select 1"],
        capture_output=True,
    )
    if probe.returncode != 0:
        pytest.skip("no passwordless sudo -u postgres access for integration database")

    schema_path = Path(__file__).resolve().parent.parent / "sql" / "schema.sql"
    try:
        # template0 sidesteps the host's collation-version mismatch.
        _sudo_psql("postgres", f"DROP DATABASE IF EXISTS {F3_DB_NAME}")
        _sudo_psql(
            "postgres",
            f"CREATE DATABASE {F3_DB_NAME} OWNER joker TEMPLATE template0",
        )
        # Schema is applied as superuser (CREATE EXTENSION) via stdin: the
        # postgres OS user cannot read files under /home/joker.
        subprocess.run(
            [
                "sudo",
                "-n",
                "-u",
                "postgres",
                "psql",
                "-d",
                F3_DB_NAME,
                "-v",
                "ON_ERROR_STOP=1",
                "-f",
                "-",
            ],
            input=schema_path.read_text(),
            capture_output=True,
            text=True,
            check=True,
        )
        _sudo_psql(
            F3_DB_NAME,
            "GRANT ALL ON ALL TABLES IN SCHEMA public TO joker; "
            "GRANT ALL ON ALL SEQUENCES IN SCHEMA public TO joker",
        )
        yield F3_DB_URL
    finally:
        _sudo_psql("postgres", f"DROP DATABASE IF EXISTS {F3_DB_NAME} WITH (FORCE)", check=False)


@pytest.fixture(autouse=True)
def _no_ambient_embedding_provider(monkeypatch):
    """Tests must never depend on ambient credentials: disable the embedding
    provider auto-detect chain unless a test sets it explicitly."""
    monkeypatch.setenv("XMEMORY_EMBEDDING_PROVIDER", "none")


@pytest.fixture
def sample_memory() -> Dict[str, Any]:
    """Sample memory unit for testing."""
    return {
        "id": "550e8400-e29b-41d4-a716-446655440000",
        "content": "The user asked about database schema optimization for PostgreSQL.",
        "embedding": [0.1] * 1536,  # Mock embedding
        "confidence": 0.85,
        "bank_id": "test_agent",
        "created_at": "2024-01-01T00:00:00Z",
        "archived_at": None,
    }


@pytest.fixture
def sample_memory_low_confidence() -> Dict[str, Any]:
    """Sample memory with low confidence."""
    return {
        "id": "550e8400-e29b-41d4-a716-446655440001",
        "content": "The user asked about database schema optimization for PostgreSQL.",
        "embedding": [0.1] * 1536,
        "confidence": 0.45,
        "bank_id": "test_agent",
        "created_at": "2024-01-01T00:00:00Z",
        "archived_at": None,
    }


@pytest.fixture
def sample_duplicate_memory() -> Dict[str, Any]:
    """Sample memory that is duplicate of sample_memory."""
    return {
        "id": "550e8400-e29b-41d4-a716-446655440002",
        "content": "The user asked about database schema optimization for PostgreSQL.",
        "embedding": [0.1] * 1536,
        "confidence": 0.87,
        "bank_id": "test_agent",
        "created_at": "2024-01-01T01:00:00Z",
        "archived_at": None,
    }


@pytest.fixture
def sample_link() -> Dict[str, Any]:
    """Sample knowledge graph link."""
    return {
        "id": "660e8400-e29b-41d4-a716-446655440000",
        "source_id": "550e8400-e29b-41d4-a716-446655440000",
        "target_id": "550e8400-e29b-41d4-a716-446655440001",
        "link_type": "entity",
        "confidence": 0.9,
    }


@pytest.fixture
def mock_db_connection():
    """Mock database connection."""
    mock_conn = MagicMock()
    mock_cursor = mock_conn.cursor.return_value
    mock_cursor.fetchall.return_value = []
    mock_cursor.fetchone.return_value = None
    return mock_conn
