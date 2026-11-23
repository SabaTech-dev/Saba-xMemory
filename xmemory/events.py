"""
Typed agent events (fix/feature/decision) — event-sourced, append-only store.

Design: docs/design-projectmem-port.md (P1 schema + P2 store). The event log is
append-only: retirement happens via the ``supersedes`` pointer, resolved at read
time (``superseded_ids`` / ``active_events``); rows are never UPDATEd or DELETEd.
Events are not embedded — reading them is deterministic replay at zero vector cost.
"""

from __future__ import annotations

import json
import os
import uuid as uuid_mod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import psycopg

# Event taxonomy required by the F3 card: fix / feature / decision.
EVENT_TYPES = ("fix", "feature", "decision")

# Outcome of the approach the event records (design P1, projectmem-compatible).
OUTCOMES = ("worked", "failed", "partial")

# Where the event came from (design P1: simplified capture_source).
EVENT_SOURCES = ("agent", "git_post_commit", "git_post_merge", "manual")

_SELECT_COLUMNS = (
    "id, bank_id, type, summary, outcome, issue_id, files, supersedes, "
    "memory_ids, source, git_commit, timestamp"
)

_EVENTS_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS memory_events (
    id         UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    bank_id    TEXT NOT NULL REFERENCES banks(bank_id) ON DELETE CASCADE,
    type       TEXT NOT NULL CHECK (type IN ('fix', 'feature', 'decision')),
    summary    TEXT NOT NULL,
    outcome    TEXT NOT NULL CHECK (outcome IN ('worked', 'failed', 'partial')),
    issue_id   TEXT DEFAULT '',
    files      TEXT[] DEFAULT '{}',
    supersedes UUID,
    memory_ids TEXT[] DEFAULT '{}',
    source     TEXT DEFAULT 'agent'
        CHECK (source IN ('agent', 'git_post_commit', 'git_post_merge', 'manual')),
    git_commit TEXT DEFAULT '',
    timestamp  TIMESTAMPTZ DEFAULT NOW()
)
"""

_EVENTS_INDEX_DDL = """
CREATE INDEX IF NOT EXISTS idx_events_bank_ts
    ON memory_events(bank_id, timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_events_bank_type
    ON memory_events(bank_id, type);
CREATE INDEX IF NOT EXISTS idx_events_bank_outcome
    ON memory_events(bank_id, outcome)
"""


@dataclass
class MemoryEvent:
    """A typed entry in the agent's event log.

    ``issue_id`` groups attempts (including failed ones) that address the same
    problem; ``supersedes`` points at the event this one retires (resolved at
    read, never rewritten); ``memory_ids`` optionally cites memory units as
    semantic evidence.
    """

    type: str
    summary: str
    outcome: str
    issue_id: str = ""
    files: list[str] = field(default_factory=list)
    supersedes: str = ""
    memory_ids: list[str] = field(default_factory=list)
    source: str = "agent"
    git_commit: str = ""
    id: str = ""
    bank_id: str = ""
    timestamp: Optional[datetime] = None

    def __post_init__(self) -> None:
        if self.type not in EVENT_TYPES:
            raise ValueError(f"invalid event type {self.type!r}: must be one of {EVENT_TYPES}")
        if self.outcome not in OUTCOMES:
            raise ValueError(f"invalid outcome {self.outcome!r}: must be one of {OUTCOMES}")
        if self.source not in EVENT_SOURCES:
            raise ValueError(f"invalid source {self.source!r}: must be one of {EVENT_SOURCES}")
        if not self.summary or not self.summary.strip():
            raise ValueError("event summary must be a non-empty string")
        self.files = list(self.files)
        self.memory_ids = list(self.memory_ids)

    def to_dict(self) -> dict:
        """JSON-safe projection (also the JSONL export shape)."""
        return {
            "id": self.id,
            "bank_id": self.bank_id,
            "type": self.type,
            "summary": self.summary,
            "outcome": self.outcome,
            "issue_id": self.issue_id,
            "files": list(self.files),
            "supersedes": self.supersedes or None,
            "memory_ids": list(self.memory_ids),
            "source": self.source,
            "git_commit": self.git_commit,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
        }


def _row_to_event(row: tuple) -> MemoryEvent:
    return MemoryEvent(
        id=str(row[0]),
        bank_id=row[1],
        type=row[2],
        summary=row[3],
        outcome=row[4],
        issue_id=row[5] or "",
        files=list(row[6] or []),
        supersedes=str(row[7]) if row[7] else "",
        memory_ids=[str(m) for m in (row[8] or [])],
        source=row[9] or "agent",
        git_commit=row[10] or "",
        timestamp=row[11],
    )


def superseded_ids(events: list[MemoryEvent]) -> set[str]:
    """IDs retired by a supersedes pointer, resolved at read time."""
    return {e.supersedes for e in events if e.supersedes}


def active_events(events: list[MemoryEvent]) -> list[MemoryEvent]:
    """Events that are not retired by any supersedes pointer (read-time view)."""
    retired = superseded_ids(events)
    return [e for e in events if e.id not in retired]


class EventStore:
    """Append-only event store for one bank, backed by the ``memory_events`` table.

    Usage:
        store = EventStore(bank_id="my-agent", db_url="postgresql://...")
        store.record(MemoryEvent(type="fix", summary="...", outcome="failed",
                                 files=["src/foo.py"]))
    """

    def __init__(
        self,
        bank_id: str,
        db_url: Optional[str] = None,
        conn: Optional[psycopg.Connection] = None,
    ):
        self.bank_id = bank_id
        self.db_url = db_url or os.environ.get("XMEMORY_DB_URL", "")
        self._conn = conn
        # Only connections opened by the store itself are reconnected when
        # closed; an injected connection is managed by its owner (tests,
        # callers pooling connections).
        self._owns_conn = conn is None

    def _get_conn(self) -> psycopg.Connection:
        if self._conn is None or (self._owns_conn and self._conn.closed):
            self._conn = psycopg.connect(self.db_url, autocommit=True)
            self._owns_conn = True
        return self._conn

    def close(self) -> None:
        if self._conn and not getattr(self._conn, "closed", False):
            self._conn.close()

    def ensure_table(self) -> None:
        """Create the events table and indexes if missing (idempotent)."""
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(_EVENTS_TABLE_DDL)
            cur.execute(_EVENTS_INDEX_DDL)

    def record(self, event: MemoryEvent) -> MemoryEvent:
        """Append one event; returns it with the stored id and timestamp."""
        conn = self._get_conn()
        supersedes = uuid_mod.UUID(event.supersedes) if event.supersedes else None
        with conn.cursor() as cur:
            cur.execute(
                f"""
                INSERT INTO memory_events (
                    bank_id, type, summary, outcome, issue_id, files,
                    supersedes, memory_ids, source, git_commit
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id, timestamp
                """,
                (
                    self.bank_id,
                    event.type,
                    event.summary,
                    event.outcome,
                    event.issue_id,
                    event.files,
                    supersedes,
                    event.memory_ids,
                    event.source,
                    event.git_commit,
                ),
            )
            row = cur.fetchone()

        stored = MemoryEvent(
            type=event.type,
            summary=event.summary,
            outcome=event.outcome,
            issue_id=event.issue_id,
            files=list(event.files),
            supersedes=event.supersedes,
            memory_ids=list(event.memory_ids),
            source=event.source,
            git_commit=event.git_commit,
            id=str(row[0]),
            bank_id=self.bank_id,
            timestamp=row[1],
        )
        return stored

    def list_events(
        self,
        type: Optional[str] = None,
        issue_id: Optional[str] = None,
        limit: int = 100,
    ) -> list[MemoryEvent]:
        """List events, newest first, optionally filtered by type and issue_id."""
        conn = self._get_conn()
        filters = ["bank_id = %s"]
        params: list = [self.bank_id]
        if type:
            filters.append("type = %s")
            params.append(type)
        if issue_id:
            filters.append("issue_id = %s")
            params.append(issue_id)
        where = " AND ".join(filters)
        params.append(limit)

        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT {_SELECT_COLUMNS}
                FROM memory_events
                WHERE {where}
                ORDER BY timestamp DESC
                LIMIT %s
                """,
                params,
            )
            return [_row_to_event(r) for r in cur.fetchall()]

    def recent_events(self, days: int = 30) -> list[MemoryEvent]:
        """Events newer than ``days`` days (uses the (bank_id, timestamp) index)."""
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT {_SELECT_COLUMNS}
                FROM memory_events
                WHERE bank_id = %s AND timestamp >= NOW() - (%s || ' days')::interval
                ORDER BY timestamp DESC
                """,
                (self.bank_id, days),
            )
            return [_row_to_event(r) for r in cur.fetchall()]

    def export_jsonl(self, path) -> int:
        """Export the bank's full event log as JSONL (git-friendly copy).

        Postgres remains the source of truth; the export is a projection.
        Returns the number of exported events.
        """
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT {_SELECT_COLUMNS} FROM memory_events WHERE bank_id = %s "
                "ORDER BY timestamp ASC",
                (self.bank_id,),
            )
            rows = cur.fetchall()

        events = [_row_to_event(r) for r in rows]
        with open(path, "w", encoding="utf-8") as fh:
            for ev in events:
                fh.write(json.dumps(ev.to_dict(), ensure_ascii=False) + "\n")
        return len(events)
