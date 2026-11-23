"""
Tests for typed agent events (fix/feature/decision) — event-sourced, append-only.
"""

import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from xmemory.events import (
    EVENT_SOURCES,
    EVENT_TYPES,
    OUTCOMES,
    EventStore,
    MemoryEvent,
    active_events,
    superseded_ids,
)


def make_event(**overrides) -> MemoryEvent:
    base = dict(
        type="fix",
        summary="Reverted retry loop in sync job",
        outcome="failed",
        issue_id="ISSUE-42",
        files=["xmemory/sync.py"],
        source="agent",
    )
    base.update(overrides)
    return MemoryEvent(**base)


@pytest.fixture
def db(mock_db_connection):
    """mock_db_connection with a ``with conn.cursor()``-compatible cursor."""
    cur = mock_db_connection.cursor.return_value
    cur.__enter__.return_value = cur
    cur.__exit__.return_value = False
    return mock_db_connection


class TestMemoryEventSchema:
    def test_accepts_all_card_event_types(self):
        for type_ in EVENT_TYPES:
            assert make_event(type=type_).type == type_

    def test_card_requires_exactly_fix_feature_decision(self):
        assert set(EVENT_TYPES) == {"fix", "feature", "decision"}

    def test_accepts_all_outcomes(self):
        for outcome in OUTCOMES:
            assert make_event(outcome=outcome).outcome == outcome

    def test_rejects_unknown_type(self):
        with pytest.raises(ValueError, match="type"):
            make_event(type="gossip")

    def test_rejects_unknown_outcome(self):
        with pytest.raises(ValueError, match="outcome"):
            make_event(outcome="exploded")

    def test_rejects_unknown_source(self):
        with pytest.raises(ValueError, match="source"):
            make_event(source="dream")

    def test_rejects_empty_summary(self):
        with pytest.raises(ValueError, match="summary"):
            make_event(summary="   ")

    def test_defaults_are_sane(self):
        ev = MemoryEvent(type="fix", summary="s", outcome="worked")
        assert ev.issue_id == ""
        assert ev.files == []
        assert ev.supersedes == ""
        assert ev.memory_ids == []
        assert ev.source == "agent"
        assert ev.git_commit == ""
        assert ev.id == ""
        assert ev.timestamp is None

    def test_citation_of_memory_units_is_optional_list(self):
        ev = make_event(memory_ids=["550e8400-e29b-41d4-a716-446655440000"])
        assert ev.memory_ids == ["550e8400-e29b-41d4-a716-446655440000"]


class TestEventStoreAppend:
    def test_record_inserts_and_returns_stored_event(self, db):
        ev_id = str(uuid.uuid4())
        ts = datetime(2026, 11, 23, 12, 0, tzinfo=timezone.utc)
        cur = db.cursor.return_value
        cur.fetchone.return_value = (ev_id, ts)

        store = EventStore(bank_id="agent-x", conn=db)
        stored = store.record(make_event())

        cur.execute.assert_called_once()
        sql = cur.execute.call_args.args[0]
        assert "INSERT INTO memory_events" in sql
        assert "UPDATE" not in sql and "DELETE" not in sql  # append-only
        assert stored.id == ev_id
        assert stored.timestamp == ts

    def test_record_returns_event_bank_scoped(self, db):
        cur = db.cursor.return_value
        cur.fetchone.return_value = (str(uuid.uuid4()), datetime.now(timezone.utc))

        store = EventStore(bank_id="agent-x", conn=db)
        stored = store.record(make_event())

        params = cur.execute.call_args.args[1]
        assert params[0] == "agent-x"
        assert stored.bank_id == "agent-x"

    def test_record_carries_retirement_pointer(self, db):
        cur = db.cursor.return_value
        cur.fetchone.return_value = (str(uuid.uuid4()), datetime.now(timezone.utc))
        old_id = str(uuid.uuid4())

        store = EventStore(bank_id="agent-x", conn=db)
        store.record(make_event(supersedes=old_id))

        params = cur.execute.call_args.args[1]
        assert uuid.UUID(old_id) in params  # native UUID for the UUID column

    def test_ensure_table_is_idempotent_ddl(self, db):
        store = EventStore(bank_id="agent-x", conn=db)
        store.ensure_table()

        cur = db.cursor.return_value
        all_sql = " ".join(str(c.args[0]) for c in cur.execute.call_args_list)
        assert "CREATE TABLE IF NOT EXISTS memory_events" in all_sql
        assert "CREATE INDEX IF NOT EXISTS" in all_sql


class TestEventStoreRead:
    def _rows(self, n=3):
        now = datetime.now(timezone.utc)
        return [
            (
                str(uuid.uuid4()),
                "agent-x",
                "fix" if i % 2 == 0 else "feature",
                f"summary {i}",
                "failed" if i % 2 == 0 else "worked",
                f"ISSUE-{i}",
                [f"file{i}.py"],
                None,
                [],
                "agent",
                "",
                now - timedelta(days=i),
            )
            for i in range(n)
        ]

    def test_list_events_maps_rows_to_events(self, db):
        cur = db.cursor.return_value
        cur.fetchall.return_value = self._rows(3)

        store = EventStore(bank_id="agent-x", conn=db)
        events = store.list_events()

        assert len(events) == 3
        assert all(isinstance(e, MemoryEvent) for e in events)
        assert events[0].type == "fix"
        assert events[0].outcome == "failed"
        assert events[0].files == ["file0.py"]
        assert events[0].timestamp is not None

    def test_list_events_filters_by_type(self, db):
        cur = db.cursor.return_value
        cur.fetchall.return_value = []

        store = EventStore(bank_id="agent-x", conn=db)
        store.list_events(type="decision")

        sql, params = cur.execute.call_args.args
        assert "type = %s" in sql
        assert params.count("decision") == 1

    def test_list_events_filters_by_issue_id(self, db):
        cur = db.cursor.return_value
        cur.fetchall.return_value = []

        store = EventStore(bank_id="agent-x", conn=db)
        store.list_events(issue_id="ISSUE-42")

        sql, params = cur.execute.call_args.args
        assert "issue_id = %s" in sql
        assert "ISSUE-42" in params

    def test_recent_events_queries_indexed_window(self, db):
        cur = db.cursor.return_value
        cur.fetchall.return_value = self._rows(2)

        store = EventStore(bank_id="agent-x", conn=db)
        events = store.recent_events(days=30)

        sql = cur.execute.call_args.args[0]
        assert "bank_id = %s" in sql
        assert "timestamp >=" in sql
        assert len(events) == 2


class TestSupersedesResolution:
    def test_superseded_ids_resolved_at_read(self):
        old = make_event()
        old.id = str(uuid.uuid4())
        new = make_event(outcome="worked", supersedes=old.id)
        new.id = str(uuid.uuid4())

        assert superseded_ids([old, new]) == {old.id}

    def test_active_events_drop_retired_ones(self):
        old = make_event()
        old.id = str(uuid.uuid4())
        new = make_event(outcome="worked", supersedes=old.id)
        new.id = str(uuid.uuid4())

        active = active_events([old, new])

        assert [e.id for e in active] == [new.id]


class TestJsonlExport:
    def test_export_jsonl_writes_one_json_object_per_line(self, tmp_path, db):
        cur = db.cursor.return_value
        cur.fetchall.return_value = self_rows = TestEventStoreRead()._rows(3)

        store = EventStore(bank_id="agent-x", conn=db)
        out = tmp_path / "events.jsonl"
        count = store.export_jsonl(out)

        assert count == 3
        lines = out.read_text().splitlines()
        assert len(lines) == 3
        parsed = [json.loads(line) for line in lines]
        assert parsed[0]["type"] == "fix"
        assert parsed[0]["summary"] == "summary 0"
        assert len(parsed[0]["files"]) == 1
        assert len(self_rows) == 3  # source untouched (append-only log intact)


class TestSourceValues:
    def test_sources_match_design(self):
        assert set(EVENT_SOURCES) == {"agent", "git_post_commit", "git_post_merge", "manual"}


class TestEventStoreIntegration:
    """Roundtrip against a real PostgreSQL (skipped without local setup)."""

    def test_record_list_recent_roundtrip(self, f3_db_url):
        from xmemory.bank import MemoryBank

        bank_id = "f3-it-events"
        MemoryBank(bank_id=bank_id, db_url=f3_db_url).ensure_bank()
        store = EventStore(bank_id=bank_id, db_url=f3_db_url)
        store.ensure_table()

        failed = store.record(
            make_event(summary="Retried sync via polling; made latency worse", outcome="failed")
        )
        worked = store.record(
            make_event(
                summary="Switched sync to webhook push",
                outcome="worked",
                supersedes=failed.id,
            )
        )

        assert failed.id and failed.timestamp is not None
        assert worked.supersedes == failed.id

        listed = store.list_events(type="fix")
        assert [e.id for e in listed] == [worked.id, failed.id]  # newest first

        active = active_events(store.list_events())
        assert [e.id for e in active] == [worked.id]  # supersedes resolved at read

        recent = store.recent_events(days=30)
        assert len(recent) == 2

        worked_twice = store.record(
            make_event(summary="Webhook push stable in prod", outcome="worked")
        )
        assert worked_twice.id not in superseded_ids(store.list_events())

    def test_export_jsonl_roundtrip(self, f3_db_url, tmp_path):
        from xmemory.bank import MemoryBank

        bank_id = "f3-it-export"
        MemoryBank(bank_id=bank_id, db_url=f3_db_url).ensure_bank()
        store = EventStore(bank_id=bank_id, db_url=f3_db_url)
        store.ensure_table()
        store.record(make_event(issue_id="ISSUE-7", files=["a.py", "b.py"]))

        out = tmp_path / "events.jsonl"
        count = store.export_jsonl(out)
        assert count == 1
        data = json.loads(out.read_text().splitlines()[0])
        assert data["issue_id"] == "ISSUE-7"
        assert data["files"] == ["a.py", "b.py"]
