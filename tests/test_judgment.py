"""
Tests for the deterministic pre-action precheck (xmemory/judgment.py).

AC (card ff245026): "Precheck pre-action determinista: <100ms, avisa si se va a
reintentar un approach que ya falló."
"""

import statistics
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from xmemory.events import MemoryEvent
from xmemory.judgment import (
    CHURN_WINDOW_COMMITS,
    FAILED_ATTEMPT_BLOCK_COUNT,
    HIGH_CHURN_THRESHOLD,
    RECENT_DAYS,
    precheck,
)


def ev(outcome="failed", files=None, age_days=0, summary="attempt") -> MemoryEvent:
    e = MemoryEvent(
        type="fix",
        summary=summary,
        outcome=outcome,
        issue_id="ISSUE-1",
        files=files or ["src/foo.py"],
        source="agent",
    )
    e.id = str(uuid.uuid4())
    e.timestamp = datetime.now(timezone.utc) - timedelta(days=age_days)
    return e


class FakeStore:
    """In-memory EventStore stand-in; records the queried window."""

    def __init__(self, events):
        self.events = events
        self.queried_days = None

    def recent_events(self, days=30):
        self.queried_days = days
        return list(self.events)


class TestFailedAttemptWarning:
    def test_warns_when_retrying_a_previously_failed_approach(self):
        failed = ev(outcome="failed", files=["src/foo.py"])
        result = precheck(FakeStore([failed]), ["src/foo.py"])

        assert result.ok  # warn-level does not block
        assert len(result.warnings) == 1
        w = result.warnings[0]
        assert w.code == "failed_attempt"
        assert w.file == "src/foo.py"
        assert w.level == "warn"
        assert w.event_refs == [failed.id]

    def test_no_warning_for_files_never_failed(self):
        failed = ev(files=["src/foo.py"])
        result = precheck(FakeStore([failed]), ["src/other.py"])

        assert result.warnings == []
        assert result.ok

    def test_block_level_after_three_failed_attempts(self):
        failures = [ev(files=["src/foo.py"], summary=f"attempt {i}") for i in range(3)]
        result = precheck(FakeStore(failures), ["src/foo.py"], level="block")

        assert not result.ok
        assert any(w.level == "block" and w.code == "failed_attempt" for w in result.warnings)
        block = [w for w in result.warnings if w.level == "block"][0]
        assert len(block.event_refs) == FAILED_ATTEMPT_BLOCK_COUNT

    def test_three_failures_stay_warn_at_default_level(self):
        failures = [ev(files=["src/foo.py"], summary=f"attempt {i}") for i in range(3)]
        result = precheck(FakeStore(failures), ["src/foo.py"])

        assert result.ok
        assert all(w.level == "warn" for w in result.warnings)

    def test_worked_and_partial_outcomes_do_not_warn(self):
        store = FakeStore([ev(outcome="worked"), ev(outcome="partial")])
        result = precheck(store, ["src/foo.py"])

        assert result.warnings == []

    def test_superseded_failure_is_retired_and_does_not_warn(self):
        failed = ev(files=["src/foo.py"])
        fixed = ev(outcome="worked", files=["src/foo.py"])
        fixed.supersedes = failed.id

        result = precheck(FakeStore([fixed, failed]), ["src/foo.py"])

        assert result.warnings == []


class TestChurnWarning:
    def _churny_store(self, n, file="src/foo.py"):
        return FakeStore([ev(outcome="worked", files=[file], summary=f"t{i}") for i in range(n)])

    def test_warns_on_high_churn_within_window(self):
        result = precheck(self._churny_store(HIGH_CHURN_THRESHOLD), ["src/foo.py"])

        assert any(w.code == "churn" and w.level == "warn" for w in result.warnings)

    def test_churn_requires_threshold_events_in_window(self):
        result = precheck(self._churny_store(HIGH_CHURN_THRESHOLD - 1), ["src/foo.py"])

        assert not [w for w in result.warnings if w.code == "churn"]

    def test_churn_window_counts_only_recent_events(self):
        # 4 churny events, but pushed outside the window by 7 newer events
        # touching other files.
        churn = [ev(outcome="worked", files=["src/foo.py"], summary=f"c{i}") for i in range(4)]
        newer = [
            ev(outcome="worked", files=["src/other.py"], summary=f"n{i}")
            for i in range(CHURN_WINDOW_COMMITS)
        ]
        result = precheck(FakeStore(newer + churn), ["src/foo.py"])

        assert not [w for w in result.warnings if w.code == "churn"]


class TestDeterminismAndContract:
    def test_queries_only_the_recent_window(self):
        store = FakeStore([])
        precheck(store, ["a.py"])

        assert store.queried_days == RECENT_DAYS

    def test_same_input_produces_identical_output(self):
        store = FakeStore([ev(files=["src/foo.py"]), ev(outcome="worked", files=["src/foo.py"])])
        r1 = precheck(store, ["src/foo.py"])
        r2 = precheck(store, ["src/foo.py"])

        assert [w.to_tuple() for w in r1.warnings] == [w.to_tuple() for w in r2.warnings]
        assert r1.ok == r2.ok
        assert r1.checked_files == r2.checked_files
        assert r1.events_scanned == r2.events_scanned

    def test_result_carries_metrics(self):
        store = FakeStore([ev(files=["a.py"]), ev(files=["b.py"])])
        result = precheck(store, ["a.py", "b.py", "a.py"])

        assert result.checked_files == ["a.py", "b.py"]  # deduped, order kept
        assert result.events_scanned == 2
        assert result.elapsed_ms >= 0

    def test_empty_files_is_ok_with_no_warnings(self):
        result = precheck(FakeStore([ev()]), [])

        assert result.ok
        assert result.warnings == []
        assert result.checked_files == []


class TestPerformance:
    def test_p95_under_100ms_with_thousands_of_events(self):
        """AC: precheck must complete in <100ms (measured on the deterministic
        matching engine over 5000 loaded events, 20 files)."""

        def make_store():
            files = [f"src/mod{i}.py" for i in range(200)]
            events = []
            for i in range(5000):
                e = MemoryEvent(
                    type="feature",
                    summary=f"attempt {i} on something",
                    outcome="failed" if i % 2 == 0 else "worked",
                    issue_id=f"ISSUE-{i % 50}",
                    files=[files[i % 200], files[(i * 7) % 200]],
                    source="agent",
                )
                e.id = str(uuid.uuid4())
                e.timestamp = datetime.now(timezone.utc) - timedelta(minutes=i)
                events.append(e)
            return FakeStore(events)

        wanted = [f"src/mod{i}.py" for i in range(20)]
        store = make_store()
        # warmup (first call may pay lazy imports / allocator growth)
        precheck(store, wanted)

        samples_ms = []
        for _ in range(20):
            result = precheck(store, wanted)
            samples_ms.append(result.elapsed_ms)

        p95 = statistics.quantiles(samples_ms, n=20)[18]  # 95th percentile
        assert p95 < 100, f"p95 {p95:.1f}ms exceeds the 100ms budget"
        assert result.events_scanned == 5000
