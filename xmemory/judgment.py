"""
Deterministic pre-action judgment (design: docs/design-projectmem-port.md P3).

``precheck`` warns when the agent is about to retry an approach that already
failed on the same files. It is fully deterministic — no LLM, no network, no
embeddings: one indexed query over the bank's recent events plus in-memory
matching, engineered to stay under 100ms with thousands of events.

Thresholds follow the design port:
    RECENT_DAYS=30, FAILED_ATTEMPT_BLOCK_COUNT=3, HIGH_CHURN_THRESHOLD=4,
    CHURN_WINDOW_COMMITS=7 (adapted: the window is the bank's 7 most recent
    events, since git parsing stays outside the package — hooks provide files).
"""

from __future__ import annotations

import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional, Protocol

from xmemory.events import MemoryEvent, active_events

# Events older than this are not consulted (design P3).
RECENT_DAYS = 30

# Failed attempts on the same file at or above this count escalate to block
# when level="block" (design P3).
FAILED_ATTEMPT_BLOCK_COUNT = 3

# Appearances of a file within the churn window at or above this count raise
# a churn warning (design P3).
HIGH_CHURN_THRESHOLD = 4

# Churn window size, in events (the repo-history "commits" window adapted to
# the event log; design P3).
CHURN_WINDOW_COMMITS = 7


class _EventSource(Protocol):
    """What precheck needs from an EventStore (kept minimal for tests)."""

    def recent_events(self, days: int = 30) -> list[MemoryEvent]: ...


@dataclass
class PrecheckWarning:
    code: str  # "failed_attempt" | "churn"
    file: str
    level: str  # "warn" | "block"
    message: str
    event_refs: list[str] = field(default_factory=list)

    def to_tuple(self):
        return (self.code, self.file, self.level, self.message, tuple(self.event_refs))


@dataclass
class PrecheckResult:
    ok: bool
    warnings: list[PrecheckWarning] = field(default_factory=list)
    checked_files: list[str] = field(default_factory=list)
    events_scanned: int = 0
    elapsed_ms: float = 0.0


def _sort_key(e: MemoryEvent) -> datetime:
    return e.timestamp or datetime(1970, 1, 1, tzinfo=timezone.utc)


def precheck(
    store: _EventSource,
    files: list[str],
    level: str = "warn",
) -> PrecheckResult:
    """Check ``files`` against the bank's recent event log before acting.

    Args:
        store: an EventStore (or anything exposing ``recent_events(days)``).
        files: the files the next action intends to touch.
        level: escalation policy — "warn" only ever warns; "block" marks
            ``FAILED_ATTEMPT_BLOCK_COUNT``+ failures on one file as a block
            (``result.ok`` becomes False).

    Returns a :class:`PrecheckResult`; ``ok`` is False only when a block-level
    warning fired. Same inputs always produce the same output.
    """
    start = time.perf_counter()

    # Dedupe while preserving order; drop empties.
    checked = [f for f in dict.fromkeys(files) if f]
    wanted = set(checked)

    events = sorted(
        active_events(store.recent_events(days=RECENT_DAYS)), key=_sort_key, reverse=True
    )

    failed_by_file: dict[str, list[MemoryEvent]] = {}
    for e in events:
        if e.outcome != "failed":
            continue
        for f in e.files:
            if f in wanted:
                failed_by_file.setdefault(f, []).append(e)

    warnings: list[PrecheckWarning] = []
    for f in checked:
        failures = failed_by_file.get(f, [])
        if not failures:
            continue
        refs = [e.id for e in failures]
        if level == "block" and len(failures) >= FAILED_ATTEMPT_BLOCK_COUNT:
            warnings.append(
                PrecheckWarning(
                    code="failed_attempt",
                    file=f,
                    level="block",
                    message=(
                        f"{len(failures)} failed attempts already recorded on {f}; "
                        "this approach failed before — change approach before retrying"
                    ),
                    event_refs=refs,
                )
            )
        else:
            warnings.append(
                PrecheckWarning(
                    code="failed_attempt",
                    file=f,
                    level="warn",
                    message=(
                        f"previously failed attempt on {f} "
                        f"({len(failures)}x): retrying the same approach"
                    ),
                    event_refs=refs,
                )
            )

    # Churn: count file appearances inside the most recent events window.
    window = events[:CHURN_WINDOW_COMMITS]
    churn_counts = Counter(f for e in window for f in e.files if f in wanted)
    for f in checked:
        if churn_counts.get(f, 0) >= HIGH_CHURN_THRESHOLD:
            warnings.append(
                PrecheckWarning(
                    code="churn",
                    file=f,
                    level="warn",
                    message=(
                        f"high churn: {churn_counts[f]} events touched {f} within the "
                        f"last {CHURN_WINDOW_COMMITS} events"
                    ),
                )
            )

    elapsed_ms = (time.perf_counter() - start) * 1000
    return PrecheckResult(
        ok=not any(w.level == "block" for w in warnings),
        warnings=warnings,
        checked_files=checked,
        events_scanned=len(events),
        elapsed_ms=round(elapsed_ms, 3),
    )
