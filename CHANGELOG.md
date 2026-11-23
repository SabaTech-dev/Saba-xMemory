# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0] — 2026-11-23

### Added
- Typed agent events (F3): `xmemory.events` with `MemoryEvent`
  (`fix` / `feature` / `decision`, outcome `worked`/`failed`/`partial`),
  `issue_id` grouping, `supersedes` retirement resolved at read, and an
  append-only `EventStore` over the new `memory_events` table (never
  UPDATE/DELETE) with `list_events`, `recent_events` (indexed) and JSONL export.
- Deterministic pre-action precheck (F3): `xmemory.judgment.precheck(store,
  files, level)` warns when retrying an approach that already failed on the
  same files; 3+ failures escalate to block at `level="block"`; high-churn
  detection (4+ events on a file within the 7 most recent events). No LLM,
  no network: p95 ≈ 2ms with 5,000 events (budget <100ms).
- MCP stdio server (F3): `python -m xmemory.mcp_server` (or `xmemory-mcp`
  console script) exposing `retain`, `recall`, `consolidate`, `precheck` via
  zero-dependency JSON-RPC 2.0 over stdio; plug-and-play env-driven setup
  (idempotent `ensure_bank`/`ensure_table`).
- `MemoryBank.consolidate()`: consolidation pass v1 (confidence decay via
  `evolve` + post-pass stats).
- 5-minute quickstart: `docs/quickstart.md` (+ README section).
- `MemoryBank` and `EventStore` accept an injected connection for testing.

## [Unreleased]

### Added
- Hybrid recall: vector + full-text search fused via Reciprocal Rank Fusion;
  explicit `search="vector"` without an embedding raises `ValueError`, auto mode
  degrades to full-text instead of silently returning empty results.
- Pluggable embedding providers (`xmemory/embeddings.py`): protocol +
  Ollama + OpenAI-compatible endpoints + deterministic local fallback;
  auto-embed on retain/recall.
- Real benchmark harness (`benchmarks/`): LoCoMo and EverMemBench runners
  (dataset download, ingest, QA, LLM judge), reproducible via scripts.
- Retrieval-time dedup: near-identical memories (cosine > 0.95 or equal
  normalized text) are collapsed after RRF fusion so top-k slots carry diverse
  evidence (`RECALL_DEDUP_THRESHOLD`).
- Confidence support in `retain(confidence=...)` and the evolve pipeline:
  `decay_confidence()` (5% per 30 days) and `MemoryBank.evolve()` applying it
  to scored memories.
- Benchmark harness: neighbor-context expansion of recalled turns, optional
  session-level chunking (`--chunk N`), ablation flag (`--no-neighbors`), and a
  date-aware LLM judge (relative date expressions resolved before judging).

### Changed
- Benchmark scoring pipeline hardened (semantic judge with date awareness).

### Fixed
- Vector recall path now works with plain lists (previously never executed
  with ndarray embeddings).
