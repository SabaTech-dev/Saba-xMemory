# Fase 3 — Eventos tipados + precheck determinista + MCP server (xMemory)

Objetivo: eventos tipados (fix/feature/decision) en store propio, precheck pre-action
determinista <100ms y MCP server stdio con tools retain/recall/consolidate/precheck,
con diseño para venta (API estable + quickstart 5-min).
Branch: `feat/fase3-mcp-server` (sobre `fase2-debt-benchmarks` @ 8845720, que contiene
el estado F2 evidenciado 2131d29). Entrega: commits por work unit en la branch; push sin
merge/close (convención 4c92ef30, review de Alfred).
Test runner: `.venv/bin/python -m pytest tests/ -q` (venv propio del worktree, pins
exactos guard-approved). Integración: PG local vía socket peer, BD efímera
`xmemory_f3_smoke` creada/dropada por la fixture.

## Specs

ACs literales de la card ff245026 (CEO dispatch Alfred 23-nov):

- S1: "Eventos tipados (fix/feature/decision) en store propio."
- S2: "Precheck pre-action determinista: <100ms, avisa si se va a reintentar un
  approach que ya falló."
- S3: "MCP server stdio exponiendo tools: retain, recall, consolidate, precheck."
- S4: "Diseño para venta: API estable + quickstart 5-min."

Constraints del dispatch: worktree obligatorio (regla 60c0005f), TDD
RED-GREEN-REFACTOR, precheck <100ms verificado con test de rendimiento, MCP stdio
smoke de arranque + 1 tool call, quickstart 5-min en docs/quickstart.md + sección
README. Termina en handoff como comentario en la card; NO workboard_complete.

## Diseño (decisiones, ≥3 enfoques evaluados)

- Store propio de eventos: **(A) tabla Postgres `memory_events` append-only** ✔
  (elegida: consistente Postgres-first del producto, transaccional, FTS sobre summary,
  índice (bank_id, timestamp) para precheck <100ms) vs (B) JSONL append-only como
  primario (bifurca la fuente de verdad; queda como export git-friendly) vs (C)
  SQLite lateral (segundo motor, fricción operativa).
- Precheck: **motor determinista en memoria sobre eventos recientes** ✔ (una query
  indexada + matching por archivos; sin LLM, sin red) vs segunda pasada semántica
  primero (no determinista) vs LLM (no determinista por definición).
- MCP: **JSON-RPC 2.0 mínimo sobre stdio con stdlib** ✔ (cero dependencias nuevas,
  auditable, cubre initialize/initialized/tools/list/tools/call/ping) vs SDK oficial
  `mcp` (dependencia nueva) vs FastMCP (dependencia nueva).
- `consolidate` (no existía como método): v1 = evolve() (decay de confianza 5%/30d,
  ya presente) + stats del banco; dedup masivo/archivado queda roadmap (architecture.md
  ya lo lista como pipeline futuro). Documentado como "consolidation pass v1".
- Tipos de evento: la card recorta a `fix|feature|decision` (el diseño P1 proponía 6);
  `outcome in {worked, failed, partial}` + `issue_id` agrupador + `supersedes`
  append-only según diseño. Churn window: 7 commits → adaptado a ventana de los 7
  eventos más recientes del banco (sin git dentro del paquete, P3 del diseño).
- Snooze con TTL (P3 del diseño): fuera de alcance del AC literal; documentado como
  pendiente.

## Tasks

- T1 (S1, inline): `xmemory/events.py` — dataclass `MemoryEvent` (validación en
  `__post_init__`), `EventStore` (ensure_table/record/list_events/recent_events/
  export_jsonl, append-only estricto), `superseded_ids`/`active_events` en lectura;
  tabla `memory_events` en `sql/schema.sql`. TDD. [completado — commit 7fe8fde;
  21 unit + 2 integración BD real passed]
- T2 (S2, inline): `xmemory/judgment.py` — `precheck()` determinista con thresholds
  del diseño (RECENT_DAYS=30, FAILED_ATTEMPT_BLOCK_COUNT=3, HIGH_CHURN_THRESHOLD=4,
  CHURN_WINDOW_COMMITS=7); warn por fallo previo, block por 3+, churn; test de
  rendimiento p95 < 100ms con 5k eventos. [completado — commit 9b88e92; 14 passed,
  evidencia p95=2.26ms / 5000 eventos / 20 archivos (44x bajo presupuesto)]
- T3 (S3, inline): `xmemory/mcp_server.py` — servidor JSON-RPC 2.0 stdio stdlib con
  las 4 tools; `MemoryBank.consolidate()`; entrypoint `python -m xmemory.mcp_server` +
  `[project.scripts] xmemory-mcp`; smoke subprocess real con BD efímera.
  [completado — commit ce35e17; 17 passed (unit + smoke subprocess contra Postgres
  real: initialize → tools/list → retain → recall full-text → precheck → consolidate)]
- T4 (S4, inline): `docs/quickstart.md` (5-min), sección README, CHANGELOG 1.1.0,
  exports estables en `xmemory/__init__.py`. [completado — commit fc32632 + cleanup
  11743d4; cobertura módulos F3: events 98%, judgment 100%, mcp_server 87%]

## Log

- L1 (2026-11-23): dispatch CEO (card ff245026, texto completo en Specs/constraints).
- L2 (2026-11-23): precheck de seguridad OK: ningún writer opencode vivo sobre
  Saba-xMemory (pgrep: sesiones interactivas en ~/.openclaw y /srv/llm-models).
  Worktree creado en /home/joker/repos/Saba-xMemory-worktrees/fase3-mcp desde 8845720.
  8845720 está en fase2-debt-benchmarks y contiene 2131d29 (F2) como ancestro.
- L3 (2026-11-23): entorno: el .venv del checkout principal tiene editable
  MetaPathFinder que mapea xmemory al checkout prohibido → venv propio en el worktree.
  Guard: requirements sin pins BLOQUEADO (POL-3) → pins exactos derivados del venv
  validado del repo (psycopg 3.3.6, pgvector 0.5.1, numpy 2.4.6, pydantic 2.14.1,
  pytest 9.1.1, pytest-cov 7.1.0, pytest-asyncio 1.4.0) → ALLOW verificado HTTP 200
  contra pypi.org. `pip install -e .` BLOQUEADO por el guard (path local no pineable) →
  se usa `python -m` / cwd (equivalente funcional); reportado en handoff.
- L4 (2026-11-23): baseline tests en 8845720: 16 passed, 20 skipped, 1 FAILED
  pre-existente (test_embeddings.py::TestBankIntegration::test_recall_and_retain_auto_embed:
  psycopg.OperationalError fe_sendauth sin password contra 127.0.0.1:5432 — test de
  integración que asume PG con credenciales; conocido, no regression de F3).
- L5 (2026-11-23): integración BD: rol joker sin rolcreatedb; `sudo -u postgres`
  disponible; PG local tiene extensión vector 0.8.7 disponible. Suposición adoptada:
  BD efímera `xmemory_f3_smoke` owner joker vía socket peer, creada y dropada por la
  fixture de smoke (aislada de BDs de otros servicios: engram/kanban/n8n/litellm
  intocadas).
- L6 (2026-11-23): TDD evidencias — T1 RED (ModuleNotFoundError xmemory.events) →
  GREEN 21 unit + 2 integración (commit 7fe8fde). T2 RED (ModuleNotFoundError
  xmemory.judgment) → GREEN 14 passed; rendimiento medido p95=2.257ms / max=2.277ms
  con 5000 eventos y 20 ficheros (commit 9b88e92). T3 RED → GREEN 17 passed; smoke
  subprocess real; hallazgo: FK banks exige ensure_bank → server plug-and-play con
  ensure_bank/ensure_table idempotentes (commit ce35e17). T4 docs+1.1.0 (fc32632).
  Review pass: sin patrones sensibles en el diff, código muerto eliminado (11743d4).
  Suite final: 73 passed + 1 FAILED pre-existente del baseline (documentado en L4),
  20 skipped. Coverage F3: events 98% / judgment 100% / mcp_server 87% (total 93%).
  Nota medición: coverage requiere preload de numpy (bug conocido coverage+numpy
  en Python 3.14: "cannot load module more than once per process").
- L7 (2026-11-23): handoff en card ff245026 (5 campos, convención 4c92ef30). Sin
  merge/close; push de feat/fase3-mcp-server al remote; se ESPERA review de Alfred.
