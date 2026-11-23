# Quickstart — xMemory en 5 minutos

Objetivo: dejar un banco de memoria semántica operativo, con eventos tipados,
precheck determinista y un servidor MCP stdio listo para conectar a tu agente.

## Paso 0 — Requisitos (30 s)

- Python ≥ 3.10
- Docker (recomendado) o un PostgreSQL ≥ 14 con la extensión `pgvector`

## Paso 1 — Base de datos (1 min)

Con Docker (imagen oficial de pgvector):

```bash
docker run -d --name xmemory-pg \
  -e POSTGRES_USER=xmemory -e POSTGRES_PASSWORD=xmemory \
  -e POSTGRES_DB=xmemory \
  -p 5432:5432 pgvector/pgvector:pg16
```

Exporta la conexión:

```bash
export XMEMORY_DB_URL="postgresql://xmemory:xmemory@localhost:5432/xmemory"
```

## Paso 2 — Instalar xMemory (1 min)

```bash
git clone https://github.com/SabaTech-dev/Saba-xMemory.git
cd Saba-xMemory
pip install -e .
```

## Paso 3 — Aplicar el esquema (30 s)

```bash
psql "$XMEMORY_DB_URL" -f sql/schema.sql
psql "$XMEMORY_DB_URL" -f sql/functions.sql
```

Incluye bancos, unidades de memoria y la tabla append-only `memory_events`
(eventos tipados de la Fase 3).

## Paso 4 — Probar la API Python (1 min)

```python
from xmemory import MemoryBank, MemoryEvent, EventStore, precheck

bank = MemoryBank(bank_id="my-agent")          # usa XMEMORY_DB_URL
bank.ensure_bank(mission="Assistant memory")

bank.retain("The user prefers PostgreSQL for analytics")
hits = bank.recall("which database does the user prefer?")
print(hits.memories[0].text)

# Eventos tipados (fix / feature / decision) y juicio pre-acción
events = EventStore(bank_id="my-agent")
events.record(MemoryEvent(
    type="fix", summary="polling retry made latency worse",
    outcome="failed", files=["src/sync.py"],
))
result = precheck(events, ["src/sync.py"])
print(result.warnings)   # avisa: este approach ya falló aquí
```

## Paso 5 — Conectar tu agente vía MCP (1,5 min)

El servidor MCP funciona sobre stdio, sin dependencias extra:

```bash
export XMEMORY_BANK_ID="my-agent"
python -m xmemory.mcp_server
```

Ejemplo de configuración para un cliente MCP (Claude Desktop, opencode,
Cline u otro compatible):

```json
{
  "mcpServers": {
    "xmemory": {
      "command": "python",
      "args": ["-m", "xmemory.mcp_server"],
      "env": {
        "XMEMORY_DB_URL": "postgresql://xmemory:xmemory@localhost:5432/xmemory",
        "XMEMORY_BANK_ID": "my-agent"
      }
    }
  }
}
```

Herramientas expuestas:

| Tool | Qué hace |
|------|----------|
| `retain` | Almacena un recuerdo en el banco semántico |
| `recall` | Búsqueda híbrida (vectorial + texto completo, fusión RRF) |
| `consolidate` | Pase de consolidación: decaimiento de confianza + estadísticas |
| `precheck` | Chequeo determinista (<100 ms): avisa si vas a reintentar un approach que ya falló en esos ficheros |

## Siguientes pasos

- [architecture.md](architecture.md) — decisiones de diseño y pipelines.
- [design-projectmem-port.md](design-projectmem-port.md) — diseño de eventos
  tipados y precheck determinista (patrones P1–P5).
- Proveedores de embeddings (Ollama, OpenAI-compatible, fallback local
  determinista): ver `xmemory/embeddings.py` y `.env.example`.
