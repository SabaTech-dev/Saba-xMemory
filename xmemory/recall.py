"""
Recall pipeline facade — semantic search con time-aware query expansion (QW2).

Conecta con MemoryBank (PostgreSQL + pgvector) y añade el parseo de
expresiones temporales (ES/EN) sobre la query (plan
xmemory-retrieval-sota-2026-10-27, card QW2).
"""
import os
from typing import Any, Dict, List, Optional

from xmemory.bank import MemoryBank
from xmemory.time_aware import parse_time_expression

_DEFAULT_BANK: Optional[MemoryBank] = None


def _default_bank() -> MemoryBank:
    """Bank singleton desde el entorno (XMEMORY_BANK_ID / XMEMORY_DB_URL)."""
    global _DEFAULT_BANK
    if _DEFAULT_BANK is None:
        _DEFAULT_BANK = MemoryBank(
            bank_id=os.environ.get("XMEMORY_BANK_ID", "default"),
            db_url=os.environ.get("XMEMORY_DB_URL") or None,
        )
    return _DEFAULT_BANK


def recall(
    query: str,
    limit: int = 10,
    min_confidence: float = 0.7,
    use_graph: bool = False,
    bank: Optional[MemoryBank] = None,
) -> List[Dict[str, Any]]:
    """
    Semantic search con expansión temporal de la query.

    1. parse_time_expression(query) → TimeWindow si la query menciona un
       rango temporal (hoy/ayer/la semana pasada/últimos N días/fechas...).
    2. bank.recall(..., time_window=tw): filtra estrictamente si la query es
       temporal-pura; si es híbrida, boost a las memories in-window.
    3. Post-filtro min_confidence (compat con el stub original).

    use_graph se mantiene por compat (el graph expansion pertenece al motor
    hybrid del bank, no al facade).
    """
    b = bank if bank is not None else _default_bank()
    tw = parse_time_expression(query)
    result = b.recall(query, top_k=limit, time_window=tw)

    out: List[Dict[str, Any]] = []
    for mem in result.memories:
        conf = mem.confidence_score if hasattr(mem, "confidence_score") else mem.confidence
        if min_confidence > 0 and (conf is None or float(conf) < min_confidence):
            continue
        out.append(
            {
                "id": mem.id,
                "text": mem.text,
                "fact_type": mem.fact_type,
                "mentioned_at": mem.mentioned_at.isoformat() if mem.mentioned_at else None,
                "created_at": mem.created_at.isoformat() if mem.created_at else None,
                "confidence": float(conf) if conf is not None else None,
                "context": mem.context,
                "tags": list(mem.tags or []),
            }
        )
    return out
