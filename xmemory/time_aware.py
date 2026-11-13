"""
Time-aware query expansion (QW2, plan xmemory-retrieval-sota-2026-10-27).

Parses temporal expressions (ES/EN) from user queries and produces a
TimeWindow the recall pipeline can filter or boost on.

Sin dependencias externas: regex + stdlib datetime (el motor debe funcionar
offline; dateutil no está en requirements).

Referencias del diseño: LongMemEval (categoría temporal = gap medido en
FASE 0: 2.7% accuracy) + Zep (metadatos temporales en escritura).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional


@dataclass(frozen=True)
class TimeWindow:
    """Ventana temporal extraída de la query."""

    start: datetime
    end: datetime
    strict: bool          # True: filtrar estrictamente; False: solo boost
    matched_expr: str     # la expresión que matcheó (logs/auditoría)


_MONTHS = {
    "enero": 1, "febrero": 2, "marzo": 3, "abril": 4, "mayo": 5, "junio": 6,
    "julio": 7, "agosto": 8, "septiembre": 9, "setiembre": 9, "octubre": 10,
    "noviembre": 11, "diciembre": 12,
    "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6,
    "july": 7, "august": 8, "september": 9, "october": 10, "november": 11,
    "december": 12,
}

# rango [inicio, fin) construido a partir de (now, grupos del match)
_PATTERNS: list[tuple[str, str]] = [
    (r"\b(?:entre|between)\s+(\d{4}-\d{2}-\d{2})\s+(?:y|and)\s+(\d{4}-\d{2}-\d{2})\b", "between_iso"),
    (r"\b(?:hace|the last|last)\s+(\d+)\s+(?:días|dias|día|dia|days?)\s*(?:atrás|ago)?\b", "n_days_ago"),
    (r"\b(?:los\s+)?(?:últimos|últimas|ultimos|ultimas|the last|last)\s+(\d+)\s+(?:días|dias|día|dia|days?)\b", "last_n_days"),
    (r"\b(?:las últimas|las ultimas|the last|last)\s+(\d+)\s+(?:semanas|weeks)\b", "last_n_weeks"),
    (r"\b(?:el\s+)?(?:mes\s+pasado|last month)\b", "last_month"),
    (r"\b(?:este mes|this month)\b", "this_month"),
    (r"\b(?:la semana pasada|last week)\b", "last_week"),
    (r"\b(?:esta semana|this week)\b", "this_week"),
    (r"\b(?:anteayer)\b", "before_yesterday"),
    (r"\b(?:ayer|yesterday)\b", "yesterday"),
    (r"\b(?:hoy|today)\b", "today"),
    (r"\b(?:en\s+)?(" + "|".join(_MONTHS) + r")\s+(?:de\s+)?(20\d{2})\b", "month_year"),
    (r"\ben\s+(" + "|".join(_MONTHS) + r")\b", "month_current"),
    (r"\b(\d{4}-\d{2}-\d{2})\b", "iso_date"),
]


def _day_start(dt: datetime) -> datetime:
    return dt.replace(hour=0, minute=0, second=0, microsecond=0)


def parse_time_expression(
    query: str, now: Optional[datetime] = None
) -> Optional[TimeWindow]:
    """
    Devuelve la TimeWindow de la primera expresión temporal de la query,
    o None si no hay ninguna.
    """
    now = now or datetime.now()
    q = query.lower()
    for pattern, kind in _PATTERNS:
        m = re.search(pattern, q)
        if not m:
            continue
        start, end = _build(kind, m, now)
        if start is None or end is None or start >= end:
            continue
        return TimeWindow(start=start, end=end, strict=True, matched_expr=m.group(0))
    return None


def _build(kind: str, m: "re.Match", now: datetime) -> tuple[Optional[datetime], Optional[datetime]]:
    """Construye (start, end) según el tipo de expresión."""
    if kind == "today":
        s = _day_start(now)
        return s, s + timedelta(days=1)
    if kind == "yesterday":
        s = _day_start(now) - timedelta(days=1)
        return s, s + timedelta(days=1)
    if kind == "before_yesterday":
        s = _day_start(now) - timedelta(days=2)
        return s, s + timedelta(days=3)
    if kind == "this_week":
        monday = _day_start(now) - timedelta(days=now.weekday())
        return monday, monday + timedelta(days=7)
    if kind == "last_week":
        monday = _day_start(now) - timedelta(days=now.weekday() + 7)
        return monday, monday + timedelta(days=7)
    if kind == "this_month":
        s = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        return s, _next_month(s)
    if kind == "last_month":
        this_m = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        s = _prev_month(this_m)
        return s, this_m
    if kind == "last_n_days":
        n = int(m.group(1))
        s = _day_start(now) - timedelta(days=n)
        return s, _day_start(now) + timedelta(days=1)
    if kind == "last_n_weeks":
        n = int(m.group(1))
        s = _day_start(now) - timedelta(weeks=n)
        return s, _day_start(now) + timedelta(days=1)
    if kind == "n_days_ago":
        n = int(m.group(1))
        s = _day_start(now) - timedelta(days=n)
        return s, s + timedelta(days=1)
    if kind == "month_year":
        month = _MONTHS.get(m.group(1).lower(), 1)
        year = int(m.group(2))
        s = datetime(year, month, 1)
        return s, _next_month(s)
    if kind == "month_current":
        month = _MONTHS.get(m.group(1).lower(), 1)
        s = datetime(now.year, month, 1)
        e = _next_month(s)
        if e > now:  # mes futuro — sin sentido para recall del pasado
            return None, None
        return s, e
    if kind == "iso_date":
        try:
            s = datetime.strptime(m.group(1), "%Y-%m-%d")
        except ValueError:
            return None, None
        return s, s + timedelta(days=1)
    if kind == "between_iso":
        try:
            s = datetime.strptime(m.group(1), "%Y-%m-%d")
            e = datetime.strptime(m.group(2), "%Y-%m-%d") + timedelta(days=1)
        except ValueError:
            return None, None
        if s >= e:
            return None, None
        return s, e
    return None, None


def _next_month(dt: datetime) -> datetime:
    if dt.month == 12:
        return datetime(dt.year + 1, 1, 1)
    return datetime(dt.year, dt.month + 1, 1)


def _prev_month(dt: datetime) -> datetime:
    if dt.month == 1:
        return datetime(dt.year - 1, 12, 1)
    return datetime(dt.year, dt.month - 1, 1)
