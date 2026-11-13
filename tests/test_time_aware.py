"""Tests del parser temporal (QW2, card 3313ab96-ruta xMemory)."""
from datetime import datetime

import pytest

from xmemory.time_aware import parse_time_expression

NOW = datetime(2026, 11, 12, 15, 0, 0)  # jueves


def test_hoy():
    tw = parse_time_expression("memorias de hoy", now=NOW)
    assert tw is not None and tw.strict
    assert tw.start == datetime(2026, 11, 12, 0, 0)
    assert tw.end == datetime(2026, 11, 13, 0, 0)


def test_today_en():
    tw = parse_time_expression("what happened today", now=NOW)
    assert tw is not None
    assert tw.start == datetime(2026, 11, 12, 0, 0)


def test_ayer():
    tw = parse_time_expression("decisiones de ayer", now=NOW)
    assert tw is not None
    assert tw.start == datetime(2026, 11, 11, 0, 0)
    assert tw.end == datetime(2026, 11, 12, 0, 0)


def test_anteayer():
    tw = parse_time_expression("lo de anteayer", now=NOW)
    assert tw is not None
    assert tw.start == datetime(2026, 11, 10, 0, 0)
    assert tw.end == datetime(2026, 11, 13, 0, 0)


def test_semana_pasada():
    tw = parse_time_expression("lo de la semana pasada", now=NOW)
    # jueves 12-nov: semana actual empezó lun 09-nov; la pasada: lun 02-nov
    assert tw is not None
    assert tw.start == datetime(2026, 11, 2, 0, 0)
    assert tw.end == datetime(2026, 11, 9, 0, 0)


def test_ultima_semana_en():
    tw = parse_time_expression("what was deployed last week", now=NOW)
    assert tw is not None
    assert tw.start == datetime(2026, 11, 2, 0, 0)


def test_mes_pasado():
    tw = parse_time_expression("resumen del mes pasado", now=NOW)
    assert tw is not None
    assert tw.start == datetime(2026, 10, 1, 0, 0)
    assert tw.end == datetime(2026, 11, 1, 0, 0)


def test_ultimos_n_dias():
    tw = parse_time_expression("incidentes de los últimos 3 días", now=NOW)
    assert tw is not None
    assert tw.start == datetime(2026, 11, 9, 0, 0)
    assert tw.end == datetime(2026, 11, 13, 0, 0)


def test_last_n_days_en():
    tw = parse_time_expression("deployments in the last 7 days", now=NOW)
    assert tw is not None
    assert tw.start == datetime(2026, 11, 5, 0, 0)


def test_n_days_ago():
    tw = parse_time_expression("el deploy de hace 2 días", now=NOW)
    assert tw is not None
    assert tw.start == datetime(2026, 11, 10, 0, 0)
    assert tw.end == datetime(2026, 11, 11, 0, 0)


def test_mes_nombre():
    tw = parse_time_expression("lo que pasó en octubre", now=NOW)
    assert tw is not None
    assert tw.start == datetime(2026, 10, 1, 0, 0)
    assert tw.end == datetime(2026, 11, 1, 0, 0)


def test_mes_nombre_con_anio():
    tw = parse_time_expression("lo de septiembre de 2026", now=NOW)
    assert tw is not None
    assert tw.start == datetime(2026, 9, 1, 0, 0)
    assert tw.end == datetime(2026, 10, 1, 0, 0)


def test_iso_date():
    tw = parse_time_expression("el incidente del 2026-11-05", now=NOW)
    assert tw is not None
    assert tw.start == datetime(2026, 11, 5, 0, 0)
    assert tw.end == datetime(2026, 11, 6, 0, 0)


def test_between_iso():
    tw = parse_time_expression("lo entre 2026-11-01 y 2026-11-05", now=NOW)
    assert tw is not None
    assert tw.start == datetime(2026, 11, 1, 0, 0)
    assert tw.end == datetime(2026, 11, 6, 0, 0)


def test_sin_match():
    assert parse_time_expression("preferencias de UI y dark mode", now=NOW) is None


def test_case_insensitive():
    tw = parse_time_expression("MEMORIAS DE HOY", now=NOW)
    assert tw is not None
