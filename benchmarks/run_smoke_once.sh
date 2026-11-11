#!/bin/bash
# FASE 0 smoke one-shot (card eedb5c3c) — cron-driven, flock + marker guard.
# Cron launches this every minute; flock prevents overlap; the marker prevents
# re-runs after completion. Remove the cron line + markers to re-arm.
exec 9>/tmp/f0-smoke.lock
flock -n 9 || exit 0
[ -f /tmp/f0-smoke.done ] && exit 0
touch /tmp/f0-smoke.running
cd /home/joker/repos/Saba-xMemory-fase0
PYTHON="$PWD/.venv/bin/python" bash benchmarks/run_all.sh --smoke >> /tmp/fase0-smoke.log 2>&1
RC=$?
rm -f /tmp/f0-smoke.running
echo "[run_smoke_once] finished rc=$RC at $(date -Is)" >> /tmp/fase0-smoke.log
touch /tmp/f0-smoke.done
