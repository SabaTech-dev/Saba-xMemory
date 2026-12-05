#!/bin/bash
# FASE 0 FULL baseline one-shot (card eedb5c3c) — cron-driven, flock + marker
# + serve-aware: si :8009 no responde chat 200, sale sin correr (cron reintenta
# el minuto siguiente) para no quemar QA contra un serve inestable/en iteración.
exec 9>/tmp/f0-full.lock
flock -n 9 || exit 0
[ -f /tmp/f0-full.done ] && exit 0
cd /home/joker/repos/Saba-xMemory-fase0
source benchmarks/stack_env.sh 2>/dev/null
CODE=$(curl -s -o /dev/null -w "%{http_code}" --max-time 30 -X POST http://127.0.0.1:8009/v1/chat/completions -H "Authorization: Bearer ${XM_LLM_API_KEY:-}" -H "Content-Type: application/json" -d '{"model":"mi-qwen38-27b-coldfusion-q4km","messages":[{"role":"user","content":"ping"}],"max_tokens":5}')
if [ "$CODE" != "200" ]; then
  echo "[run_full_once] serve :8009 no sano (http=$CODE) — skip, reintento el próximo minuto $(date -Is)" >> /tmp/fase0-full.log
  exit 0
fi
touch /tmp/f0-full.running
PYTHON="$PWD/.venv/bin/python" bash benchmarks/run_all.sh >> /tmp/fase0-full.log 2>&1
RC=$?
rm -f /tmp/f0-full.running
echo "[run_full_once] finished rc=$RC at $(date -Is)" >> /tmp/fase0-full.log
touch /tmp/f0-full.done
