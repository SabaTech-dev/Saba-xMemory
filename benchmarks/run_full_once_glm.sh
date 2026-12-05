#!/bin/bash
# FASE 0 variante GLM-5.3-flash (z.ai) — 12-nov 2026.
# NO interfiere con el run full :8009 (run_full_once.sh): lock/marker/log separados.
# Gate: ping real al endpoint z.ai antes de quemar QA (anti-self-certify).
# Cron-safe como run_full_once.sh: flock no-competitivo + marker done.
exec 9>/tmp/f0-glm.lock
flock -n 9 || exit 0
[ -f /tmp/f0-glm.done ] && exit 0
cd /home/joker/repos/Saba-xMemory-fase0
source benchmarks/env.glm-zai.sh || exit 0
CODE=$(curl -s -o /dev/null -w "%{http_code}" --max-time 30 -X POST "$XM_LLM_BASE_URL/chat/completions" \
  -H "Authorization: Bearer $XM_LLM_API_KEY" -H "Content-Type: application/json" \
  -d "{\"model\":\"$XM_BENCH_MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}],\"max_tokens\":2048}")
if [ "$CODE" != "200" ]; then
  echo "[run_glm] z.ai no sano (http=$CODE) — skip, reintento el próximo minuto $(date -Is)" >> /tmp/fase0-glm.log
  exit 0
fi
touch /tmp/f0-glm.running
PYTHON="$PWD/.venv/bin/python" bash benchmarks/run_all.sh >> /tmp/fase0-glm.log 2>&1
RC=$?
rm -f /tmp/f0-glm.running
echo "[run_glm] finished rc=$RC at $(date -Is)" >> /tmp/fase0-glm.log
touch /tmp/f0-glm.done
