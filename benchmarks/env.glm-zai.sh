#!/bin/bash
# Preset GLM-5.3-flash (z.ai, suscripción Joker) como instrumento LLM del eval FASE 0.
# Creado 12-nov 2026 (petición Joker: "pon nuestro GLM 5.3 flash de z.ai en las evals").
#
# Uso:   source benchmarks/env.glm-zai.sh && PYTHON="$PWD/.venv/bin/python" bash benchmarks/run_all.sh
#   o    bash benchmarks/run_full_once_glm.sh   (one-shot con gate + lock/marker propios)
#
# Solo el LLM de respuesta/juez pasa a la nube. Embeddings (:8006) y reranker (:8005)
# siguen LOCALES: son componentes del stack xMemory que se evalúa, no instrumentos.
export XM_LLM_BASE_URL="${ZAI_LLM_BASE_URL:-https://api.z.ai/api/coding/paas/v4}"
export XM_BENCH_MODEL="${ZAI_LLM_MODEL:-glm-5.3-flash}"
export XM_JUDGE_MODEL="${ZAI_LLM_MODEL:-glm-5.3-flash}"
# Modelos reasoning consumen presupuesto de tokens antes del content — si max_tokens
# es corto, respuestas vacías (lección Ornith :8001). common.py lee XM_LLM_MAX_TOKENS.
export XM_LLM_MAX_TOKENS="${XM_LLM_MAX_TOKENS:-2048}"

if [ -z "${XM_LLM_API_KEY:-}" ]; then
  # Key real = secret store del gateway (migración credenciales 11.x). El apiKey inline de openclaw.json es un stub.
  _ZAI_DB="/home/joker/.openclaw/state/openclaw.sqlite"
  _ZAI_Q="SELECT value FROM secret_store_entries WHERE name='ZAI_API_KEY' AND deleted_at_ms IS NULL LIMIT 1"
  XM_LLM_API_KEY="$(sqlite3 -readonly "$_ZAI_DB" "$_ZAI_Q" 2>/dev/null)"
  if [ -z "${XM_LLM_API_KEY:-}" ]; then
    _ZAI_TMP="$(mktemp -d)"
    for _ZAI_EXT in "" "-wal" "-shm"; do cp "${_ZAI_DB}${_ZAI_EXT}" "${_ZAI_TMP}/s.sqlite${_ZAI_EXT}" 2>/dev/null; done
    XM_LLM_API_KEY="$(sqlite3 "${_ZAI_TMP}/s.sqlite" "$_ZAI_Q" 2>/dev/null)"
    rm -rf "$_ZAI_TMP"
  fi
  export XM_LLM_API_KEY
fi
if [ -z "${XM_LLM_API_KEY:-}" ]; then
  echo "env.glm-zai.sh: sin API key (define ZAI_API_KEY o revisa openclaw.json)" >&2
  return 1 2>/dev/null || exit 1
fi
echo "env.glm-zai.sh: base=$XM_LLM_BASE_URL · model=$XM_BENCH_MODEL · max_tokens=$XM_LLM_MAX_TOKENS · key OK (oculta)"
