#!/bin/bash
# FASE 0 eval harness — one command, three suites.
#
# Usage:
#   ./run_all.sh --smoke                       # fast sanity check of all 3
#   ./run_all.sh                               # full LoCoMo + EverMem, LME-S subset n=50
#   ./run_all.sh --longmemeval-args "--limit 0"  # full LongMemEval-S (hours)
#   ./run_all.sh --consolidate-only            # bundle existing results into reports/evals/
#
# Suites: EverMemBench-Dynamic (frozen 27-oct-2026 dataset, seedless — QA is
# temperature-0 and retrieval deterministic), LoCoMo (10 convs), LongMemEval-S
# (seeded subset by default; --limit 0 for the full 500).
#
# After each quick-win (QW1-QW3) re-run this script and consolidate with
# --label rebench to compare against the FASE 0 baseline.
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

CONSOLIDATE_ONLY=0
LME_ARGS="--limit 50"
SMOKE=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --smoke) SMOKE=1; shift ;;
    --consolidate-only) CONSOLIDATE_ONLY=1; shift ;;
    --longmemeval-args) LME_ARGS="$2"; shift 2 ;;
    *) echo "unknown arg: $1"; exit 2 ;;
  esac
done

PY="${PYTHON:-python3}"

# FASE 0 frozen stack config (card eedb5c3c): the baseline measures the
# production memory-stack services (:8006 embeddings, :8005 reranker,
# :8009 serving). Defaults below; overridable via environment.
[ -f "$SCRIPT_DIR/stack_env.sh" ] && source "$SCRIPT_DIR/stack_env.sh"
export XM_LLM_BASE_URL="${XM_LLM_BASE_URL:-http://127.0.0.1:8009/v1}"
export XM_EMBED_BASE_URL="${XM_EMBED_BASE_URL:-http://127.0.0.1:8006/v1}"
export XM_EMBED_MODEL="${XM_EMBED_MODEL:-/home/joker/llm/models/embeddings/embeddinggemma-300m-qat-Q8_0.gguf}"
export XM_EMBED_API_KEY_FILE="${XM_EMBED_API_KEY_FILE:-/run/credentials/llama-embeddings-memory.service/llama_mem_keys}"
export XM_RERANK_API_KEY_FILE="${XM_RERANK_API_KEY_FILE:-/run/credentials/llama-rerank.service/llama_rerank_keys}"
export XM_RERANKER="${XM_RERANKER:-1}"
export PYTHONUNBUFFERED="1"

if [[ $SMOKE -eq 1 ]]; then
  "$PY" evermem.py --smoke
  "$PY" locomo.py --smoke
  "$PY" longmemeval.py --smoke
  LABEL=smoke
elif [[ $CONSOLIDATE_ONLY -eq 0 ]]; then
  "$PY" evermem.py
  "$PY" locomo.py
  # shellcheck disable=SC2086
  "$PY" longmemeval.py $LME_ARGS
  LABEL=rebench
fi

"$PY" consolidate.py --label "$LABEL"
