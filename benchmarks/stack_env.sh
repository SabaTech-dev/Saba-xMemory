#!/bin/bash
# FASE 0 (card eedb5c3c): resolve the :8009 (llama-vllm-star) API key from the
# service EnvironmentFile so the harness can hit the serving endpoint directly.
# Never print or persist the key value.
VLLM_ENV_FILE=/home/joker/llm/config/llama-vllm-star.env
if [ -z "${XM_LLM_API_KEY:-}" ] && [ -r "$VLLM_ENV_FILE" ]; then
  XM_LLM_API_KEY=$(grep -E '^VLLM_API_KEY=' "$VLLM_ENV_FILE" | head -1 | cut -d= -f2- | tr -d '"' | tr -d "'")
  export XM_LLM_API_KEY
fi
