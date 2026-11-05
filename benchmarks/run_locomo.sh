#!/bin/bash
# Real LoCoMo benchmark for xMemory.
# Usage: ./run_locomo.sh [--smoke | --convs N]
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
# FASE 0 (card 0566d45d): python del venv — el python3 del sistema no tiene deps (openai)
exec "$REPO_DIR/.venv/bin/python" locomo.py "$@"
