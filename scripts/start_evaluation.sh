#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if ! docker inspect -f '{{.State.Running}}' qdrant 2>/dev/null | rg -q '^true$'; then
  docker start qdrant
fi
if [[ -f reports/qwen_ingestion.json ]]; then
  export SEARCH_DEFAULT_DENSE_MODEL="${SEARCH_DEFAULT_DENSE_MODEL:-qwen3}"
fi
# Both encoders are pre-cached. Avoid Hub checks while loading local models/adapters.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
exec .venv/bin/python -m uvicorn evaluation.backend:app --host 127.0.0.1 --port 8000
