#!/bin/bash
# Set up on first run, then start the demo at http://localhost:8010
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  if command -v uv >/dev/null; then uv venv --seed --python 3.12 .venv; else python3 -m venv .venv; fi
  .venv/bin/python -m pip install -q -r requirements.txt
fi
# Optional: Azure settings in .env.azure. The key comes from the Azure CLI login and is not saved.
if [ -f .env.azure ]; then
  set -a; . ./.env.azure; set +a
  if [ -z "$AZURE_OPENAI_API_KEY" ] && [ -n "$AZURE_RESOURCE_NAME" ]; then
    AZURE_OPENAI_API_KEY=$(az cognitiveservices account keys list --subscription "$AZURE_SUBSCRIPTION" \
      -g "$AZURE_RESOURCE_GROUP" -n "$AZURE_RESOURCE_NAME" --query key1 -o tsv 2>/dev/null </dev/null) \
      || echo "Could not read the Azure key, using Groq instead."
    export AZURE_OPENAI_API_KEY
  fi
fi
# ./run.sh starts the demo. ./run.sh app.eval_retrieval runs the retrieval check.
exec .venv/bin/python -m "${1:-app.server}"
