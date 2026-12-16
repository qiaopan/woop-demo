#!/bin/bash
# Set up on first run, then start the demo at http://localhost:8010
set -e
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  if command -v uv >/dev/null; then uv venv --seed --python 3.12 .venv; else python3 -m venv .venv; fi
  .venv/bin/python -m pip install -q -r requirements.txt
fi
exec .venv/bin/python -m app.server
