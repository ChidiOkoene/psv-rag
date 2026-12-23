#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python; [ -x "$PY" ] || PY=python
exec "$PY" -m uvicorn app:app --app-dir ui --host 127.0.0.1 --port 8765
