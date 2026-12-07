#!/usr/bin/env bash
# MedGuard single-command startup (macOS / Linux): ./start.sh
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
if [ ! -d .venv ]; then "$PY" -m venv .venv; fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -q -r requirements.txt
[ -f .env ] || cp .env.example .env
if [ ! -f data/clinic.db ] || [ ! -d data/chroma_db ]; then python scripts/seed_real_medical_data.py; fi
if [ ! -f frontend/dist/index.html ]; then (cd frontend && npm install && npm run build); fi
echo "MedGuard -> http://localhost:8000"
exec uvicorn backend.main:app --host 127.0.0.1 --port 8000
