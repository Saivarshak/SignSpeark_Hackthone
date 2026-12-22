#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "============================================================"
echo "  SignSpeak - Simple Hand-Sign to Text Translator"
echo "============================================================"

if [ ! -d ".venv" ]; then
  echo "[1/3] Creating virtual environment .venv..."
  python3 -m venv .venv
fi

echo "[2/3] Installing/verifying dependencies..."
.venv/bin/python -m pip install --upgrade pip >/dev/null
.venv/bin/python -m pip install -r requirements.txt

echo "[3/3] Starting SignSpeak FastAPI server at http://127.0.0.1:8000"
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
