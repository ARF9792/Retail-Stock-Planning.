#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

if [[ ! -x .venv/bin/streamlit ]]; then
  echo "Environment not found. Run ./setup.sh first."
  exit 1
fi

exec .venv/bin/streamlit run app.py
