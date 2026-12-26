#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "=== AffectLens Setup (Apple Silicon Native Python 3.12) ==="

if ! command -v uv >/dev/null 2>&1; then
  echo "Installing uv via Homebrew..."
  brew install uv
fi

if [ ! -d ".venv" ]; then
  echo "Creating native arm64 Python 3.12 virtual environment..."
  uv python install cpython-3.12-macos-aarch64-none
  uv venv --python cpython-3.12-macos-aarch64-none --python-preference only-managed .venv
fi

echo "Installing Python dependencies..."
uv pip install --python .venv/bin/python -e ".[dev]"

echo "Pre-downloading core vision models (MediaPipe, YuNet, SFace, EmotiEffLib)..."
.venv/bin/python -c "from backend.core.model_manager import ensure_core_models; ensure_core_models()"

if [ -d "frontend" ]; then
  echo "Installing frontend dependencies..."
  (cd frontend && npm install)
fi

echo "=== Setup complete! Run ./scripts/dev.sh to launch AffectLens ==="
