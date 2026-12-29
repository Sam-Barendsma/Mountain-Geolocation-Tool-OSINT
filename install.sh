#!/usr/bin/env bash
set -euo pipefail

if [[ "$(uname -s)" != "Linux" ]]; then
  echo "Error: mountain-osint is Linux-only (intended for an isolated Linux OSINT VM)."
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if ! command -v python3 >/dev/null 2>&1; then
  echo "Error: python3 not found. Run: sudo apt update && sudo apt install -y python3 python3-venv"
  exit 1
fi

if ! python3 -c "import venv, ensurepip" >/dev/null 2>&1; then
  echo "Error: python3-venv is missing. Run: sudo apt update && sudo apt install -y python3-venv"
  exit 1
fi

echo "[1/3] Setting up virtual environment..."
if [[ ! -d "$SCRIPT_DIR/venv" ]]; then
  python3 -m venv "$SCRIPT_DIR/venv"
fi

echo "[2/3] Installing mountain-osint and dependencies..."
"$SCRIPT_DIR/venv/bin/pip" install --upgrade pip
"$SCRIPT_DIR/venv/bin/pip" install -e "$SCRIPT_DIR"

echo "[3/3] Linking global commands..."
LINK_DIR="/usr/local/bin"
if [[ -w "$LINK_DIR" ]]; then
  SUDO=""
elif command -v sudo >/dev/null 2>&1; then
  SUDO="sudo"
else
  LINK_DIR="$HOME/.local/bin"
  mkdir -p "$LINK_DIR"
  SUDO=""
fi

for cmd in mountain-osint mountain-osint-lite mountain-osint-web; do
  $SUDO ln -sf "$SCRIPT_DIR/venv/bin/$cmd" "$LINK_DIR/$cmd"
done

echo ""
echo "Done! You can now run these commands from any terminal:"
echo "  mountain-osint        -> Start the Web UI (recommended)"
echo "  mountain-osint-lite   -> Start the Terminal / Batch CLI"
if [[ "$LINK_DIR" == "$HOME/.local/bin" ]] && [[ ":$PATH:" != *":$HOME/.local/bin:"* ]]; then
  echo ""
  echo "Note: add $HOME/.local/bin to your PATH or open a new terminal."
fi
