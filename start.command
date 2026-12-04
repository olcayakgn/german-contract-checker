#!/bin/bash
# Contract Checker — one-click setup + launch for macOS.
# Double-click this file in Finder, or run:  bash start.command
# Safe to run repeatedly: every step is skipped once it is done.

cd "$(dirname "$0")" || exit 1

say() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
die() { printf '\n\033[31mERROR: %s\033[0m\n' "$*"; read -r -p "Press Enter to close…"; exit 1; }

# ---------------------------------------------------------------- Homebrew
if ! command -v brew >/dev/null 2>&1 && [ -x /opt/homebrew/bin/brew ]; then
  eval "$(/opt/homebrew/bin/brew shellenv)"
fi
if ! command -v brew >/dev/null 2>&1; then
  say "Homebrew is missing - installing it (you will be asked for your Mac password)"
  /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)" || die "Homebrew install failed"
  eval "$(/opt/homebrew/bin/brew shellenv)"
fi

# ---------------------------------------------------------------- Tesseract OCR + German
if ! command -v tesseract >/dev/null 2>&1; then
  say "Installing Tesseract OCR"
  brew install tesseract || die "brew install tesseract failed"
fi
if ! tesseract --list-langs 2>&1 | grep -qx deu; then
  say "Installing Tesseract language packs (German)"
  brew install tesseract-lang || die "brew install tesseract-lang failed"
fi

# ---------------------------------------------------------------- uv
if ! command -v uv >/dev/null 2>&1 && [ -x "$HOME/.local/bin/uv" ]; then
  export PATH="$HOME/.local/bin:$PATH"
fi
if ! command -v uv >/dev/null 2>&1; then
  say "Installing uv (Python package manager)"
  curl -LsSf https://astral.sh/uv/install.sh | sh || die "uv install failed"
  export PATH="$HOME/.local/bin:$PATH"
fi

# ---------------------------------------------------------------- Python dependencies
say "Installing Python dependencies (first run downloads ~1-2 GB incl. the spaCy German model)"
uv sync --extra dev || die "uv sync failed"

# ---------------------------------------------------------------- .env + OpenRouter key
[ -f .env ] || cp .env.example .env
if grep -q "replace-me" .env; then
  say "OpenRouter API key"
  printf 'Paste your OpenRouter API key (starts with sk-or-), then press Enter: '
  read -r KEY
  if [ -n "$KEY" ]; then
    sed -i '' "s|^OPENROUTER_API_KEY=.*|OPENROUTER_API_KEY=$KEY|" .env
  else
    echo "No key entered - you can add it to .env later."
  fi
fi

# Skip Streamlit's first-run e-mail prompt
mkdir -p "$HOME/.streamlit"
[ -f "$HOME/.streamlit/credentials.toml" ] || printf '[general]\nemail = ""\n' > "$HOME/.streamlit/credentials.toml"

# ---------------------------------------------------------------- check + launch
say "Environment check"
uv run python -m contract_checker.doctor

say "Starting the app - it opens in your browser. Press Ctrl+C here (or close this window) to stop."
uv run streamlit run app.py
