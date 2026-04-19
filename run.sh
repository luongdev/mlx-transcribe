#!/usr/bin/env bash
# run.sh — launch the real-time translator overlay.

set -euo pipefail

cd "$(dirname "$0")"

if [[ ! -d .venv ]]; then
  echo "✗ .venv not found. Run ./install.sh first." >&2
  exit 1
fi

# shellcheck disable=SC1091
source .venv/bin/activate

# Silence the Hugging Face progress-bar noise on every run.
export HF_HUB_DISABLE_PROGRESS_BARS=1
# Single-thread tokenizer — fewer context switches on the audio loop.
export TOKENIZERS_PARALLELISM=false

exec python main.py "$@"
