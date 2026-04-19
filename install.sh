#!/usr/bin/env bash
# install.sh — one-shot setup for the real-time translator.
# Creates .venv, installs deps, and pre-downloads MLX models so the first
# run doesn't stall on a cold cache.

set -euo pipefail

cd "$(dirname "$0")"

# ---- sanity: Apple Silicon only ---------------------------------------
ARCH="$(uname -m)"
if [[ "$ARCH" != "arm64" ]]; then
  echo "✗ This app requires Apple Silicon (arm64). Detected: $ARCH" >&2
  exit 1
fi

# ---- sanity: python 3.10+ ---------------------------------------------
if ! command -v python3 >/dev/null 2>&1; then
  echo "✗ python3 not found. Install Python 3.10+ (brew install python@3.12)." >&2
  exit 1
fi

PY_VER="$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
PY_MAJOR="${PY_VER%%.*}"
PY_MINOR="${PY_VER##*.}"
if (( PY_MAJOR < 3 || (PY_MAJOR == 3 && PY_MINOR < 10) )); then
  echo "✗ Python 3.10+ required (have $PY_VER)." >&2
  exit 1
fi

echo "▸ Python $PY_VER on $ARCH — OK"

# ---- venv --------------------------------------------------------------
if [[ ! -d .venv ]]; then
  echo "▸ Creating virtualenv at .venv"
  python3 -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate

echo "▸ Upgrading pip"
python -m pip install --upgrade pip wheel >/dev/null

echo "▸ Installing requirements"
pip install -r requirements.txt

# ---- check BlackHole ---------------------------------------------------
echo "▸ Checking for BlackHole 2ch"
if ! python - <<'PY'
import sys
import sounddevice as sd
ok = any("BlackHole 2ch" in d["name"] and d["max_input_channels"] > 0
        for d in sd.query_devices())
sys.exit(0 if ok else 1)
PY
then
  cat >&2 <<'MSG'
⚠  BlackHole 2ch not detected as an input device.
   Install it:    brew install blackhole-2ch
   Then in Audio MIDI Setup, create a Multi-Output Device that includes
   your speakers/headphones AND BlackHole 2ch, and set it as the system
   output. Re-run this script (or just ./run.sh) afterwards.
MSG
fi

# ---- warm model cache --------------------------------------------------
echo "▸ Pre-downloading MLX models (this may take a while on first run)"
python - <<'PY'
import numpy as np
# Whisper: pull weights + warm MLX graph
try:
    import mlx_whisper
    mlx_whisper.transcribe(
        np.zeros(16000, dtype=np.float32),
        path_or_hf_repo="mlx-community/whisper-tiny.en-mlx",
        language="en", fp16=True,
    )
    print("  • whisper-tiny.en-mlx ready")
except Exception as e:
    print(f"  ! whisper prefetch failed: {e}")

# Translator LLM (respects TRANSLATE_MODEL env var if set)
import os
TRANS_MODEL = os.environ.get("TRANSLATE_MODEL",
                              "mlx-community/Qwen2.5-1.5B-Instruct-4bit")
try:
    from mlx_lm import load
    load(TRANS_MODEL)
    print(f"  • {TRANS_MODEL} ready")
except Exception as e:
    print(f"  ! translator prefetch failed: {e}")
PY

echo ""
echo "✓ Install complete. Run the app with:  ./run.sh"
