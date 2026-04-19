#!/usr/bin/env bash
# stop.sh — gracefully stop the running translator overlay.
# Sends SIGTERM first (main.py has a handler that drains the pipeline),
# then escalates to SIGKILL if it doesn't exit.

set -euo pipefail

cd "$(dirname "$0")"

APP_DIR="$(pwd -P)"
# Match any python interpreter running this project's main.py.
PATTERN="${APP_DIR}/.*main\.py|${APP_DIR}/\.venv/bin/python"

# pgrep -f matches against the full command line.
PIDS="$(pgrep -f "${APP_DIR}/main.py" || true)"

if [[ -z "$PIDS" ]]; then
  echo "✓ No running translator process found."
  exit 0
fi

echo "▸ Found translator PIDs: $PIDS"
echo "▸ Sending SIGTERM"
# shellcheck disable=SC2086
kill -TERM $PIDS 2>/dev/null || true

# Wait up to 5s for graceful shutdown.
for _ in 1 2 3 4 5 6 7 8 9 10; do
  STILL="$(pgrep -f "${APP_DIR}/main.py" || true)"
  [[ -z "$STILL" ]] && { echo "✓ Stopped cleanly."; exit 0; }
  sleep 0.5
done

echo "▸ Still alive, escalating to SIGKILL: $STILL"
# shellcheck disable=SC2086
kill -KILL $STILL 2>/dev/null || true
sleep 0.3

FINAL="$(pgrep -f "${APP_DIR}/main.py" || true)"
if [[ -z "$FINAL" ]]; then
  echo "✓ Stopped."
else
  echo "✗ Failed to stop PIDs: $FINAL" >&2
  exit 1
fi
