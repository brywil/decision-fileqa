#!/bin/bash
# Download the four GGUF sets (three decision models + one generative control)
# into a flat local dir for the decision-fileqa experiment. Only the files the
# models table actually needs are fetched; a snapshot would cost ~3x more.
#
# The downloads land on local disk, never on a NAS mount: the point of a
# decision test is repeatable, quick, cold-page-cache runs.
#
# Usage: ./fetch.sh [dest_dir]   (default ~/models/decision-fileqa)
set -u
DEST="${1:-$HOME/models/decision-fileqa}"
LOG=/tmp/opencode/decision-fileqa-fetch.log
mkdir -p "$DEST" "$(dirname "$LOG")"
: > "$LOG"

fetch () { # repo, file...
  repo=$1; shift
  for f in "$@"; do
    if [ -s "$DEST/$f" ]; then
      echo "[$(date '+%a %T')] have $f ($(( $(stat -c%s "$DEST/$f") / 1024 / 1024 )) MB)"
      continue
    fi
    echo "[$(date '+%a %T')] fetching $repo/$f -> $DEST" | tee -a "$LOG"
    hf download "$repo" "$f" --local-dir "$DEST" >>"$LOG" 2>&1 || {
      echo "[$(date '+%a %T')] FAILED $f; last lines:"; tail -n 4 "$LOG"; return 1; }
  done
}

fetch LiquidAI/d1-2B-GGUF                d1-2B-Q8_0.gguf mmproj-d1-2B-F16.gguf || true
fetch LiquidAI/d1-Omni-2B-GGUF           d1-Omni-2B-Q8_0.gguf mmproj-d1-Omni-2B-F16.gguf || true
fetch LiquidAI/d1-3B-GGUF               d1-3B-Q8_0.gguf mmproj-d1-3B-F16.gguf || true
fetch LiquidAI/d1-omni-600M-GGUF        d1-omni-600M-F16.gguf mmproj-d1-omni-600M-F16.gguf || true
fetch zaharinea/T-Decision-1-4B-SystemOne-GGUF T-Decision-1-4B-SystemOne-Q4_K_M.gguf mmproj-T-Decision-1-4B-BF16.gguf || true
fetch ggml-org/gemma-4-E4B-it-GGUF      gemma-4-E4B-it-Q8_0.gguf mmproj-gemma-4-E4B-it-BF16.gguf || true

echo "[$(date '+%a %T')] contents of $DEST:"
ls -lh "$DEST" | awk 'NR>1 {printf "  %12s  %s\n", $5, $NF}'
