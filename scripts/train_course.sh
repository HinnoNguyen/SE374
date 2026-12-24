#!/usr/bin/env bash
# Full VinDr internal split, seed 42, A/B1/B2 only.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${BACKUP:?Set BACKUP to a persistent storage directory}"
mkdir -p "$BACKUP"
python -u -m scripts.run_suite --backup "$BACKUP" --course "$@" 2>&1 | tee -a "$BACKUP/course.log"
