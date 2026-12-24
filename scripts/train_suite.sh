#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${BACKUP:?Set BACKUP to a persistent volume path}"
mkdir -p "$BACKUP"
export PYTHONUNBUFFERED=1
python -m scripts.run_suite --backup "$BACKUP" "$@" 2>&1 | tee -a "$BACKUP/suite.log"
