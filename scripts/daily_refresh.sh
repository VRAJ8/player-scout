#!/usr/bin/env bash
# Refresh the current season's events and confirm the index still builds.
# Only matches played since the last run are fetched; everything else is cached.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
mkdir -p logs
LOG="logs/refresh-$(date +%Y-%m-%d).log"

{
  echo "=== $(date '+%Y-%m-%d %H:%M:%S') refresh starting ==="
  source .venv/bin/activate
  python scripts/ingest_events.py --season 2627
  echo "=== rebuilding index ==="
  python -c "
from scout.pipeline_events import build_index
import logging; logging.basicConfig(level=logging.INFO, format='%(message)s')
idx = build_index()
print(f'index ready: {len(idx.frame)} players')
"
  echo "=== $(date '+%Y-%m-%d %H:%M:%S') done ==="
} >> "$LOG" 2>&1

find logs -name 'refresh-*.log' -mtime +14 -delete 2>/dev/null || true
