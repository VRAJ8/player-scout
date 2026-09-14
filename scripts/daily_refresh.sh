#!/usr/bin/env bash
# Refresh the current season and rebuild the index. Run daily.
#
# Only the newest season is re-scraped -- finished seasons never change, and
# their cached tables are reused, so this is a short job.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

mkdir -p logs
LOG="logs/refresh-$(date +%Y-%m-%d).log"

{
  echo "=== $(date '+%Y-%m-%d %H:%M:%S') refresh starting ==="
  source .venv/bin/activate
  python scripts/ingest.py --current
  echo "=== rebuilding index ==="
  python -c "
from scout.pipeline import build_index
import logging; logging.basicConfig(level=logging.INFO, format='%(message)s')
idx = build_index()
print(f'index ready: {len(idx.frame)} players')
"
  echo "=== $(date '+%Y-%m-%d %H:%M:%S') done ==="
} >> "$LOG" 2>&1

# Keep a fortnight of logs.
find logs -name 'refresh-*.log' -mtime +14 -delete 2>/dev/null || true
