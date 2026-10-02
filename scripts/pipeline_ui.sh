#!/usr/bin/env bash
# The Dagster UI on http://127.0.0.1:3000: the asset graph, every run with its
# logs and metadata, every check, and buttons to run or backfill any of it.
# Uses the same run history as the schedule (.dagster/).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export DAGSTER_HOME="$PWD/.dagster"
exec .venv/bin/dagster dev -h 127.0.0.1 -p 3000
