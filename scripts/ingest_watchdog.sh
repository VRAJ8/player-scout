#!/bin/bash
# Unstick a WhoScored ingest whose browser has stopped answering.
#
#   nohup scripts/ingest_watchdog.sh > /dev/null 2>&1 &
#
# An ad-heavy match page can leave Chrome unresponsive while soccerdata waits
# on it forever. Closing that Chrome makes soccerdata treat it as a crash:
# it starts a fresh browser and retries the match, losing nothing.
#
# Every minute: if an ingest_events.py process is running and the newest
# logs/backfill_*.log hasn't been written for STALL seconds, kill the Chrome
# processes that are direct children of the ingest -- never any other Chrome.
# Exits once no ingest has been running for 10 minutes (a chain of league
# runs has a short gap between leagues).

cd "$(dirname "$0")/.." || exit 1
STALL=${STALL:-300}
PATTERN=${PATTERN:-scripts/ingest_events.py}
LOG=logs/watchdog.log
idle=0

say() { echo "$(date '+%F %T') $*" >> "$LOG"; }
say "started (stall threshold ${STALL}s)"

while :; do
    # Every match, not just the first: a wrapper that launches the ingest
    # (a shell loop over leagues, say) matches the pattern too, and it has
    # no Chrome children -- only the Python process does.
    py=$(pgrep -f "$PATTERN" | tr '\n' ' ')
    if [ -z "$py" ]; then
        idle=$((idle + 60))
        if [ "$idle" -ge 600 ]; then say "no ingest for 10 min; exiting"; exit 0; fi
        sleep 60; continue
    fi
    idle=0

    active=$(ls -t logs/backfill_*.log 2>/dev/null | grep -v chain | head -1)
    if [ -n "$active" ]; then
        age=$(( $(date +%s) - $(stat -f %m "$active") ))
        if [ "$age" -ge "$STALL" ]; then
            chromes=$(for p in $py; do for c in $(pgrep -P "$p"); do
                ps -o command= -p "$c" | grep -q "Google Chrome" && echo "$c"
            done; done)
            if [ -n "$chromes" ]; then
                say "$active silent ${age}s; killing Chrome $(echo $chromes) (ingest pids $py)"
                kill $chromes
                sleep "$STALL"      # give soccerdata time to restart and log again
                continue
            fi
            say "$active silent ${age}s but ingest pids $py have no Chrome child; leaving it"
        fi
    fi
    sleep 60
done
