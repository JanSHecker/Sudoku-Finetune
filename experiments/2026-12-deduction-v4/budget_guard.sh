#!/usr/bin/env bash
# On the rented instance only. Run before setup with the actual billing start
# (Unix seconds) and all-in USD/hour. A restart reuses the saved deadline.
set -eo pipefail
EXP=experiments/2026-12-deduction-v4
S="$EXP/state"
mkdir -p "$S"
if [ -f /root/.vast-sudoku-env ]; then
    set -a; . /root/.vast-sudoku-env; set +a
fi
: "${CONTAINER_ID:?Vast container ID missing}" "${CONTAINER_API_KEY:?Vast stop credentials missing}"
command -v vastai >/dev/null || python -m pip install -q vastai
if [ ! -f "$S/stop-epoch" ]; then
    deadline=$(python - "${1:?billing start epoch}" "${2:?USD per hour}" <<'PY'
import sys, time, math
start, rate = int(sys.argv[1]), float(sys.argv[2])
if not (0 < start <= time.time() and math.isfinite(rate) and rate > 0):
    sys.exit("Invalid rental start or price")
# Reserve $0.50 for shutdown, data transfer and storage. This estimates
# running charges only and is not a provider-enforced spending limit.
print(start + int(8.50 * 3600 / rate))
PY
)
    echo "$deadline" > "$S/stop-epoch"
fi
until_epoch=$(cat "$S/stop-epoch")
[[ "$until_epoch" =~ ^[0-9]+$ ]] || exit 1
if [ "${1:-}" = --watch ]; then
    remaining=$((until_epoch - $(date +%s)))
    if [ "$remaining" -gt 0 ]; then sleep "$remaining"; fi
    for attempt in 1 2 3; do
        echo "Budget timer expired. Requesting stop for $CONTAINER_ID."
        if timeout 30 vastai stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY"; then exit 0; fi
        sleep 10
    done
    exit 1
fi
echo "Estimated stop time $(date -u -d "@$until_epoch" +%FT%TZ)"
if [ -f "$S/guard.pid" ]; then
    pid=$(cat "$S/guard.pid")
    if [ -r "/proc/$pid/cmdline" ] && tr '\0' ' ' < "/proc/$pid/cmdline" | grep -q 'budget_guard.sh.*--watch'; then
        [ "$until_epoch" -gt "$(date +%s)" ]; exit
    fi
fi
nohup bash "$EXP/budget_guard.sh" --watch >> "$S/guard.log" 2>&1 < /dev/null &
echo $! > "$S/guard.pid"
[ "$until_epoch" -gt "$(date +%s)" ]
