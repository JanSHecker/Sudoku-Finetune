#!/usr/bin/env bash
# Starts (or resumes) the experiment queue. vast.ai runs this on every
# container start via --onstart-cmd. That covers the resume after an
# interruptible instance was outbid and paused: finished jobs are skipped and
# training continues from its newest checkpoint. Also run once by hand after
# setup_vast.sh. Safe to run any number of times.
cd "${VAST_REPO:-/workspace/Finetune}" 2>/dev/null || exit 0
EXP=experiments/2026-12-deduction-v4
mkdir -p "$EXP/state"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$EXP/state/restarts.log"; }

[ -f "$EXP/state/SETUP_OK" ] || { log "setup not finished; queue not started"; exit 0; }
[ -f "$EXP/state/DONE" ] && { log "queue already finished; nothing to do"; exit 0; }
[ -f "$EXP/state-smoke/DONE" ] || { log "GPU smoke test has not passed; queue not started"; exit 1; }
# PID file instead of pgrep (procps is not guaranteed in the image). The
# cmdline check stops a stale PID from a previous boot matching another process.
PIDFILE="$EXP/state/queue.pid"
if [ -f "$PIDFILE" ]; then
  pid=$(cat "$PIDFILE")
  if kill -0 "$pid" 2>/dev/null && { [ ! -r "/proc/$pid/cmdline" ] || tr '\0' ' ' < "/proc/$pid/cmdline" | grep -q run_experiments; }; then
    log "queue already running (pid $pid)"; exit 0
  fi
fi

PY=$(command -v python || echo /opt/conda/bin/python)
# The onstart command stores only the two instance variables for SSH launches.
# /etc/environment can include unquoted CUDA constraints and is not shell code.
if [ -f /root/.vast-sudoku-env ]; then
    set -a; . /root/.vast-sudoku-env; set +a
fi
if [ -z "${CONTAINER_ID:-}" ] || [ -z "${CONTAINER_API_KEY:-}" ] || ! command -v vastai >/dev/null; then
    log "automatic instance stop unavailable; check Vast credentials and CLI"; exit 1
fi
if [ -f "$EXP/state/stop-epoch" ]; then
    bash "$EXP/budget_guard.sh" || exit 1
fi
DETACH=$(command -v setsid || true)
$DETACH nohup "$PY" "$EXP/run_experiments.py" >> "$EXP/queue.log" 2>&1 < /dev/null &
echo $! > "$PIDFILE"
log "queue started (pid $!)"
