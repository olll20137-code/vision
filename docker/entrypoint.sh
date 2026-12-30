#!/bin/bash
set -u

stopping=0
worker_supervisor_pid=""
api_supervisor_pid=""

supervise() {
  local name="$1"
  shift
  local status=0

  while [[ "$stopping" -eq 0 ]]; do
    echo "Voxa supervisor: starting ${name}" >&2
    if "$@"; then
      status=0
    else
      status=$?
    fi

    if [[ "$stopping" -eq 0 ]]; then
      echo "Voxa supervisor: ${name} exited with status ${status}; restarting in 5 seconds" >&2
      sleep 5
    fi
  done
}

shutdown() {
  stopping=1
  for pid in "$api_supervisor_pid" "$worker_supervisor_pid"; do
    if [[ -n "$pid" ]]; then
      kill "$pid" 2>/dev/null || true
    fi
  done
  for pid in "$api_supervisor_pid" "$worker_supervisor_pid"; do
    if [[ -n "$pid" ]]; then
      wait "$pid" 2>/dev/null || true
    fi
  done
}

trap shutdown INT TERM

supervise worker voxa-worker &
worker_supervisor_pid=$!

supervise api uvicorn voxa_vision.api:app --host 0.0.0.0 --port 8000 &
api_supervisor_pid=$!

while kill -0 "$worker_supervisor_pid" 2>/dev/null && kill -0 "$api_supervisor_pid" 2>/dev/null; do
  sleep 2
done

shutdown
