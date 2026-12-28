#!/bin/bash
set -eu

voxa-worker &
worker_pid=$!

uvicorn voxa_vision.api:app --host 0.0.0.0 --port 8000 &
api_pid=$!

shutdown() {
  kill "$api_pid" "$worker_pid" 2>/dev/null || true
  wait "$api_pid" "$worker_pid" 2>/dev/null || true
}
trap shutdown INT TERM

set +e
wait -n "$api_pid" "$worker_pid"
status=$?
set -e
shutdown
exit "$status"
