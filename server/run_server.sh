#!/usr/bin/env bash
# Server-side entry point on the robot board; the console calls it over SSH.
set -euo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "$ROOT_DIR/server/server.env" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT_DIR/server/server.env"
fi
PYTHON="${DOG_PIPER_SERVER_PYTHON:-$ROOT_DIR/.venv/bin/python}"
export PYTHONPATH="$ROOT_DIR/shared:$ROOT_DIR/server"
export DOG_PIPER_CAN="${DOG_PIPER_CAN:-can1}"
export DOG_PIPER_SAM3_URL="${DOG_PIPER_SAM3_URL:-http://127.0.0.1:8603}"
export DOG_PIPER_PLAN_URL="${DOG_PIPER_PLAN_URL:-http://127.0.0.1:8604}"
SERVER="$ROOT_DIR/server"
RUNS="$ROOT_DIR/runs"

NEEDS_LOCK=false
case "${1:-}" in camera|switch|status|check|gc|enable|home|can-reset) NEEDS_LOCK=true ;; esac
for argument in "$@"; do
  if [[ "$argument" == --execute ]]; then NEEDS_LOCK=true; fi
done
if [[ "$NEEDS_LOCK" == true && "${DOG_PIPER_TASK_LOCKED:-}" != 1 ]]; then
  mkdir -p "$RUNS"
  exec flock -n -E 75 "$RUNS/.hardware-task.lock" env DOG_PIPER_TASK_LOCKED=1 "$0" "$@"
fi
if [[ "${1:-}" == gc ]]; then
  exec "$PYTHON" "$ROOT_DIR/shared/arm_only_retention.py" gc --root "$RUNS/gui" "${@:2}"
fi
if [[ -n "${DOG_PIPER_GUI_JOB_ID:-}" && "${DOG_PIPER_RETENTION_WRAPPED:-}" != 1 ]]; then
  exec "$PYTHON" "$ROOT_DIR/shared/arm_only_retention.py" run \
    --root "$RUNS/gui" --job-id "$DOG_PIPER_GUI_JOB_ID" -- "$0" "$@"
fi
case "${1:-}" in
  status)
    exec "$PYTHON" "$SERVER/arm_only_edge_status.py"
    ;;
  enable|home|can-reset)
    exec "$PYTHON" "$SERVER/arm_only_maintain.py" "$1"
    ;;
  check)
    "$PYTHON" "$SERVER/arm_only_plan_client.py" check
    exec "$PYTHON" "$SERVER/arm_only_sam3_client.py" check --url "$DOG_PIPER_SAM3_URL"
    ;;
  camera)
    exec "$PYTHON" "$SERVER/arm_only_sam3_client.py" "$@" --url "$DOG_PIPER_SAM3_URL"
    ;;
esac
exec "$PYTHON" "$SERVER/arm_only_workflow.py" "$@"
