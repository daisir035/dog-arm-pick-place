#!/usr/bin/env bash
# Control-side entry point: run on the PC.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -f "$ROOT/deploy.env" ]]; then
  echo "缺少 deploy.env：cp deploy.env.example deploy.env 后按实际环境修改" >&2
  exit 2
fi
# shellcheck disable=SC1091
source "$ROOT/deploy.env"
case "$PLANNER_PYTHON" in /*) ;; *) PLANNER_PYTHON="$ROOT/$PLANNER_PYTHON" ;; esac
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=10)

case "${1:-}" in
  gui)
    export PYTHONPATH="$ROOT/shared:$ROOT/control"
    export DOG_PIPER_GPU_PYTHON="$GPU_PYTHON" DOG_PIPER_SAM3_SOURCE="$SAM3_SOURCE"
    export DOG_PIPER_SAM3_CHECKPOINT="$SAM3_CHECKPOINT" DOG_PIPER_SERVER_ROOT="$SERVER_ROOT"
    exec "$PLANNER_PYTHON" "$ROOT/control/arm_console.py" --host "$SERVER_HOST" \
      --bind "$CONSOLE_BIND" --port "$CONSOLE_PORT" --viewer-port "$VIEWER_PORT"
    ;;
  deploy)
    # Only server/ and shared/ reach the board. runs/ and server.env stay put.
    "${SSH[@]}" "$SERVER_HOST" "test -x '$SERVER_PYTHON' && mkdir -p '$SERVER_ROOT'"
    rsync -a --delete --exclude=__pycache__ --exclude=server.env --exclude=.venv \
      -e "ssh -o BatchMode=yes -o ConnectTimeout=10" \
      "$ROOT/server" "$ROOT/shared" "$SERVER_HOST:$SERVER_ROOT/"
    "${SSH[@]}" "$SERVER_HOST" "printf 'DOG_PIPER_SERVER_PYTHON=%q\nDOG_PIPER_CAN=%q\n' '$SERVER_PYTHON' '$ARM_CAN' > '$SERVER_ROOT/server/server.env'"
    "${SSH[@]}" "$SERVER_HOST" "'$SERVER_ROOT/server/run_server.sh' grab --object 'deploy check' > /dev/null" \
      && echo "已部署到 $SERVER_HOST:$SERVER_ROOT"
    ;;
  status)
    exec "${SSH[@]}" "$SERVER_HOST" "'$SERVER_ROOT/server/run_server.sh' status"
    ;;
  test)
    shift
    # DOG_PIPER_TEST_PATH adds the arm and camera SDKs where they are not in the venv.
    cd "$ROOT/tests"
    PYTHONPATH="$ROOT/shared:$ROOT/control:$ROOT/server:${DOG_PIPER_TEST_PATH:-}" \
      exec "$PLANNER_PYTHON" -m unittest discover -s . -p 'test_*.py' "$@"
    ;;
  *)
    printf 'Usage: %s {gui|deploy|status|test}\n' "$0" >&2
    exit 2
    ;;
esac
