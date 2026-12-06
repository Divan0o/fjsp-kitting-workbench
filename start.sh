#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

PORT="${PORT:-8766}"
HOST="${HOST:-127.0.0.1}"
BG_MODE=0
OPEN_BROWSER=1

for arg in "$@"; do
  case "$arg" in
    --bg)
      BG_MODE=1
      ;;
    --no-open)
      OPEN_BROWSER=0
      ;;
    *)
      echo "[Error] 未知参数: $arg（支持 --bg, --no-open）"
      exit 1
      ;;
  esac
done

if [ ! -x ".venv/bin/python" ]; then
  echo "[Error] .venv 未就绪，请先创建 Python 3.12 虚拟环境并安装 requirements.txt。"
  exit 1
fi

# Ensure macOS system CA bundle is visible for HTTPS LLM API calls if Python default cafile is absent
if [ -z "${SSL_CERT_FILE:-}" ] && [ -f "/etc/ssl/cert.pem" ]; then
  export SSL_CERT_FILE="/etc/ssl/cert.pem"
fi

# Idempotent check: avoid failing when service is already alive
if curl -sf "http://${HOST}:${PORT}/api/state" >/dev/null 2>&1; then
  echo "[Info] FJSP-Kitting 工作台已在运行：http://${HOST}:${PORT}"
  if [ "$OPEN_BROWSER" -eq 1 ] && command -v open >/dev/null 2>&1; then
    open "http://${HOST}:${PORT}"
  fi
  exit 0
fi

# Build frontend if dist is missing
if [ ! -f "frontend/dist/index.html" ] && [ -d "frontend" ]; then
  echo "[Info] 正在构建前端静态资源..."
  (cd frontend && npm run build)
fi

if [ "$BG_MODE" -eq 1 ]; then
  PID="$(
    .venv/bin/python - "$HOST" "$PORT" << 'EOF'
import subprocess
import sys

host, port = sys.argv[1], sys.argv[2]
proc = subprocess.Popen(
    [".venv/bin/uvicorn", "backend.server:app", "--host", host, "--port", port],
    stdin=subprocess.DEVNULL,
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL,
    start_new_session=True,
    close_fds=True,
)
print(proc.pid)
EOF
  )"
  for _ in $(seq 1 30); do
    if curl -sf "http://${HOST}:${PORT}/api/state" >/dev/null 2>&1; then
      echo "[Info] 已在独立会话后台启动 FJSP-Kitting 工作台：http://${HOST}:${PORT} (PID: ${PID})"
      if [ "$OPEN_BROWSER" -eq 1 ] && command -v open >/dev/null 2>&1; then
        open "http://${HOST}:${PORT}"
      fi
      exit 0
    fi
    sleep 0.5
  done
  echo "[Error] 后台服务启动超时（PID: ${PID}），请检查端口 ${PORT}。"
  exit 1
fi

echo "[Info] 启动 FJSP-Kitting 人机协同调度工作台：http://${HOST}:${PORT}"
if [ "$OPEN_BROWSER" -eq 1 ]; then
  (
    for _ in $(seq 1 30); do
      if curl -sf "http://${HOST}:${PORT}/api/state" >/dev/null 2>&1; then
        if command -v open >/dev/null 2>&1; then
          open "http://${HOST}:${PORT}"
        fi
        exit 0
      fi
      sleep 0.5
    done
  ) &
fi

exec .venv/bin/uvicorn backend.server:app --host "$HOST" --port "$PORT"
