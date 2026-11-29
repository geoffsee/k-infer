#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

SERVER_LOG="${ROOT}/build/dev-server.log"
mkdir -p "${ROOT}/build"

cleanup() {
  if [[ -n "${SERVER_PID:-}" ]] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "Stopping server (pid ${SERVER_PID})"
    kill "${SERVER_PID}" 2>/dev/null || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if curl -sf "http://127.0.0.1:8080/health" >/dev/null 2>&1; then
  echo "Reusing chat server already on :8080"
else
  echo "Starting chat server…"
  if [[ -f .env.secrets ]]; then
    set -a
    # shellcheck disable=SC1091
    source .env.secrets
    set +a
  fi
  ./kotlin run -m server >"${SERVER_LOG}" 2>&1 &
  SERVER_PID=$!

  echo "Waiting for health (log: ${SERVER_LOG})"
  for _ in $(seq 1 90); do
    if curl -sf "http://127.0.0.1:8080/health" >/dev/null 2>&1; then
      echo "Server ready."
      break
    fi
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
      echo "Server exited early. Last log lines:"
      tail -n 40 "${SERVER_LOG}" || true
      exit 1
    fi
    sleep 1
  done
  if ! curl -sf "http://127.0.0.1:8080/health" >/dev/null 2>&1; then
    echo "Timed out waiting for server. Last log lines:"
    tail -n 40 "${SERVER_LOG}" || true
    exit 1
  fi
fi

echo "Starting web app…"
./kotlin run -m webApp
