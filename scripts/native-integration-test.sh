#!/usr/bin/env bash
# Fresh-process native acceptance check: relocate a packaged distribution, start from an empty
# cache, load JNI/Triton only from the bundle, and exercise the real server API.
#
# Usage:
#   TRITON_MODEL_REPOSITORY=<triton repo> TRITON_MODEL_NAME=<chat model> \
#     scripts/native-integration-test.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MODE="${K_INFER_NATIVE_MODE:-macos-arm64-metal}"
BUNDLES="${K_INFER_NATIVE_BUNDLES:-$ROOT/build/native/bundles}"
APP_JAR="${K_INFER_APP_JAR:-$ROOT/build/tasks/_server_executableJarJvm/server-jvm-executable.jar}"
MODELS="${TRITON_MODEL_REPOSITORY:?Set TRITON_MODEL_REPOSITORY to a Triton model repository}"
MODEL="${TRITON_MODEL_NAME:?Set TRITON_MODEL_NAME to a chat-capable model in that repository}"
# The server binds 8080; the port is not configurable today.
PORT=8080

[ -d "$BUNDLES/$MODE" ] || { echo "No packaged bundle at $BUNDLES/$MODE"; exit 1; }
[ -f "$APP_JAR" ] || { echo "No application jar at $APP_JAR"; exit 1; }
if curl -fsS -m 2 "http://127.0.0.1:$PORT/health" > /dev/null 2>&1; then
  echo "Port $PORT is already serving; stop that process before running this acceptance check."; exit 1
fi

WORK="$(mktemp -d "${TMPDIR:-/tmp}/k-infer-native-it.XXXXXX")"
cleanup() { [ -n "${SERVER_PID:-}" ] && kill "$SERVER_PID" 2>/dev/null || true; rm -rf "$WORK"; }
trap cleanup EXIT

# Relocate: the bundle is copied away from its build location, and resources are served from a
# directory on the classpath exactly as they would be from inside a packaged jar.
echo "==> Relocating distribution into $WORK"
mkdir -p "$WORK/resources/native" "$WORK/home/Library/Caches" "$WORK/cache" "$WORK/empty"
cp -R "$BUNDLES/$MODE" "$WORK/resources/native/$MODE"
cp -R "$BUNDLES/$MODE" "$WORK/explicit"
cp -R "$BUNDLES/$MODE" "$WORK/tampered"
case "$MODE" in
  macos-*) SUFFIX=dylib ;;
  linux-*) SUFFIX=so ;;
  *) echo "Unsupported native platform: $MODE"; exit 1 ;;
esac
printf 'tampered' >> "$WORK/tampered/lib/libtritonserver.$SUFFIX"

# Flatten the packaged launcher jar so the relocated copy runs on a plain classpath.
mkdir -p "$WORK/app"
( cd "$WORK/app" && unzip -q "$APP_JAR" )
# Ensure negative cases have no embedded native resources, even when the input jar includes them.
rm -rf "$WORK/app/BOOT-INF/classes/native"
for jar in "$WORK"/app/BOOT-INF/lib/*.jar; do
  if unzip -l "$jar" 'native/*' > /dev/null 2>&1; then zip -qd "$jar" 'native/*'; fi
done
CP="$WORK/app/BOOT-INF/classes:$WORK/app/BOOT-INF/lib/*"

export HOME="$WORK/home"
export XDG_CACHE_HOME="$WORK/cache"
export TRITON_MODEL_REPOSITORY="$MODELS" TRITON_MODEL_NAME="$MODEL"
unset TRITON_HOME TRITON_RUNTIME_DIR TRITON_BACKEND_DIR LD_LIBRARY_PATH LD_PRELOAD 2>/dev/null || true
for name in $(env | cut -d= -f1); do
  case "$name" in DYLD_*) unset "$name" ;; esac
done
CHECK=org.gsio.kkt.runtime.NativeIntegrationCheck
case "$MODE" in
  macos-*) CACHE_ROOT="$WORK/home/Library/Caches/k-infer/native/$MODE" ;;
  *) CACHE_ROOT="$WORK/cache/k-infer/native/$MODE" ;;
esac

# -Duser.home keeps the macOS cache inside the work directory; $HOME alone does not affect it.
jrun() { ( cd "$WORK" && java -Duser.home="$WORK/home" "$@" ); }
check() { jrun -cp "$1:$CP" "$CHECK" "$MODELS"; }

echo "==> Cold cache: provision, verify, load, infer"
check "$WORK/resources"
echo "==> Warm cache: reuse the already verified bundle"
check "$WORK/resources"

echo "==> Parallel cold starts against one empty cache"
rm -rf "$WORK/home/Library/Caches/k-infer" "$WORK/cache"; mkdir -p "$WORK/cache"
pids=()
for i in 1 2 3; do
  ( cd "$WORK" && java -Duser.home="$WORK/home" -cp "$WORK/resources:$CP" "$CHECK" "$MODELS" > "$WORK/parallel-$i.log" 2>&1 ) &
  pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
for i in 1 2 3; do
  grep -q NATIVE_INTEGRATION_OK "$WORK/parallel-$i.log" || { echo "parallel-$i failed:"; tail -5 "$WORK/parallel-$i.log"; status=1; }
done
[ "$status" -eq 0 ] || exit 1
promoted="$(find "$CACHE_ROOT" -maxdepth 1 -type d ! -path "$CACHE_ROOT" | wc -l | tr -d ' ')"
[ "$promoted" = "1" ] || { echo "Expected exactly one promoted bundle, found $promoted"; exit 1; }
echo "    one promoted bundle, three successful parallel starts"

expect_failure() {
  local label="$1" classpath="$2" needle="$3"; shift 3
  echo "==> $label"
  if ( cd "$WORK" && env "$@" java -Duser.home="$WORK/home" -cp "$classpath:$CP" "$CHECK" "$MODELS" ) > "$WORK/fail.log" 2>&1; then
    echo "Expected a failure for: $label"; tail -5 "$WORK/fail.log"; exit 1
  fi
  grep -q "$needle" "$WORK/fail.log" || { echo "Missing expected diagnostic '$needle':"; tail -10 "$WORK/fail.log"; exit 1; }
}

expect_failure "No bundle for this platform is reported, never substituted from the system" \
  "$WORK/empty" "No system Triton installation is searched"
expect_failure "Invalid explicit runtime override fails clearly" \
  "$WORK/resources" "Invalid explicit native runtime" TRITON_RUNTIME_DIR="$WORK/empty"
expect_failure "Backend override without an explicit runtime is rejected" \
  "$WORK/resources" "requires TRITON_RUNTIME_DIR" TRITON_BACKEND_DIR="$WORK/explicit/backends"
expect_failure "Tampered bundle file is rejected" \
  "$WORK/resources" "integrity failure" TRITON_RUNTIME_DIR="$WORK/tampered"

echo "==> Valid explicit override selects the relocated directory without any embedded bundle"
( cd "$WORK" && TRITON_RUNTIME_DIR="$WORK/explicit" java -Duser.home="$WORK/home" -cp "$WORK/empty:$CP" "$CHECK" "$MODELS" )

echo "==> Real server API on a fresh cache"
rm -rf "$WORK/home/Library/Caches/k-infer" "$WORK/cache"; mkdir -p "$WORK/cache"
( cd "$WORK" && K_INFER_BACKEND=triton-metal java -Duser.home="$WORK/home" \
    -cp "$WORK/resources:$CP" org.gsio.kkt.server.ApplicationKt > "$WORK/server.log" 2>&1 ) &
SERVER_PID=$!
for _ in $(seq 1 150); do
  curl -fsS "http://127.0.0.1:$PORT/health" > "$WORK/health.json" 2>/dev/null && grep -q '"state":"ready"' "$WORK/health.json" && break
  sleep 2
done
grep -q '"state":"ready"' "$WORK/health.json" || { echo "Server did not become ready:"; cat "$WORK/health.json"; tail -30 "$WORK/server.log"; exit 1; }
python3 - "$WORK/health.json" <<'PY'
import json, sys
h = json.load(open(sys.argv[1]))
assert h["serverReady"] and h["modelReady"], f"server/model not ready: {h}"
print("health:", h["mode"], "triton", h["tritonApiVersion"], "model", h["modelName"], "load", h["modelLoad"]["state"])
PY
curl -fsS "http://127.0.0.1:$PORT/v1/models" > "$WORK/models.json"
python3 -c 'import json,sys;print("models:",[m["id"] for m in json.load(open(sys.argv[1]))["data"]])' "$WORK/models.json"
curl -fsS -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with the word ready.\"}],\"max_tokens\":8}" \
  > "$WORK/chat.json"
python3 - "$WORK/chat.json" <<'PY'
import json, sys
body = json.load(open(sys.argv[1]))
content = body["choices"][0]["message"]["content"]
assert content.strip(), f"empty completion: {body}"
print("completion:", content.strip()[:60])
PY
grep -E "Started Triton Server" "$WORK/server.log" | tail -1

echo
echo "All native integration checks passed."
