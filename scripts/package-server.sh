#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
export K_INFER_NATIVE_MODE="${K_INFER_NATIVE_MODE:-none}"
export K_INFER_NATIVE_BUNDLES="${K_INFER_NATIVE_BUNDLES:-$ROOT/native/bundles}"
case "$K_INFER_NATIVE_MODE" in
  none|macos-arm64-metal|linux-arm64-cuda-sm121|universal) ;;
  *) echo "Invalid K_INFER_NATIVE_MODE: $K_INFER_NATIVE_MODE"; exit 1 ;;
esac
echo "==> Packaging server with native distribution: $K_INFER_NATIVE_MODE"
# The runtime's generated.resources task verifies and embeds completed bundles. Never compiles native code.
./kotlin package -m server -f executable-jar
OUT="$ROOT/build/dist/server"
mkdir -p "$OUT"
cp "$ROOT/build/tasks/_server_executableJarJvm/server-jvm-executable.jar" "$OUT/k-infer-server.jar"
echo "Wrote $OUT/k-infer-server.jar"
