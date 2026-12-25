#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# Usage: package-desktop.sh [--app | --dmg]
#   (default)  executable jars and a launcher that runs from a checkout
#   --app      standalone macOS k-infer.app with its own Java runtime and server
#   --dmg      the same app inside a disk image
FORMAT=jar
case "${1:-}" in
  "") ;;
  --app) FORMAT=app ;;
  --dmg) FORMAT=dmg ;;
  *) echo "Unknown option: $1 (expected --app or --dmg)" >&2; exit 2 ;;
esac

OUT_DIR="${ROOT}/build/dist/desktop"
SERVER_DIR="${OUT_DIR}"
mkdir -p "${OUT_DIR}"
if [[ "${FORMAT}" != jar ]]; then
  [[ "$(uname -s)" == Darwin ]] || { echo "--app and --dmg need macOS" >&2; exit 1; }
  # Copied into k-infer.app/Contents/server by the jpackage task.
  SERVER_DIR="${ROOT}/build/dist/app-content/server"
  rm -rf "${SERVER_DIR}"
  mkdir -p "${SERVER_DIR}"
fi

export K_INFER_NATIVE_MODE="${K_INFER_NATIVE_MODE:-none}"
export K_INFER_NATIVE_BUNDLES="${K_INFER_NATIVE_BUNDLES:-$ROOT/native/bundles}"
# Embed the same selected bundle(s) into the server through the Toolchain build graph.
bash "$ROOT/scripts/package-server.sh"
cp "$ROOT/build/dist/server/k-infer-server.jar" "$SERVER_DIR/k-infer-server.jar"
# The checkout-based desktop bootstrap is unchanged. Supply its child with the verified
# relocated sidecar runtime too, so it does not depend on a build-machine SDK directory.
development=()
if [[ "${K_INFER_NATIVE_DEVELOPMENT:-false}" == true ]]; then development=(--development); fi
./kotlin run -m dev-tools -- native assemble \
  --bundles "$K_INFER_NATIVE_BUNDLES" --mode "$K_INFER_NATIVE_MODE" \
  --output "$SERVER_DIR" ${development[@]+"${development[@]}"}

if [[ "${FORMAT}" != jar ]]; then
  echo "==> Building k-infer.app with jpackage"
  LOG="$ROOT/build/dist/app-content/jpackage.log"
  ./kotlin do jpackage -m desktopApp | tee "$LOG"
  APP="$OUT_DIR/k-infer.app"
  rm -rf "$APP"
  ditto "$ROOT/build/tasks/_desktopApp_jpackage@jpackage/dist/k-infer.app" "$APP"
  [[ -f "$APP/Contents/server/k-infer-server.jar" ]] || { echo "Server jar missing from $APP" >&2; exit 1; }
  echo "Wrote $APP"
  if [[ "${FORMAT}" == dmg ]]; then
    # An app image can only be wrapped by the same jpackage version that built it.
    JPACKAGE="$(sed -n 's|.*Running \(.*/jpackage\) --type .*|\1|p' "$LOG" | head -1)"
    [[ -x "$JPACKAGE" ]] || { echo "Could not tell which jpackage built $APP" >&2; exit 1; }
    rm -f "$OUT_DIR"/k-infer-*.dmg
    "$JPACKAGE" --type dmg --app-image "$APP" --name k-infer --app-version 1.0.0 --dest "$OUT_DIR"
    echo "Wrote $(ls "$OUT_DIR"/k-infer-*.dmg)"
  fi
  exit 0
fi

echo "==> Packaging desktopApp executable jar"
./kotlin package -m desktopApp -f executable-jar

LATEST="$ROOT/build/tasks/_desktopApp_executableJarJvm/desktopApp-jvm-executable.jar"
if [[ ! -f "${LATEST}" ]]; then
  echo "No desktop jar found under build/. Check ./kotlin package output."
  exit 1
fi

cp -f "${LATEST}" "${OUT_DIR}/k-infer-desktop.jar"
echo "Wrote ${OUT_DIR}/k-infer-desktop.jar"

RUNNER="${OUT_DIR}/k-infer"
cat > "${RUNNER}" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
if [[ -z "${TRITON_RUNTIME_DIR+x}" && -z "${TRITON_HOME+x}" ]]; then
  case "$(uname -s):$(uname -m)" in
    Darwin:arm64) TARGET=macos-arm64-metal ;;
    Linux:aarch64|Linux:arm64) TARGET=linux-arm64-cuda-sm121 ;;
    *) TARGET=unsupported ;;
  esac
  if [[ -f "$DIR/native/$TARGET/manifest.json" ]]; then
    export TRITON_RUNTIME_DIR="$DIR/native/$TARGET"
  fi
fi
# Prefer running from the git checkout so ServerBootstrap can find ./kotlin + models.
if [[ -z "${K_INFER_HOME:-}" ]]; then
  CANDIDATE="$(cd "${DIR}/../../.." && pwd)"
  if [[ -f "${CANDIDATE}/project.yaml" ]]; then
    export K_INFER_HOME="${CANDIDATE}"
    cd "${K_INFER_HOME}"
  fi
fi
exec java -jar "${DIR}/k-infer-desktop.jar" "$@"
EOF
chmod +x "${RUNNER}"

echo
echo "Packaged desktop app:"
echo "  ${OUT_DIR}/k-infer-desktop.jar"
echo "  ${OUT_DIR}/k-infer-server.jar (can also be started with java -jar)"
echo "  ${OUT_DIR}/k-infer"
echo
echo "Run from the repo root (so the bundled server bootstrap can find ./kotlin):"
echo "  ./build/dist/desktop/k-infer"
