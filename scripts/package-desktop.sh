#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

OUT_DIR="${ROOT}/build/dist/desktop"
mkdir -p "${OUT_DIR}"

export K_INFER_NATIVE_MODE="${K_INFER_NATIVE_MODE:-none}"
export K_INFER_NATIVE_BUNDLES="${K_INFER_NATIVE_BUNDLES:-$ROOT/native/bundles}"
# Embed the same selected bundle(s) into the server through the Toolchain build graph.
bash "$ROOT/scripts/package-server.sh"
cp "$ROOT/build/dist/server/k-infer-server.jar" "$OUT_DIR/k-infer-server.jar"
# The checkout-based desktop bootstrap is unchanged. Supply its child with the verified
# relocated sidecar runtime too, so it does not depend on a build-machine SDK directory.
development=()
if [[ "${K_INFER_NATIVE_DEVELOPMENT:-false}" == true ]]; then development=(--development); fi
python3 "$ROOT/scripts/native_bundle.py" assemble \
  --bundles "$K_INFER_NATIVE_BUNDLES" --mode "$K_INFER_NATIVE_MODE" \
  --output "$OUT_DIR" "${development[@]}"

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
