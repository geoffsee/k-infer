#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

OUT_DIR="${ROOT}/build/dist/desktop"
mkdir -p "${OUT_DIR}"

echo "==> Packaging desktopApp executable jar"
./kotlin package -m desktopApp -f executable-jar

LATEST="$(find build -type f \( -name '*desktopApp*.jar' -o -name '*desktop*.jar' \) -print 2>/dev/null | tail -n 1 || true)"
if [[ -z "${LATEST}" ]]; then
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
echo "  ${OUT_DIR}/k-infer"
echo
echo "Run from the repo root (so the bundled server bootstrap can find ./kotlin):"
echo "  ./build/dist/desktop/k-infer"
