#!/usr/bin/env bash
# Exercise the real runner's orchestration without downloads, compilers, or a GPU.
set -euo pipefail
bench=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/bin" "$work/cache" "$work/runtime/backends/cuda" "$work/sdk"
touch "$work/cache/llama.tar.gz" "$work/server.jar" "$work/model.gguf"
for command in curl sha256sum flock tar javac; do
  printf '#!/usr/bin/env bash\nexit 0\n' > "$work/bin/$command"
done
cat > "$work/bin/cmake" <<'MOCK'
#!/usr/bin/env bash
set -eu
while (( $# )); do
  if [[ "$1" == --build ]]; then mkdir -p "$2"; touch "$2/libtriton_libllama.so"; exit; fi
  if [[ "$1" == -B ]]; then mkdir -p "$2"; exit; fi
  shift
done
MOCK
cat > "$work/bin/jar" <<'MOCK'
#!/usr/bin/env bash
mkdir -p BOOT-INF/lib
MOCK
cat > "$work/bin/java" <<'MOCK'
#!/usr/bin/env bash
set -euo pipefail
while [[ "$1" != LibLlamaConcurrencyBench && "$1" != LibLlamaBench ]]; do shift; done
if [[ "$1" == LibLlamaBench ]]; then exit; fi
shift
repo=$1 requests=$2 mode=$5 output=$6 baseline=${7:-}
config="$repo/lfm3/config.pbtxt"
# Extract the quoted numeric value, not braces or whitespace.
queue=$(sed -n 's/.*max_queued_requests.*string_value: "\([0-9]*\)".*/\1/p' "$config")
mkdir -p "$output"
if [[ "$mode" == soak ]]; then
  (( queue >= 500 ))
  for (( i=0; i<16; i++ )); do test -f "$baseline/$i.reply"; done
  printf 'LIFECYCLE clean\nSUMMARY failures=0\n' > "$output/summary"
elif [[ "$mode" == sweep && "$repo" != */soak-baseline ]]; then
  (( queue == BENCH_REQUESTS ))
fi
for (( i=0; i<requests; i++ )); do printf 'reply %d\n' "$i" > "$output/$i.reply"; done
MOCK
chmod +x "$work/bin/"*
for requests in 1 12 16 24; do
  PATH="$work/bin:$PATH" BENCH_CACHE="$work/cache" BENCH_RESULTS="$work/results-$requests" \
    BENCH_REQUESTS="$requests" BENCH_CAPACITIES="1 8" BENCH_EXTRA_CHECKS=1 \
    bash "$bench/run-jvm-bench.sh" "$work/sdk" "$work/runtime" "$work/server.jar" "$work/model.gguf"
  test -f "$work/results-$requests/cap8-soak/summary"
done
echo "PASSED runner regressions for BENCH_REQUESTS=1,12,16,24"
