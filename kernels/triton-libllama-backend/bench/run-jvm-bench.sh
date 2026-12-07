#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 4 ]]; then
  echo "Usage: $0 TRITON_SDK TRITON_RUNTIME SERVER_EXECUTABLE_JAR MODEL_GGUF" >&2
  exit 2
fi
sdk=$(realpath "$1")
runtime=$(realpath "$2")
server=$(realpath "$3")
gguf=$(realpath "$4")
bench=$(cd "$(dirname "$0")" && pwd)
requests=${BENCH_REQUESTS:-64}
if [[ ! "$requests" =~ ^[1-9][0-9]*$ ]]; then
  echo "BENCH_REQUESTS must be a positive integer" >&2
  exit 2
fi
results=${BENCH_RESULTS:-"$PWD/bench-results"}
mkdir -p "$results"
results=$(realpath "$results")
rev=a105b192467c08611c1a00aec4f322bb947275ee
cache=${BENCH_CACHE:-"${XDG_CACHE_HOME:-$HOME/.cache}/k-infer/llama-$rev"}
mkdir -p "$cache"
cache=$(realpath "$cache")
exec 9>"$cache/build.lock"
flock 9
cd "$cache"
if [[ ! -f llama.tar.gz ]]; then
  curl --fail --location "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$rev" -o llama.tar.gz.part
  mv llama.tar.gz.part llama.tar.gz
fi
printf '%s  %s\n' c981a5d8ea67744e507bc39537a7dd06d0a318aae6cef4cf0bee9e4563b7ec8f llama.tar.gz | sha256sum -c -
printf '%s  %s\n' e8d048c53aeed34617ed630ebd18c34e291cfd77e1c6af8d8067712e061c7ca6 "$gguf" | sha256sum -c -
mkdir -p llama
tar -xf llama.tar.gz -C llama --strip-components=1
cmake -S llama -B llama-build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 \
  -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build llama-build --target llama -j "${BUILD_JOBS:-4}"

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cmake -S "$bench/.." -B "$work/backend" -DCMAKE_BUILD_TYPE=Release -DTRITON_HOME="$sdk" \
  -DLLAMA_LIBRARY="$cache/llama-build/bin/libllama.so" -DLLAMA_INCLUDE_DIR="$cache/llama/include" \
  -DGGML_INCLUDE_DIR="$cache/llama/ggml/include"
cmake --build "$work/backend"
cd "$work"
mkdir -p repo/lfm3/1 backends/libllama
cp "$bench/config.pbtxt" repo/lfm3/
ln -s "$gguf" repo/lfm3/1/model.gguf
ln -s "$runtime/backends/cuda" backends/cuda
cp backend/libtriton_libllama.so backends/libllama/
jar xf "$server" BOOT-INF/lib
javac -cp 'BOOT-INF/lib/*' -d . "$bench/LibLlamaBench.java" "$bench/LibLlamaConcurrencyBench.java"
TRITON_RUNTIME_DIR="$runtime" TRITON_BACKEND_DIR="$work/backends" \
  java --enable-native-access=ALL-UNNAMED -cp '.:BOOT-INF/lib/*' LibLlamaBench "$work/repo"
write_config() {
  local directory=$1 capacity=$2 queued=$3
  mkdir -p "$directory/lfm3/1"
  ln -s "$gguf" "$directory/lfm3/1/model.gguf"
  { cat "$bench/config.pbtxt"
    echo "parameters { key: \"max_active_sequences\" value: { string_value: \"$capacity\" } }"
    echo "parameters { key: \"max_queued_requests\" value: { string_value: \"$queued\" } }"
  } > "$directory/lfm3/config.pbtxt"
}
for capacity in ${BENCH_CAPACITIES:-}; do
  write_config "cap$capacity" "$capacity" "$requests"
  for prompt in short long; do
    echo "== max_active_sequences=$capacity prompt=$prompt"
    baseline=()
    if [[ "$capacity" != 1 ]]; then baseline=("$results/cap1-$prompt"); fi
    TRITON_RUNTIME_DIR="$runtime" TRITON_BACKEND_DIR="$work/backends" \
      java --enable-native-access=ALL-UNNAMED -cp '.:BOOT-INF/lib/*' LibLlamaConcurrencyBench \
      "$work/cap$capacity" "$requests" "$prompt" 128 sweep "$results/cap$capacity-$prompt" "${baseline[@]}"
  done
done
if [[ "${BENCH_EXTRA_CHECKS:-0}" == 1 ]]; then
  for capacity in 1 4; do
    write_config "late$capacity" "$capacity" 12
    baseline=()
    if [[ "$capacity" != 1 ]]; then baseline=("$results/cap1-late"); fi
    TRITON_RUNTIME_DIR="$runtime" TRITON_BACKEND_DIR="$work/backends" \
      java --enable-native-access=ALL-UNNAMED -cp '.:BOOT-INF/lib/*' LibLlamaConcurrencyBench \
      "$work/late$capacity" 12 short 128 late "$results/cap$capacity-late" "${baseline[@]}"
  done
  write_config soak-baseline 1 16
  TRITON_RUNTIME_DIR="$runtime" TRITON_BACKEND_DIR="$work/backends" \
    java --enable-native-access=ALL-UNNAMED -cp '.:BOOT-INF/lib/*' LibLlamaConcurrencyBench \
    "$work/soak-baseline" 16 short 128 sweep "$results/soak-baseline"
  # Cancelled client calls free their slot before Triton releases the native
  # request, so more than 32 native requests may remain outstanding. Queue all
  # soak requests instead of turning that lifecycle overlap into overloads.
  write_config soak8 8 500
  TRITON_RUNTIME_DIR="$runtime" TRITON_BACKEND_DIR="$work/backends" \
    java --enable-native-access=ALL-UNNAMED -cp '.:BOOT-INF/lib/*' LibLlamaConcurrencyBench \
    "$work/soak8" 500 short 128 soak "$results/cap8-soak" "$results/soak-baseline"
fi
