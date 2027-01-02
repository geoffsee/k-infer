# Native distributions

Native compilation, dependency packaging, distribution assembly, and runtime provisioning are separate steps. Assembly never cross-compiles or downloads dependencies.

## Targets and release status

| Bundle | Native build host | Runtime requirement |
| --- | --- | --- |
| `macos-arm64-metal` | Apple Silicon macOS | Metal device and the manifest's minimum macOS version |
| `linux-arm64-cuda-sm121` | Linux Arm64 with CUDA 13 | GB10/sm_121, CUDA driver API >= 13000, glibc >= the manifest baseline |
| `universal` | Either host, assembly only | Contains both completed bundles; runtime selects one |
| `none` | Any JVM build host | Echo/cloud only; embeds no native files |

**No production native bundle is approved yet.** [The release lock](../native/dependencies.lock.json) is the version-controlled source of truth. Its empty input lists and `releaseApproved: false` deliberately block affected release gates, not echo/cloud builds.

Remaining input gates:

- Immutable Triton SDK/core/JNI and matching JavaCPP JVM/native inputs, with hashes and provenance. `-LOCAL` and `SNAPSHOT` coordinates alone are not immutable inputs.
- macOS core rebuilt for the intended 14.0 baseline. The audited development core requires macOS 27.2.
- Redistribution review and pinned license/notice evidence for every bundled dependency, including protobuf/re2/abseil on macOS and copied CUDA/math libraries on Linux. Linux `libstdc++.so.6`, `libgcc_s.so.1`, `libnuma.so.1`, and `libcudart.so.13` are host-provided and must not be pinned or bundled.
- Linux Arm64 `libjnijavacpp.so`, absent from the inspected local JavaCPP artifacts.
- Clean-host acceptance on both platforms without preinstalled Triton.

Development observations do not approve redistribution. Never copy an audited development lock into the release lock without completing those gates.

## Locked inputs

Each platform declares `sdk.path` and `sdk.treeSha256`, exact tool version checks, explicit `cmakePrefixes`, `minimumOs`, GPU/driver requirements, `artifacts`, and `runtimeLoaded` libraries that are not discoverable from loader dependencies.

Each artifact has `component`, `version`, `provenance`, `path`, `sha256`, `destination`, and a nonempty `licenses` list. A jar input also declares `entry`. Each license input declares its own path, hash, and `licenses/...` destination. Relative paths resolve under `--inputs` and cannot escape it; explicit absolute development paths are permitted but still hashed. SDK trees must contain materialized files, not symlinks.

The pipeline verifies supplied inputs; it does not infer production approval from a Homebrew or system installation. To audit explicit inputs:

```bash
./kotlin run -m dev-tools -- native audit --target macos-arm64-metal \
  --audit-path /absolute/path/to/sdk \
  --audit-path /absolute/path/to/native.jar --output build/native/audit.json
```

`devlock` reads `--inputs/devlock-inputs.json`. This file explicitly supplies `sdk`, `tools`, `searchDirs`, `artifacts` (with license inputs), and optional `cmakePrefixes`/`runtimeLoaded`. It walks the development closure, records hashes and the observed ABI baseline, and writes an **unapproved** lock to `--output`. Automatic license discovery is limited to Homebrew Cellar notices; declare other libraries and notices explicitly.

```bash
./kotlin run -m dev-tools -- native devlock --inputs /absolute/path/to/dev-inputs \
  --target macos-arm64-metal --output build/native/development.lock.json
```

Local acquisition is offline by default. Only `acquire --allow-download` permits downloads of declared HTTPS inputs with SHA-256 pins. Do not use that flag without authorization. The release lock currently has no downloadable artifacts. No command publishes artifacts or installs globally.

### Optional backends

Two backends are built only when the platform lock declares their inputs, so a platform without them produces the stock bundle:

- `libllama` builds when an artifact has destination `lib/libllama.so.1`; `backends/libllama/libtriton_libllama.so` then ships beside `lib/libllama.so.1`.
- `sdcpp` (FLUX.2 image generation) builds when the platform declares `sdcppRoot`, a path relative to the unpacked inputs that holds a stable-diffusion.cpp tree built with `-DCMAKE_POSITION_INDEPENDENT_CODE=ON`. The backend links that tree statically, so only `backends/sdcpp/libtriton_sdcpp.so` ships and its MIT notices must be pinned alongside it. An empty `sdcppRoot` counts as absent.

No platform declares `sdcppRoot` yet; adding it to `native/dependencies.lock.json` is what turns the backend on for a Linux bundle.

`sdcppRoot` cannot be exercised before the platform's first blocker is cleared. `linux-arm64-cuda-sm121` declares no `sdk.path`/`sdk.treeSha256` and lists "Pin Linux Arm64 Triton SDK/JNI and JavaCPP inputs" as a blocker, and `native-tools build` validates the SDK tree before it reaches the backend options — so the engine pin is the second step, not the first. Anything that points `sdcppRoot` at an unpinned checkout (a rolling stable-diffusion.cpp clone, for instance) produces a bundle whose backend cannot be rebuilt and whose digests mean nothing, which is why this repository ships no such entry.

## Compile, package, assemble

After filling the lock with verified inputs:

```bash
./kotlin run -m dev-tools -- native build --target macos-arm64-metal \
  --inputs /absolute/path/to/pinned-inputs --output build/native/compile
./kotlin run -m dev-tools -- native package --target macos-arm64-metal \
  --inputs /absolute/path/to/pinned-inputs --build-output build/native/compile \
  --output build/native/bundles
K_INFER_NATIVE_MODE=macos-arm64-metal \
K_INFER_NATIVE_BUNDLES="$PWD/build/native/bundles" \
./scripts/package-server.sh
```

For development, pass `--lock build/native/development.lock.json` to both CLI commands and explicitly set `K_INFER_NATIVE_DEVELOPMENT=true` for packaging. This bypasses only the release-approval gate, not hashes, closure, ABI, licenses, or shared JVM/JNI version checks. Use new package output directories rather than overwriting existing bundles.

Use `linux-arm64-cuda-sm121` on the matching Linux build host. Put both completed platform directories under one bundle root, then select `K_INFER_NATIVE_MODE=universal` to assemble an aggregate. Missing platforms or mismatched bundle/JVM/JNI versions fail assembly.

The local `native-distribution` Toolchain plugin is enabled on `runtime`:

```bash
./kotlin show commands
K_INFER_NATIVE_INPUTS=/absolute/path/to/pinned-inputs ./kotlin do nativeBuild -m runtime
K_INFER_NATIVE_INPUTS=/absolute/path/to/pinned-inputs ./kotlin do dependencyPackage -m runtime
```

Its `distributionAssembly` task supplies `generated.resources` to runtime, and therefore the server jar. It uses completed bundles, not the native-build task. The commands above use the version-controlled release lock; use the CLI's explicit `--lock` for development locks.

| Build environment variable | Meaning |
| --- | --- |
| `K_INFER_NATIVE_INPUTS` | Explicit input root for build/package commands |
| `K_INFER_NATIVE_TARGET` | Native build/package platform; defaults to `macos-arm64-metal` |
| `K_INFER_NATIVE_MODE` | Assembly selection; default `none` |
| `K_INFER_NATIVE_BUNDLES` | Completed bundle root; prefer an absolute path |
| `K_INFER_NATIVE_DEVELOPMENT` | Only literal `true` permits unapproved development bundle assembly |

The package includes the recursive non-OS dynamic closure, explicit runtime-loaded libraries, probe, backend, build evidence, and license files. macOS load commands use `@loader_path`; modified binaries are ad-hoc signed and verified. Linux libraries use `$ORIGIN`. No build-machine loader search path may remain. The narrow Linux host allowlist covers glibc, the dynamic linker, `libcuda.so.1`, `libstdc++.so.6`, `libgcc_s.so.1`, `libnuma.so.1`, and `libcudart.so.13`; Homebrew and other redistributable copies (for example libcublas, libgomp, ggml, libllama) stay out of that allowlist and must be pinned when shipped. Absolute Linux license/notice paths (typically `/usr/share/doc/...`) are not pin-verified — ship a relative copy under `--inputs` to pin a notice. The NVIDIA driver stays host-provided. Stale lock entries that still name a host library are skipped during package and acquire rather than re-hashed against the live OS file.

## Provision and load

Without overrides, runtime reads `native/<platform>/manifest.json` from its classpath. It validates versions/platform, runs a bundled driver-only GPU probe before full extraction, then verifies all file sizes and SHA-256 hashes.

Caches:

- macOS: `~/Library/Caches/k-infer/native/<platform>/<version>-<manifest-sha256>`.
- Linux: `$XDG_CACHE_HOME/k-infer/native/...`, or `~/.cache/k-infer/native/...`.

Extraction is bounded to 4096 files and 2 GiB. Private staging, an inter-process lock, safe relative paths, symlink rejection, and atomic promotion prevent partial-cache reuse. Warm caches are reverified. A corrupted active version is reported, never replaced or deleted automatically.

`TRITON_RUNTIME_DIR` selects an explicit complete bundle with `manifest.json`, before `TRITON_HOME`. If only `TRITON_HOME` is set, it must itself be a manifest-backed bundle. `TRITON_BACKEND_DIR` selects the parent of `metal/` or `cuda/` and requires an explicit runtime/home. With both home and runtime supplied, home supplies the default backend directory. Invalid explicit values fail, without system fallback.

JavaCPP automatic native loading is disabled. JNI/core and their dependencies load by absolute verified bundle paths before callbacks are constructed. Remove `LD_PRELOAD`, `LD_LIBRARY_PATH`, and `DYLD_*` for local inference. One native stack is allowed per JVM; restart to change it.

There is no implicit `/opt/tritonserver`, home SDK, or JavaCPP preset-build discovery. A raw SDK is a build input, not a runtime override. Unsupported hosts can still use echo/cloud modes.

## Validation

```bash
./kotlin test -m native-tools -m native-distribution
./kotlin test -m runtime
./kotlin test -m server
TRITON_MODEL_REPOSITORY=/absolute/path/to/models TRITON_MODEL_NAME=chat-model \
  K_INFER_NATIVE_BUNDLES="$PWD/build/native/bundles" \
  scripts/native-integration-test.sh
```

The acceptance script uses a relocated server classpath and bundle, isolated cold/warm/parallel caches, invalid/missing/tampered overrides, explicit runtime selection, and real server health/models/chat endpoints. The integration checker inspects OS library mappings (`vmmap` or `/proc/self/maps`) as well as absolute loader paths. Set `K_INFER_NATIVE_MODE=linux-arm64-cuda-sm121` on Linux. Port 8080 must be free. A development-host pass is not clean-host or release acceptance.
