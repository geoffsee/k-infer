# Code quality

k-infer follows the Kotlin [code quality tools guide](https://kotlinlang.org/docs/jvm-code-analysis.html) with ktlint, detekt, and Kover. The local [`code-quality` Toolchain plugin](../plugins/code-quality/) runs ktlint and detekt. The Kotlin `dev-tools` CLI (`tools/dev-tools`) handles Kover, which requires separate instrumented test JVMs and an aggregate report. There is no Gradle/Maven build, SonarQube/SonarCloud integration, or quality CI workflow.

## Commands

Run from the repository root. The plugin uses the Toolchain JVM; the coverage command requires Java on `PATH`.

```bash
./kotlin check                           # tests, ktlint, and detekt
./kotlin check lint detekt               # static checks only
./kotlin check lint -m shared            # one module, all its source platforms
./kotlin do format                       # ktlint autofix
./kotlin run -m dev-tools -- coverage    # JVM tests under Kover, then the coverage gate
./kotlin run -m dev-tools -- check       # ./kotlin check, then coverage
```

`./kotlin show checks` lists the registered checks. `./kotlin do format -m <module>` formats one module. `./kotlin check --skip tests` skips tests, but not static analysis.

The CLI's `lint`, `format`, and `detekt` commands are compatibility shortcuts that delegate to the Toolchain. Its `check` runs coverage even if the Toolchain checks fail and returns failure if either step fails.

The plugin is enabled in every Kotlin module, including both build plugins and the Wasm-only app. It discovers first-party `src`, `src@*`, `test`, and `test@*` roots, without including generated/build output. New modules must enable `plugins: { code-quality: enabled }` in their `module.yaml`.

## Tools

| Tool | Version | Configuration |
| --- | --- | --- |
| ktlint CLI | 1.8.0 | [`.editorconfig`](../.editorconfig) |
| detekt CLI | 1.23.8 | [`config/detekt/detekt.yml`](../config/detekt/detekt.yml), on top of detekt's default rules |
| Kover JVM agent and CLI | 0.9.11 | `tools/dev-tools/src/PinnedTool.kt` |

Tools download from Maven Central on first use and verify pinned SHA-256 digests. The plugin stores jars in Toolchain-managed per-module task outputs (`build/tasks/_<module>_<ktlintTool|detektTool>@code-quality/tool.jar`). Kover jars live in `build/quality-tools/`. Cached bytes are verified on every invocation; tampered cache entries are replaced, and invalid downloads fail and are discarded. Nothing is installed globally. Toolchain `--build-dir` relocates plugin outputs. To upgrade tools, update artifact paths and digests in `plugins/code-quality/src/QualityTools.kt` or `KOVER_TOOLS` in `tools/dev-tools/src/PinnedTool.kt`.

There is no detekt baseline: any finding fails `detekt`. Configuration deviations from the defaults are documented in `config/detekt/detekt.yml`:

- `@Composable` functions are exempt from function-naming rules, which is the Compose convention.
- detekt's maximum line length matches ktlint's `ktlint_official` limit of 140.
- `MagicNumber` skips test sources, as detekt does by default, including platform test roots such as `test@jvm`.
- `InvalidPackageDeclaration` is off because runtime source directories group domains while keeping one package.

## Coverage

`coverage` deletes previous coverage output, then runs each JVM module's tests in a fresh `./kotlin test -m <module> -p jvm` process with the Kover agent attached through `--jvm-args`. Ordinary `./kotlin test` runs are not instrumented.

The report covers first-party production classes (`org.gsio.*`) of every JVM-capable module: `core`, `runtime`, `server`, `gateway-join`, `app/shared` (JVM), `app/desktopApp`, `plugins/native-distribution`, `plugins/code-quality`, `tools/native-tools`, and `tools/dev-tools`. Modules without tests still count, with their lines uncovered. Wasm-only code (`app/webApp`, `src@wasmJs`) is outside JVM coverage. Only generated code is excluded: Compose resource accessors (`org.gsio.kkt.resources`) and kotlinx.serialization `$$serializer` classes.

The gate requires at least **70% aggregate line coverage**. Native inference paths in `TritonMetalService` run only with a loaded model, so they remain uncovered in model-free runs and count against the total. Override the minimum for local exploration with `--min-line-coverage`.

Reports:

- HTML: `build/reports/kover/html/index.html`
- XML: `build/reports/kover/report.xml`
- detekt (per module): `build/tasks/_<module>_detekt@code-quality/detekt.{txt,xml,html}`

The command also prints the least-covered files. For faster iteration on one module, use `-m <module>` (repeatable) and, to avoid clobbering another run, `--build-dir <dir>`. A filtered run measures only the selected modules, so it does not represent the gate.

## Tooling tests

```bash
./kotlin test -m code-quality -m dev-tools
```
