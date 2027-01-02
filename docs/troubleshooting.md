# Troubleshooting

Start with these read-only requests:

```bash
curl -fsS http://localhost:8080/health
curl -N http://localhost:8080/model/load/stream
```

Inspect `mode`, `modelReady`, `selectedModel`, `availableModels`, `modelLoad.state`, `modelLoad.stage`, and error/setup hints. Redact paths and private data before sharing logs.

## Build or startup

| Symptom | Check |
| --- | --- |
| `tritonserver ... LOCAL` dependency not found | Provision matching JVM bindings in Maven local; native classifier jars are no longer runtime dependencies |
| No bundled native distribution | Select `K_INFER_NATIVE_MODE` while packaging, or set `TRITON_RUNTIME_DIR` to a complete manifest-backed bundle |
| Invalid explicit native runtime | Correct or unset the explicit override; invalid values never fall through to a system SDK |
| Native integrity failure | Use a new bundle version/cache location after diagnosing corruption; active cache versions are not overwritten |
| Bundle not approved / ABI baseline exceeded | Resolve release lock blockers; only explicitly requested development assembly permits unapproved inputs |
| GPU/ABI probe failed | Check Metal availability or GB10/sm_121, driver API >= 13000, and glibc/macOS baseline |
| JNI load/link failure | Match host architecture, Triton core version, JavaCPP jars, and native library dependencies |
| Port 8080 already in use | Reuse the intended server or stop the process you own; host/port are hardcoded |
| Desktop cannot find project root | Run from the checkout or set `K_INFER_HOME` to it |
| Model-store error in echo mode | Fix the configured properties file, or unset an unintended explicit file setting; see [model store](model-store.md) |

When `scripts/dev-web.sh` starts the server, its log is `build/dev-server.log`. If it reuses a running server, inspect that server's original console/log instead.

## Local model stays in echo mode

- Set `TRITON_MODEL_REPOSITORY` to an absolute path and `TRITON_MODEL_NAME` to the actual model directory.
- Confirm that the model has `config.pbtxt` and a populated numeric version directory.
- Confirm that `config.pbtxt` selects the installed `metal` or `cuda` backend.
- Embed a complete native bundle or set `TRITON_RUNTIME_DIR` to one.
- If using `TRITON_BACKEND_DIR`, also select an explicit runtime/home; point to the parent, not its `.so` or platform subdirectory.
- Check for `libtriton_metal.so` or `libtriton_cuda.so` under that parent.
- Use `K_INFER_BACKEND=local`. `K_INFER_BACKEND=cuda` is not recognized and becomes `auto`.

There is no implicit `/opt/tritonserver`, home SDK, or preset-build discovery. Remove `LD_PRELOAD`, `LD_LIBRARY_PATH`, and `DYLD_*` before loading local inference. See [native distributions](native-distributions.md).

The `/health` endpoint can return HTTP 200 while a model is still loading or unavailable. Wait for the reported model-load state, not only HTTP reachability. After idle unloading, `modelReady` can be false while `serverReady` remains true. The next inference request reloads the model.

## Load failed or stalled

Read the failure stage and native log. Check checkpoint architecture, quantization, shard completeness, tokenizer, and available memory against [models](models.md). CUDA supports only the implemented LFM2 MoE layout/geometry; Metal MLX quantization requires group size 64.

Load progress percentages and byte estimates are approximate. An external `model_dir` override may not be represented in inventory. Native initialization can take tens of seconds on large checkpoints.

To request cancellation:

```bash
curl -fsS -X POST http://localhost:8080/model/load/cancel
```

Cancellation is not a guarantee that an in-flight native operation is immediately interrupted. If native code crashes, collect redacted logs and restart the process after diagnosing the cause.

## Inference and API behavior

| Symptom | Explanation / action |
| --- | --- |
| Empty or incomplete visible answer | Increase a reasoning model's budget from 32 toward 128 or more, then verify the answer |
| Requested chat model does not change output | `/v1` chat `model` is not a load selector; change the selected model through `/settings` |
| SSE content arrives all at once | Current streams chunk completed text, not native generation tokens |
| Embeddings/rerank/images return 501 | Check local service readiness, task capability, and output declarations; CUDA images need a `task=image` model on the `sdcpp` backend |
| Image looks procedural | Metal image generation is experimental, not full validated FLUX inference |
| Explicit cloud preference returns echo | Check the matching key-presence boolean in `/health` |
| Previous response ID missing after restart | Responses are stored only in process memory |

Check [API](api.md) for accepted fields and unsupported semantics. Do not interpret a green echo-only test suite as a GPU test.
