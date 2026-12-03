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
| `tritonserver ... LOCAL` dependency not found | Provision the main and all referenced native/redist JavaCPP jars in Maven local; see [installation](installation.md) |
| JNI load/link failure | Match host architecture, Triton core version, JavaCPP jars, and native library dependencies |
| Port 8080 already in use | Reuse the intended server or stop the process you own; host/port are hardcoded |
| Desktop cannot find project root | Run from the checkout or set `K_INFER_HOME` to it |
| Model-store error in echo mode | Fix the configured properties file, or unset an unintended explicit file setting; see [model store](model-store.md) |

When `scripts/dev-web.sh` starts the server, its log is `build/dev-server.log`. If it reuses a running server, inspect that server's original console/log instead.

## Local model stays in echo mode

- Set `TRITON_MODEL_REPOSITORY` to an absolute path and `TRITON_MODEL_NAME` to the actual model directory.
- Confirm that the model has `config.pbtxt` and a populated numeric version directory.
- Confirm that `config.pbtxt` selects the installed `metal` or `cuda` backend.
- Set `TRITON_BACKEND_DIR` to the parent backend directory, not the `.so` file or its `metal/`/`cuda/` subdirectory.
- Check for `libtriton_metal.so` or `libtriton_cuda.so` under that parent.
- Use `K_INFER_BACKEND=local`. `K_INFER_BACKEND=cuda` is not recognized and becomes `auto`.

Backend discovery picks the first directory containing either local library. A stale earlier candidate can take precedence over a later correct installation.

The `/health` endpoint can return HTTP 200 while a model is still loading or unavailable. Wait for the reported model-load state, not only HTTP reachability.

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
| Embeddings/images return 501 | Check local service readiness, task capability, and output declarations; CUDA images are unsupported |
| Image looks procedural | Metal image generation is experimental, not full validated FLUX inference |
| Explicit cloud preference returns echo | Check the matching key-presence boolean in `/health` |
| Previous response ID missing after restart | Responses are stored only in process memory |

Check [API](api.md) for accepted fields and unsupported semantics. Do not interpret a green echo-only test suite as a GPU test.
