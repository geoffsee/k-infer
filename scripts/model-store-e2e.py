#!/usr/bin/env python3
"""End-to-end check: /settings loads a model-store artifact into the verified cache
and Triton receives the materialized local repository. Offline reuse is verified by
stopping the store server. Run from the repository root."""
import hashlib, json, os, shutil, subprocess, sys, time, urllib.request, http.server, socketserver, threading

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = "/tmp/k-infer-model-e2e"
STORE_DIR = os.path.join(WORK, "store")           # served by the HTTP server
BUCKET, PREFIX, MODEL, VERSION = "models", "models", "tiny", "1.0.0"
PORT, S3_PORT = 8080, 18099

CONFIG = 'name: "tiny"\nbackend: "metal"\nmax_batch_size: 0\n'
WEIGHTS = b"fake-safetensors-payload"

def sha(b): return hashlib.sha256(b).hexdigest()

def seed():
    shutil.rmtree(WORK, ignore_errors=True)
    files = {"config.pbtxt": CONFIG.encode(), "1/model.safetensors": WEIGHTS, "1/tokenizer.json": b"{}"}
    entries = []
    for name, body in files.items():
        key = f"{STORE_DIR}/{BUCKET}/{PREFIX}/{MODEL}/{VERSION}/files/{name}"
        os.makedirs(os.path.dirname(key), exist_ok=True)
        open(key, "wb").write(body)
        entries.append({"path": name, "size": len(body), "sha256": sha(body)})
    manifest = {"modelId": MODEL, "version": VERSION, "createdAt": "2026-01-01T00:00:00Z", "files": entries}
    mkey = f"{STORE_DIR}/{BUCKET}/{PREFIX}/{MODEL}/{VERSION}/artifact.json"
    os.makedirs(os.path.dirname(mkey), exist_ok=True)
    mbody = json.dumps(manifest).encode()
    open(mkey, "wb").write(mbody)
    index = {"models": [{"id": MODEL, "versions": [{"version": VERSION, "default": True}]}]}
    ikey = f"{STORE_DIR}/{BUCKET}/{PREFIX}/model-store.json"
    open(ikey, "wb").write(json.dumps(index).encode())

class Handler(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path):
        return super().translate_path(path)
    def log_message(self, *a): pass

def serve():
    os.chdir(STORE_DIR)
    socketserver.TCPServer.allow_reuse_address = True
    httpd = socketserver.TCPServer(("127.0.0.1", S3_PORT), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd

def get(path):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=10) as r:
        return json.loads(r.read())

def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())

def stream_line(path, needle, timeout=120):
    deadline = time.time() + timeout
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}{path}", timeout=timeout) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line: continue
            progress = json.loads(line)
            if needle in (progress.get("message") or ""):
                return progress
            if progress.get("state") in ("failed", "ready", "cancelled", "skipped"):
                return progress
            if time.time() > deadline: break
    return None

def main():
    seed()
    httpd = serve()
    props = os.path.join(WORK, "model-store.properties")
    open(props, "w").write(
        f"endpoint = http://127.0.0.1:{S3_PORT}\nregion = us-east-1\nbucket = {BUCKET}\n"
        "prefix = models\ncredential-mode = anonymous\n")
    env = dict(os.environ,
               K_INFER_MODEL_STORE_CONFIG=props,
               K_INFER_MODEL_CACHE=os.path.join(WORK, "cache"),
               TRITON_MODEL_REPOSITORY=os.path.join(WORK, "local-repo"),
               K_INFER_BACKEND="local",
               TRITON_RUNTIME_DIR=os.path.join(ROOT, "build", "native", "bundles", "macos-arm64-metal"))
    os.makedirs(env["TRITON_MODEL_REPOSITORY"], exist_ok=True)
    server = subprocess.Popen([os.path.join(ROOT, "kotlin"), "run", "-m", "server"], env=env, cwd=ROOT,
                              stdout=open(os.path.join(WORK, "server.log"), "w"),
                              stderr=subprocess.STDOUT)
    try:
        for _ in range(120):
            try: get("/health"); break
            except Exception: time.sleep(1)
        else: sys.exit("server did not start")

        # Explicit load through settings; downloads because reason != startup.
        resp = post("/settings", {"modelName": MODEL})
        print("settings:", resp["message"])
        progress = stream_line("/model/load/stream", "Downloading")
        print("download progress:", json.dumps({k: progress.get(k) for k in ("message", "percent", "totalBytes", "bytesLoaded") if progress}))
        found = []
        for _ in range(30):
            cdir = os.path.join(WORK, "cache", MODEL)
            found = [d for d in os.listdir(cdir) if not d.startswith(".") and d.startswith(f"{VERSION}-")] if os.path.isdir(cdir) else []
            if found: break
            time.sleep(1)
        assert found, "cache entry not promoted"
        print("cache entry:", found[0])
        repo = os.path.join(WORK, "cache", MODEL, found[0], "repo", MODEL)
        assert open(os.path.join(repo, "config.pbtxt")).read() == CONFIG
        assert open(os.path.join(repo, "1/model.safetensors"), "rb").read() == WEIGHTS
        print("materialized repo verified")

        # Wait for the terminal load state (expect a native/model failure on the stub weights).
        deadline = time.time() + 180
        state = None
        while time.time() < deadline:
            h = get("/health")
            state = h["modelLoad"]["state"]
            if state in ("ready", "failed", "cancelled"): break
            time.sleep(2)
        print("terminal load state:", state, "|", get("/health")["modelLoad"]["message"])
        h = get("/health")
        print("availableModels:", h["availableModels"])
        models = get("/v1/models")
        print("v1 models:", [m["id"] for m in models["data"]])
        assert any("@" in m["id"] for m in models["data"]), "remote version missing from /v1/models"

        # Offline reuse: stop the store, re-select the model; must load from cache.
        httpd.shutdown()
        resp = post("/settings", {"modelName": MODEL, "modelVersion": VERSION})
        print("offline settings:", resp["message"])
        deadline = time.time() + 180
        state = None
        while time.time() < deadline:
            h = get("/health")
            state = h["modelLoad"]["state"]
            if state in ("ready", "failed", "cancelled"): break
            time.sleep(2)
        assert "Downloading" not in (h["modelLoad"]["message"] or ""), "offline load re-downloaded"
        print("offline load state:", state, "|", h["modelLoad"]["message"])
        print("E2E OK")
    finally:
        server.terminate()
        try: server.wait(10)
        except Exception: server.kill()

if __name__ == "__main__":
    main()
