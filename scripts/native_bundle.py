#!/usr/bin/env python3
"""Locked native compilation, closure packaging, audit, and offline assembly.

No implicit SDK discovery. Only `acquire --allow-download` uses the network.
All distribution inputs, including licenses and runtime-loaded libraries, are locked.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shutil
import stat
import subprocess
import tempfile
import urllib.request
import zipfile

PLATFORMS = ("macos-arm64-metal", "linux-arm64-cuda-sm121")
LIMIT = 2 * 1024**3
# Narrow allowlist of macOS-provided libraries that ship in the OS dyld shared cache.
MAC_EXTERNAL = {
    "/usr/lib/libSystem.B.dylib", "/usr/lib/libc++.1.dylib", "/usr/lib/libobjc.A.dylib",
    "/usr/lib/libc++abi.dylib", "/usr/lib/libz.1.dylib",
}
MAC_FRAMEWORKS = {"Metal", "Foundation", "CoreFoundation", "CoreGraphics", "ImageIO", "UniformTypeIdentifiers"}
LINUX_EXTERNAL = {
    "libc.so.6", "libm.so.6", "libdl.so.2", "libpthread.so.0", "librt.so.1",
    "ld-linux-aarch64.so.1", "libcuda.so.1",
}


def run(*args):
    result = subprocess.run([str(x) for x in args], capture_output=True, text=True, timeout=600)
    if result.returncode:
        raise ValueError(f"Command failed: {args[0]}\n{result.stderr}\n{result.stdout}")
    return result.stdout


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def safe_path(value):
    if (not isinstance(value, str) or not value or len(value) > 240 or
            any(x in value for x in ("\\", ":", "\0")) or
            value.startswith("/") or any(x in ("", ".", "..") for x in value.split("/"))):
        raise ValueError(f"Unsafe bundle path: {value}")
    return Path(*PurePosixPath(value).parts)


def input_path(root, value):
    """Resolve a lock-declared input: either explicitly absolute, or relative to the inputs root.

    Relative entries cannot escape the root; absolute entries are explicit, pinned by SHA-256,
    and never produced by discovery.
    """
    if isinstance(value, str) and value.startswith("/"):
        path = Path(value)
        if not path.exists():
            raise ValueError(f"Explicit input does not exist: {value}")
        return path
    path = root / safe_path(value)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Input escapes explicit root: {value}")
    return path


def tree_hash(root):
    h = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"SDK tree must have materialized, pinned files, not symlinks: {path}")
        if path.is_file():
            h.update(path.relative_to(root).as_posix().encode() + b"\0" + digest(path).encode() + b"\n")
    return h.hexdigest()


def read_lock(path):
    lock = json.loads(path.read_text())
    if lock["schema"] != 1 or set(lock["platforms"]) != set(PLATFORMS):
        raise ValueError("Invalid native dependency lock")
    for key in ("tritonVersion", "javacppVersion", "bundleVersion"):
        if not lock[key] or not re.fullmatch(r"[A-Za-z0-9._-]+", lock[key]):
            raise ValueError(f"Invalid {key}")
    return lock


def external(name, target):
    if target == PLATFORMS[1]:
        return name in LINUX_EXTERNAL
    if name in MAC_EXTERNAL:
        return True
    return any(name == f"/System/Library/Frameworks/{f}.framework/Versions/A/{f}" or
               name == f"/System/Library/Frameworks/{f}.framework/Versions/C/{f}"
               for f in MAC_FRAMEWORKS)


def version(value):
    return tuple(int(x) for x in value.split("."))


def inspect(path, target):
    if target == PLATFORMS[0]:
        headers = run("otool", "-hv", path)
        if "ARM64" not in headers or "X86_64" in headers:
            raise ValueError(f"Wrong Mach-O architecture: {path}")
        commands = run("otool", "-l", path)
        deps = re.findall(r"\n\s+(.+?) \(compatibility version", run("otool", "-L", path))
        ids = re.findall(r"cmd LC_ID_DYLIB.*?\n\s+name (.*?) \(offset", commands, re.S)
        deps = [x for x in deps if x not in ids]
        rpaths = re.findall(r"cmd LC_RPATH.*?\n\s+path (.*?) \(offset", commands, re.S)
        baselines = re.findall(r"\bminos ([0-9.]+)", commands) + re.findall(
            r"cmd LC_VERSION_MIN_MACOSX.*?\n\s+version ([0-9.]+)", commands, re.S)
        if not baselines:
            raise ValueError(f"Missing macOS deployment target: {path}")
        return {"dependencies": deps, "rpaths": rpaths, "ids": ids, "baseline": max(baselines, key=version)}
    header = run("readelf", "-h", path)
    if "AArch64" not in header or "ELF64" not in header:
        raise ValueError(f"Wrong ELF architecture: {path}")
    dynamic = run("readelf", "-d", path)
    deps = re.findall(r"\(NEEDED\).*?\[(.*?)\]", dynamic)
    rpaths = re.findall(r"\((?:RUNPATH|RPATH)\).*?\[(.*?)\]", dynamic)
    symbols = run("readelf", "--version-info", path)
    glibc = re.findall(r"\bGLIBC_([0-9.]+)", symbols)
    return {"dependencies": deps, "rpaths": rpaths, "ids": [], "baseline": max(glibc, key=version) if glibc else "0.0",
            "symbolVersions": sorted(set(re.findall(r"\b(?:GLIBCXX|CXXABI)_[0-9.]+", symbols)))}


def check_abi(info, baseline, path):
    if version(info["baseline"]) > version(baseline):
        raise ValueError(f"ABI baseline exceeded by {path}: {info['baseline']} > {baseline}")


def verify_pinned(path, spec):
    if not re.fullmatch("[0-9a-f]{64}", spec.get("sha256", "")) or digest(path) != spec["sha256"]:
        raise ValueError(f"Unpinned or corrupt input: {path}")
    if path.stat().st_size > LIMIT:
        raise ValueError(f"Oversized input: {path}")


def native_build(repo, lock_path, inputs, output, target):
    lock = read_lock(lock_path)
    config = lock["platforms"][target]
    host = PLATFORMS[0] if platform.system() == "Darwin" else PLATFORMS[1] if platform.system() == "Linux" else None
    if host != target or platform.machine().lower() not in ("arm64", "aarch64"):
        raise ValueError("Native compilation must run on the matching Arm64 host; assembly never cross-compiles")
    if not config["sdk"] or not config["tools"]:
        raise ValueError("Native build blocked: supply pinned sdk/treeSha256 and tool versions in the lockfile")
    sdk = input_path(inputs, config["sdk"]["path"])
    if tree_hash(sdk) != config["sdk"]["treeSha256"]:
        raise ValueError("SDK tree hash mismatch")
    observed = {}
    for tool, expected in config["tools"].items():
        observed[tool] = run(tool, "--version")
        if expected not in observed[tool]:
            raise ValueError(f"Toolchain mismatch: {tool} must contain {expected}")
    backend = "metal" if target == PLATFORMS[0] else "cuda"
    output.mkdir(parents=True, exist_ok=True)
    build = output / "cmake"
    stage = output / "stage"
    args = ["cmake", "-S", repo / f"kernels/triton-{backend}-backend", "-B", build,
            f"-DTRITON_HOME={sdk}", f"-DCMAKE_INSTALL_PREFIX={stage}",
            "-DCMAKE_BUILD_TYPE=Release"]
    if target == PLATFORMS[0]:
        args += ["-DCMAKE_OSX_ARCHITECTURES=arm64", f"-DCMAKE_OSX_DEPLOYMENT_TARGET={config['minimumOs']}"]
    else:
        args += ["-DCMAKE_CUDA_ARCHITECTURES=121"]
    prefixes = [str(input_path(inputs, p)) for p in config["cmakePrefixes"]]
    if prefixes:
        args += [f"-DCMAKE_PREFIX_PATH={';'.join(prefixes)}"]
    run(*args)
    run("cmake", "--build", build, "--parallel", str(min(os.cpu_count() or 1, 16)))
    run("cmake", "--install", build)
    evidence = {"platform": target, "lockSha256": digest(lock_path), "sourceSha256": tree_hash(repo / "kernels"),
                "sdkTreeSha256": tree_hash(sdk), "tools": observed}
    (output / "build-evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")


def copy_artifact(spec, inputs, destination):
    source = input_path(inputs, spec["path"])
    verify_pinned(source, spec)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if "entry" in spec:
        safe_path(spec["entry"])
        with zipfile.ZipFile(source) as archive:
            entry = archive.getinfo(spec["entry"])
            if stat.S_ISLNK(entry.external_attr >> 16) or entry.file_size > LIMIT:
                raise ValueError("Native jar entry is a symlink or oversized")
            with archive.open(entry) as inp, destination.open("xb") as out:
                shutil.copyfileobj(inp, out, 65536)
    else:
        if not source.is_file():
            raise ValueError(f"Not a regular artifact: {source}")
        shutil.copyfile(source, destination)


def relocate(path, target, info, shipped):
    if target == PLATFORMS[0]:
        run("codesign", "--remove-signature", path) if "LC_CODE_SIGNATURE" in run("otool", "-l", path) else None
        for dep in info["dependencies"]:
            if not external(dep, target):
                rel = os.path.relpath(shipped[Path(dep).name], path.parent)
                run("install_name_tool", "-change", dep, f"@loader_path/{rel}", path)
        for rpath in set(info["rpaths"]):
            run("install_name_tool", "-delete_rpath", rpath, path)
        if info["ids"]:
            run("install_name_tool", "-id", f"@rpath/{path.name}", path)
        run("codesign", "--force", "--sign", "-", path)
        run("codesign", "--verify", "--strict", path)
    else:
        for dep in info["dependencies"]:
            if not external(dep, target) and "/" in dep:
                run("patchelf", "--replace-needed", dep, Path(dep).name, path)
        # All redistributable libraries live under lib/. Backends are two levels below it.
        lib = os.path.relpath(path.parents[2] / "lib", path.parent) if "backends" in path.parts else "."
        if path.parent.name == "bin":
            lib = "../lib"
        run("patchelf", "--set-rpath", f"$ORIGIN:$ORIGIN/{lib}", path)


def closure(files, target, baseline):
    infos = {p: inspect(p, target) for p in files}
    shipped = {}
    for p in files:
        if p.name in shipped:
            raise ValueError(f"Ambiguous native soname: {p.name}")
        shipped[p.name] = p
    for p, info in infos.items():
        check_abi(info, baseline, p)
        for dep in info["dependencies"]:
            if not external(dep, target) and Path(dep).name not in shipped:
                raise ValueError(f"Unresolved native dependency {dep} required by {p.name}; add a pinned artifact and license evidence")
    return infos, shipped


def validate_relocated(files, target, baseline):
    infos, shipped = closure(files, target, baseline)
    for p, info in infos.items():
        for dep in info["dependencies"]:
            if external(dep, target):
                continue
            if target == PLATFORMS[0]:
                if not dep.startswith("@loader_path/") or (p.parent / dep.removeprefix("@loader_path/")).resolve() != shipped[Path(dep).name].resolve():
                    raise ValueError(f"Non-relocatable dependency: {dep}")
            elif "/" in dep:
                raise ValueError(f"Absolute/path ELF dependency: {dep}")
        if any(not x.startswith(("@loader_path", "@rpath")) for x in info["ids"]):
            raise ValueError(f"Absolute Mach-O install ID: {p}")
        for rpath in info["rpaths"]:
            valid = (all(re.fullmatch(r"\$ORIGIN(?:/[^:]+)?", x) for x in rpath.split(":"))
                     if target == PLATFORMS[1] else rpath.startswith("@loader_path/"))
            if not valid:
                raise ValueError(f"Non-relocatable rpath: {rpath}")
        if target == PLATFORMS[1]:
            search = [p.parent / x.removeprefix("$ORIGIN").lstrip("/")
                      for rpath in info["rpaths"] for x in rpath.split(":")]
            for dep in info["dependencies"]:
                if not external(dep, target) and not any(
                        (directory / dep).resolve() == shipped[dep].resolve() for directory in search):
                    raise ValueError(f"ELF rpath cannot reach bundled dependency: {dep} required by {p}")


def package(repo, lock_path, inputs, build_output, output, target):
    lock = read_lock(lock_path)
    config = lock["platforms"][target]
    evidence_path = build_output / "build-evidence.json"
    evidence = json.loads(evidence_path.read_text())
    if evidence["lockSha256"] != digest(lock_path) or evidence["platform"] != target:
        raise ValueError("Native compilation and dependency lock mismatch")
    if not config["artifacts"]:
        raise ValueError("Packaging blocked: no pinned dependency closure or redistribution evidence")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output, prefix=".pack-") as temporary:
        bundle = Path(temporary)
        components = []
        native = []
        used = set()
        for spec in config["artifacts"]:
            dest = spec["destination"]
            if dest in used:
                raise ValueError(f"Duplicate artifact destination: {dest}")
            used.add(dest)
            if not spec.get("version") or not spec.get("provenance") or not spec.get("licenses"):
                raise ValueError(f"Missing redistribution evidence: {dest}")
            path = bundle / safe_path(dest)
            copy_artifact(spec, inputs, path)
            licenses = []
            for notice in spec["licenses"]:
                name = notice["destination"]
                if not name.startswith("licenses/"):
                    raise ValueError("License files must live under licenses/")
                dest_path = bundle / safe_path(name)
                if not dest_path.exists():
                    copy_artifact(notice, inputs, dest_path)
                elif digest(dest_path) != notice["sha256"]:
                    raise ValueError("Conflicting license contents")
                licenses.append(name)
            components.append({"name": spec["component"], "version": spec["version"],
                               "provenance": spec["provenance"], "licenses": licenses})
            if dest.startswith("lib/"):
                native.append(path)
        backend = "metal" if target == PLATFORMS[0] else "cuda"
        for relative in (f"backends/{backend}/libtriton_{backend}.so", "bin/k-infer-probe"):
            source = build_output / "stage" / relative
            destination = bundle / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            native.append(destination)
        (bundle / "licenses").mkdir(exist_ok=True)
        shutil.copyfile(repo / "LICENSE", bundle / "licenses/k-infer-LICENSE")
        shutil.copyfile(evidence_path, bundle / "build-evidence.json")
        components.append({"name": "k-infer-backend", "version": lock["bundleVersion"],
                           "provenance": "source-sha256:" + evidence["sourceSha256"], "licenses": ["licenses/k-infer-LICENSE"]})
        infos, shipped = closure(native, target, config["minimumOs"])
        for name in config["runtimeLoaded"]:
            if not external(name, target) and name not in shipped:
                raise ValueError(f"Unresolved runtime-loaded dependency: {name}")
        for path, info in infos.items():
            relocate(path, target, info, shipped)
        validate_relocated(native, target, config["minimumOs"])
        # Dependency-first loading; JNI support is loaded before Triton callbacks can initialize.
        suffix = "dylib" if target == PLATFORMS[0] else "so"
        required = [f"lib/libjnijavacpp.{suffix}", f"lib/libtritonserver.{suffix}", f"lib/libjnitritonserver.{suffix}"]
        for relative in required:
            if not (bundle / relative).is_file():
                raise ValueError(f"Missing required JNI stack: {relative}")
        ordered, visiting = [], set()

        def visit(path):
            if path in ordered:
                return
            if path in visiting:
                raise ValueError(f"Cyclic native load closure: {path}")
            visiting.add(path)
            for dep in infos[path]["dependencies"]:
                if not external(dep, target):
                    visit(shipped[Path(dep).name])
            visiting.remove(path)
            ordered.append(path)

        for relative in required:
            visit(bundle / relative)
        for name in config["runtimeLoaded"]:
            if name in shipped and shipped[name].parent.name == "lib":
                visit(shipped[name])
        entries = []
        for path in sorted(bundle.rglob("*")):
            if path.is_file():
                executable = path.name == "k-infer-probe"
                path.chmod(0o700 if executable else 0o600)
                entries.append({"path": path.relative_to(bundle).as_posix(), "sha256": digest(path),
                                "size": path.stat().st_size, "executable": executable})
        manifest = {"schema": 1, "version": lock["bundleVersion"], "platform": target, "minimumOs": config["minimumOs"],
                    "minimumDriver": config["minimumDriver"], "gpu": config["gpu"], "tritonVersion": lock["tritonVersion"],
                    "javacppVersion": lock["javacppVersion"], "files": entries, "components": components,
                    "loadOrder": [p.relative_to(bundle).as_posix() for p in ordered],
                    "probe": "bin/k-infer-probe", "releaseApproved": config["releaseApproved"]}
        manifest_bytes = (json.dumps(manifest, sort_keys=True, indent=2) + "\n").encode()
        (bundle / "manifest.json").write_bytes(manifest_bytes)
        final = output / target
        if final.exists():
            raise ValueError(f"Bundle already exists: {final}; use a new output directory")
        shutil.move(bundle, final)


def verify_bundle(bundle, target, release=True):
    # OS-chosen ancestors such as macOS /var may be symlinks. Reject links within the bundle.
    bundle = bundle.resolve()
    raw = (bundle / "manifest.json").read_bytes()
    if len(raw) > 1024**2:
        raise ValueError("Oversized native manifest")
    manifest = json.loads(raw)
    if manifest["schema"] != 1 or manifest["platform"] != target or (release and not manifest["releaseApproved"]):
        raise ValueError(f"Bundle not approved for release or wrong platform: {target}")
    paths = set()
    total = 0
    for entry in manifest["files"]:
        path = bundle / safe_path(entry["path"])
        if (not isinstance(entry["size"], int) or not 0 <= entry["size"] <= LIMIT or
                not re.fullmatch("[0-9a-f]{64}", entry["sha256"])):
            raise ValueError("Invalid native file metadata")
        if entry["path"] in paths or path.is_symlink() or any(
                p.is_symlink() for p in path.parents if p.is_relative_to(bundle)):
            raise ValueError("Duplicate/symlink native entry")
        paths.add(entry["path"])
        total += entry["size"]
        if path.stat().st_size != entry["size"] or digest(path) != entry["sha256"]:
            raise ValueError(f"Corrupt bundle: {path}")
    if total > LIMIT or len(paths) > 4096:
        raise ValueError("Oversized bundle")
    contents = list(bundle.rglob("*"))
    if any(p.is_symlink() for p in contents):
        raise ValueError("Native bundle contains a symlink")
    actual = {p.relative_to(bundle).as_posix() for p in contents if not p.is_dir()}
    if actual != paths | {"manifest.json"}:
        raise ValueError("Unmanifested native contents")
    for component in manifest["components"]:
        if not component["version"] or not component["provenance"] or not component["licenses"] or any(
                p not in paths or not p.startswith("licenses/") for p in component["licenses"]):
            raise ValueError("Missing component redistribution evidence")
    suffix = "dylib" if target == PLATFORMS[0] else "so"
    required = {f"lib/libjnijavacpp.{suffix}", f"lib/libtritonserver.{suffix}", f"lib/libjnitritonserver.{suffix}"}
    backend = "metal" if target == PLATFORMS[0] else "cuda"
    if (not manifest["components"] or not manifest["loadOrder"] or
            len(set(manifest["loadOrder"])) != len(manifest["loadOrder"]) or
            any(p not in paths for p in manifest["loadOrder"]) or
            not required.issubset(manifest["loadOrder"]) or
            f"backends/{backend}/libtriton_{backend}.so" not in paths or
            manifest.get("probe") not in paths or
            not next(e for e in manifest["files"] if e["path"] == manifest["probe"]).get("executable")):
        raise ValueError("Incomplete native manifest")
    return manifest


def assemble(lock_path, bundles, output, mode, development=False):
    lock = read_lock(lock_path)
    targets = PLATFORMS if mode == "universal" else () if mode == "none" else (mode,)
    output.mkdir(parents=True, exist_ok=True)
    selected = []
    for target in targets:
        if target not in PLATFORMS:
            raise ValueError(f"Unknown distribution mode: {mode}")
        source = bundles / target
        manifest = verify_bundle(source, target, release=not development)
        if (manifest["version"], manifest["tritonVersion"], manifest["javacppVersion"]) != (
                lock["bundleVersion"], lock["tritonVersion"], lock["javacppVersion"]):
            raise ValueError("Bundle shared JVM/JNI versions differ from lockfile")
        selected.append((source, manifest))
    # Validate every input before modifying the output, including the universal pair.
    native_output = output / "native"
    if native_output.exists():
        shutil.rmtree(native_output)  # This command owns its generated output only.
    for source, manifest in selected:
        shutil.copytree(source, native_output / manifest["platform"])


def acquire(lock_path, inputs, target, allow_download=False):
    config = read_lock(lock_path)["platforms"][target]
    specs = [s for a in config["artifacts"] for s in [a, *a.get("licenses", [])]]
    for spec in specs:
        path = input_path(inputs, spec["path"])
        if path.exists():
            verify_pinned(path, spec)
            continue
        url = spec.get("url", "")
        if not allow_download or not url.startswith("https://") or not re.fullmatch("[0-9a-f]{64}", spec.get("sha256", "")):
            raise ValueError(f"Missing pinned input {spec['path']}; acquisition requires HTTPS URL, SHA-256, and --allow-download")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    if not response.url.startswith("https://"):
                        raise ValueError("Acquisition redirected away from HTTPS")
                    size = 0
                    while block := response.read(65536):
                        size += len(block)
                        if size > LIMIT:
                            raise ValueError("Download exceeds size bound")
                        output.write(block)
                output.flush()
                verify_pinned(temporary, spec)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)


def audit(paths, target, output):
    # Observations are never promoted into production approval or the lock automatically.
    entries = []
    for root in paths:
        candidates = [root] if root.is_file() else sorted(root.rglob("*"))
        for path in candidates:
            if not path.is_file():
                continue
            if path.suffix == ".jar":
                with zipfile.ZipFile(path) as archive:
                    natives = [i for i in archive.infolist() if i.filename.endswith((".so", ".dylib"))]
                    entries.append({"input": path.name, "sha256": digest(path), "nativeEntries": [i.filename for i in natives]})
                    for entry in natives:
                        if entry.file_size > LIMIT:
                            raise ValueError("Oversized audit jar entry")
                        with tempfile.TemporaryDirectory() as temp:
                            extracted = Path(temp) / Path(entry.filename).name
                            extracted.write_bytes(archive.read(entry))
                            try:
                                info = inspect(extracted, target)
                            except ValueError as error:
                                info = {"error": str(error)}
                            entries.append({"input": path.name, "entry": entry.filename, "sha256": digest(extracted), **info})
            elif path.name.endswith((".so", ".dylib")) or ".so." in path.name or ".dylib" in path.name:
                try:
                    info = inspect(path, target)
                except ValueError as error:
                    info = {"error": str(error)}
                entries.append({"input": path.name, "sha256": digest(path), **info})
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"platform": target, "releaseApproved": False, "observations": entries}, indent=2) + "\n")


def devlock(repo, inputs, output, target):
    """Generate an unapproved development lock from explicitly supplied local inputs.

    Observes the actual dependency closure, ABI baselines and license files. Never marks
    anything release-approved, and never rewrites the version-controlled release lock.
    """
    config = json.loads((inputs / "devlock-inputs.json").read_text())
    suffix = "dylib" if target == PLATFORMS[0] else "so"
    artifacts = []

    def add(component, version, provenance, path, destination, entry=None, licenses=()):
        spec = {"component": component, "version": version, "provenance": provenance,
                "path": path, "destination": destination, "sha256": digest(input_path(inputs, path))}
        if entry:
            spec["entry"] = entry
            with zipfile.ZipFile(input_path(inputs, path)) as archive:
                info = archive.getinfo(entry)
                if info.file_size > LIMIT:
                    raise ValueError("Oversized jar entry")
        spec["licenses"] = [{"path": p, "destination": d, "sha256": digest(input_path(inputs, p))} for p, d in licenses]
        artifacts.append(spec)

    for item in config["artifacts"]:
        add(item["component"], item["version"], item["provenance"], item["path"], item["destination"],
            item.get("entry"), [(x["path"], x["destination"]) for x in item["licenses"]])

    # Explicitly declared search directories for @rpath/$ORIGIN-style references. No implicit search.
    search = [input_path(inputs, d) for d in config["searchDirs"]]

    def resolve(dep, referrer):
        candidate = Path(dep)
        if candidate.is_absolute() and candidate.exists():
            return candidate
        for directory in search:
            found = directory / candidate.name
            if found.is_file():
                return found
        raise ValueError(f"Cannot resolve development dependency {dep} of {referrer}; add its directory to searchDirs")

    # Walk the closure of every supplied library and add each non-external dependency.
    with tempfile.TemporaryDirectory() as temp:
        staged = {}
        pending = []
        for spec in artifacts:
            path = Path(temp) / spec["destination"].split("/")[-1]
            copy_artifact(spec, inputs, path)
            staged[path.name] = path
            pending.append(path)
        baseline = "0.0"
        while pending:
            current = pending.pop()
            info = inspect(current, target)
            baseline = max(baseline, info["baseline"], key=version)
            for dep in info["dependencies"]:
                name = Path(dep).name
                if external(dep, target) or name in staged:
                    continue
                source = resolve(dep, current.name)
                licenses = []
                cellar = re.match(r"(/opt/homebrew/Cellar/([^/]+)/([^/]+))/", str(source.resolve()))
                if cellar:
                    for candidate in sorted(Path(cellar.group(1)).iterdir()):
                        if re.search(r"licen|copying|notice", candidate.name, re.I) and candidate.is_file():
                            licenses.append((str(candidate), f"licenses/{cellar.group(2)}-{candidate.name}"))
                    name_version = (cellar.group(2), cellar.group(3), f"homebrew-cellar:{cellar.group(1)}")
                else:
                    name_version = (name, "unknown", f"local-file:{source.resolve()}")
                if not licenses:
                    raise ValueError(f"No license/notice evidence found for {dep}")
                def declare(value):
                    relative = os.path.relpath(Path(value).resolve(), inputs.resolve())
                    return str(Path(value).resolve()) if relative.startswith("..") else relative

                spec = {"component": name_version[0], "version": name_version[1], "provenance": name_version[2],
                        "path": declare(source), "destination": f"lib/{name}", "sha256": digest(source),
                        "licenses": [{"path": declare(p), "destination": d, "sha256": digest(Path(p))} for p, d in licenses]}
                artifacts.append(spec)
                path = Path(temp) / name
                copy_artifact(spec, inputs, path)
                staged[name] = path
                pending.append(path)

    lock = read_lock(repo / "native/dependencies.lock.json")
    lock["approved"] = False
    for name in PLATFORMS:
        lock["platforms"][name]["artifacts"] = []
    platform_config = lock["platforms"][target]
    platform_config["sdk"] = {"path": config["sdk"], "treeSha256": tree_hash(input_path(inputs, config["sdk"]))}
    platform_config["tools"] = config["tools"]
    platform_config["cmakePrefixes"] = config.get("cmakePrefixes", [])
    platform_config["artifacts"] = artifacts
    platform_config["runtimeLoaded"] = config.get("runtimeLoaded", [])
    platform_config["minimumOs"] = baseline
    platform_config["releaseApproved"] = False
    platform_config["blockers"] = platform_config["blockers"] + [
        f"Development inputs only: observed ABI baseline {baseline} from local build machine artifacts",
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(lock, indent=2) + "\n")
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "package", "assemble", "acquire", "audit", "devlock"))
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--build-output", type=Path)
    parser.add_argument("--bundles", type=Path)
    parser.add_argument("--target", choices=PLATFORMS, default=PLATFORMS[0])
    parser.add_argument("--mode", choices=(*PLATFORMS, "universal", "none"), default="none")
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--allow-download", action="store_true")
    parser.add_argument("--audit-path", type=Path, action="append", default=[])
    args = parser.parse_args()
    lock = args.lock or args.repo / "native/dependencies.lock.json"
    if args.command == "build":
        native_build(args.repo, lock, args.inputs, args.output, args.target)
    elif args.command == "package":
        package(args.repo, lock, args.inputs, args.build_output, args.output, args.target)
    elif args.command == "assemble":
        assemble(lock, args.bundles, args.output, args.mode, args.development)
    elif args.command == "acquire":
        acquire(lock, args.inputs, args.target, args.allow_download)
    elif args.command == "devlock":
        devlock(args.repo, args.inputs, args.output, args.target)
    else:
        audit(args.audit_path, args.target, args.output)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError) as error:
        raise SystemExit(f"Native bundle: {error}") from error
