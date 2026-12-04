#!/usr/bin/env python3
"""Kover JVM coverage and compatibility shortcuts for Toolchain quality checks.

Tool jars are pinned by version and SHA-256 and cached under build/quality-tools/.
Only a cache miss uses the network. Nothing is installed globally.
"""
import argparse
import hashlib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

ROOT = Path(__file__).resolve().parent.parent
MAVEN = "https://repo.maven.apache.org/maven2"
TOOLS = {
    "kover-cli": ("org/jetbrains/kotlinx/kover-cli/0.9.11/kover-cli-0.9.11.jar",
                  "6889035c98fd91484f0d37e799d73a58322a64bdcba446a2cc3a6cdaf7ff6d56"),
    # The agent jar name must not change: its manifest Boot-Class-Path refers to it.
    "kover-agent": ("org/jetbrains/kotlinx/kover-jvm-agent/0.9.11/kover-jvm-agent-0.9.11.jar",
                    "f1f861d50ccffd207ad6b4472da038d27961a396c5674ba7f850c01a15287bc0"),
}
MIN_LINE_COVERAGE = 70.0
# Compose resource accessors and kotlinx.serialization serializers are generated code.
COVERAGE_EXCLUDES = ("org.gsio.kkt.resources.*", "*$$serializer")
COVERAGE_INCLUDES = ("org.gsio.*",)


class QualityError(Exception):
    pass


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ensure_tool(name, cache_dir, base_url=MAVEN, tools=TOOLS):
    """Return a verified cached tool jar, downloading it on a cache miss."""
    rel, expected = tools[name]
    target = Path(cache_dir) / Path(rel).name
    if target.is_file() and sha256(target) == expected:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=f".{target.name}.", suffix=".part")
    os.close(fd)
    try:
        with urllib.request.urlopen(f"{base_url}/{rel}", timeout=120) as response, open(tmp, "wb") as out:
            shutil.copyfileobj(response, out)
        actual = sha256(tmp)
        if actual != expected:
            raise QualityError(f"Checksum mismatch for {name}: expected {expected}, got {actual}")
        os.replace(tmp, target)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return target


def project_modules(root):
    """Module directories listed in project.yaml, in declaration order."""
    modules, inside = [], False
    for line in (Path(root) / "project.yaml").read_text().splitlines():
        if re.match(r"^\S", line):
            inside = line.strip() == "modules:"
            continue
        match = re.match(r"^\s+-\s+(\S+)\s*$", line)
        if inside and match:
            modules.append(match.group(1).removeprefix("./"))
    return modules


def is_jvm_module(module_dir):
    text = (Path(module_dir) / "module.yaml").read_text()
    simple = re.search(r"^product:\s*(\S+)\s*$", text, re.M)
    if simple:
        return simple.group(1).startswith("jvm/")
    product_type = re.search(r"^\s+type:\s*(\S+)", text, re.M)
    platforms = re.search(r"^\s+platforms:\s*\[([^\]]*)\]", text, re.M)
    if product_type and product_type.group(1).startswith("jvm/"):
        return True
    return bool(platforms and "jvm" in {p.strip() for p in platforms.group(1).split(",")})


def source_dirs(module_dir, kinds=("src", "test"), jvm_only=False):
    """First-party source roots such as src, src@jvm, test, and test@wasmJs."""
    result = []
    for child in sorted(Path(module_dir).iterdir()):
        name, _, qualifier = child.name.partition("@")
        if not child.is_dir() or name not in kinds:
            continue
        if jvm_only and qualifier and qualifier != "jvm":
            continue
        result.append(child)
    return result


def run(args, cwd=ROOT):
    print("+ " + " ".join(str(a) for a in args), flush=True)
    return subprocess.run([str(a) for a in args], cwd=cwd).returncode


def lint(root, cache, fix=False):
    return run([Path(root) / "kotlin", *(["do", "format"] if fix else ["check", "lint"])], cwd=root)


def detekt(root, cache):
    return run([Path(root) / "kotlin", "check", "detekt"], cwd=root)


def line_coverage(xml_path):
    """Return (covered, missed, percent) from a Kover XML report's top-level LINE counter."""
    report = ET.parse(xml_path).getroot()
    counter = next((c for c in report.findall("counter") if c.get("type") == "LINE"), None)
    if counter is None:
        raise QualityError(f"No LINE counter in {xml_path}")
    covered, missed = int(counter.get("covered")), int(counter.get("missed"))
    if covered + missed == 0:
        raise QualityError("Coverage report contains no lines")
    return covered, missed, 100.0 * covered / (covered + missed)


def enforce_threshold(xml_path, minimum):
    covered, missed, percent = line_coverage(xml_path)
    print(f"JVM line coverage: {percent:.2f}% ({covered}/{covered + missed} lines), minimum {minimum:.2f}%")
    if percent < minimum:
        print(f"Coverage {percent:.2f}% is below the {minimum:.2f}% minimum", file=sys.stderr)
        return 1
    return 0


def extract_classes(jar, dest):
    """Copy original (uninstrumented) class files out of a module jar."""
    count = 0
    with zipfile.ZipFile(jar) as archive:
        for entry in archive.namelist():
            if (not entry.endswith(".class") or entry.startswith("META-INF/")
                    or entry.endswith("module-info.class") or ".." in entry.split("/")):
                continue
            target = Path(dest) / entry
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(entry))
            count += 1
    return count


def file_coverage(xml_path):
    """Yield (missed, covered, path) for each source file in a Kover XML report."""
    for package in ET.parse(xml_path).getroot().findall("package"):
        for source in package.findall("sourcefile"):
            for counter in source.findall("counter"):
                if counter.get("type") == "LINE":
                    yield (int(counter.get("missed")), int(counter.get("covered")),
                           f"{package.get('name')}/{source.get('name')}")


def coverage(root, cache, minimum=MIN_LINE_COVERAGE, build_dir=None, only=()):
    """Run JVM tests under the Kover agent and enforce aggregate line coverage.

    `only` restricts tests and measured classes to the named modules (for local iteration).
    """
    root = Path(root)
    build = Path(build_dir).resolve() if build_dir else root / "build"
    layout = ["--build-dir", build] if build_dir else []
    agent, cli = ensure_tool("kover-agent", cache), ensure_tool("kover-cli", cache)
    work, reports = build / "kover", build / "reports/kover"
    for stale in (work, reports):
        shutil.rmtree(stale, ignore_errors=True)
    work.mkdir(parents=True)
    modules = [m for m in project_modules(root) if is_jvm_module(root / m)]
    if only:
        unknown = set(only) - {Path(m).name for m in modules}
        if unknown:
            raise QualityError("Unknown JVM modules: " + ", ".join(sorted(unknown)))
        modules = [m for m in modules if Path(m).name in only]
    binaries, failures = [], []
    for module in modules:
        if not any(d.rglob("*.kt") for d in source_dirs(root / module, ("test",), jvm_only=True)):
            continue
        name = Path(module).name
        ic = work / f"{name}.ic"
        args = work / f"{name}.args"
        args.write_text(f"report.file={ic}\nreport.append=false\n"
                        + "".join(f"include={p}\n" for p in COVERAGE_INCLUDES))
        if run([root / "kotlin", "test", *layout, "-m", name, "-p", "jvm",
                f"--jvm-args=-javaagent:{agent}=file:{args}"], cwd=root):
            failures.append(name)
        if ic.is_file():
            binaries.append(ic)
    if failures:
        raise QualityError("JVM tests failed under coverage: " + ", ".join(failures))
    if not binaries:
        raise QualityError("No coverage data was recorded")
    classfiles, sources = [], []
    for module in modules:
        name = Path(module).name
        if run([root / "kotlin", "task", *layout, f":{name}:jarJvm"], cwd=root):
            raise QualityError(f"Could not build {name} classes")
        jars = sorted((build / f"tasks/_{name}_jarJvm").glob("*.jar"))
        if len(jars) != 1:
            raise QualityError(f"Expected one jar for {name}, found {len(jars)}")
        dest = work / "classes" / name
        if extract_classes(jars[0], dest):
            classfiles.append(dest)
        sources.extend(source_dirs(root / module, ("src",), jvm_only=True))
    reports.mkdir(parents=True)
    xml = reports / "report.xml"
    command = ["java", "-jar", cli, "report", *binaries, "--title", "k-infer JVM coverage",
               "--xml", xml, "--html", reports / "html"]
    for d in classfiles:
        command += ["--classfiles", d]
    for d in sources:
        command += ["--src", d]
    for pattern in COVERAGE_INCLUDES:
        command += ["--include", pattern]
    for pattern in COVERAGE_EXCLUDES:
        command += ["--exclude", pattern]
    if run(command, cwd=root) or not xml.is_file():
        raise QualityError("Kover report generation failed")
    print("Least-covered files (missed/covered lines):")
    for missed, covered, path in sorted(file_coverage(xml), reverse=True)[:15]:
        print(f"  {missed:5} / {covered:5}  {path}")
    print(f"Coverage reports: {reports / 'html/index.html'}, {xml}")
    return enforce_threshold(xml, minimum)


def check(root, cache, minimum=MIN_LINE_COVERAGE, steps=None, build_dir=None, only=()):
    layout = ["--build-dir", build_dir] if build_dir else []
    modules = [arg for module in only for arg in ("-m", module)]
    steps = steps or {
        "toolchain": lambda: run([Path(root) / "kotlin", "check", *layout, *modules], cwd=root),
        "coverage": lambda: coverage(root, cache, minimum, build_dir, only),
    }
    failed = []
    for name, step in steps.items():
        try:
            status = step()
        except QualityError as error:
            print(f"{name}: {error}", file=sys.stderr)
            status = 1
        if status:
            failed.append(name)
    if failed:
        print("Failed checks: " + ", ".join(failed), file=sys.stderr)
        return 1
    print("All quality checks passed")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("lint", "format", "detekt", "coverage", "check"))
    parser.add_argument("--min-line-coverage", type=float, default=MIN_LINE_COVERAGE)
    parser.add_argument("--build-dir", help="coverage: alternate Kotlin Toolchain build directory")
    parser.add_argument("-m", "--module", action="append", default=[],
                        help="coverage: only test and measure this module (repeatable)")
    args = parser.parse_args(argv)
    cache = ROOT / "build/quality-tools"
    try:
        if args.command == "lint":
            return lint(ROOT, cache)
        if args.command == "format":
            return lint(ROOT, cache, fix=True)
        if args.command == "detekt":
            return detekt(ROOT, cache)
        if args.command == "coverage":
            return coverage(ROOT, cache, args.min_line_coverage, args.build_dir, args.module)
        return check(ROOT, cache, args.min_line_coverage, build_dir=args.build_dir, only=args.module)
    except QualityError as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
