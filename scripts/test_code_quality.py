import hashlib
import io
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import code_quality as cq  # noqa: E402


def report_xml(covered, missed, files=()):
    body = "".join(
        f'<package name="p"><sourcefile name="{n}"><counter type="LINE" missed="{m}" covered="{c}"/>'
        f"</sourcefile></package>" for n, c, m in files)
    return (f'<report name="r">{body}<counter type="INSTRUCTION" missed="1" covered="1"/>'
            f'<counter type="LINE" missed="{missed}" covered="{covered}"/></report>')


class ProjectLayout(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "project.yaml").write_text(
            "modules:\n  - app/shared\n  - ./server\n  - web\n\nplugins:\n  - ./plugins/x\n")
        modules = {
            "app/shared": "product:\n  type: kmp/lib\n  platforms: [jvm, wasmJs]\n",
            "server": "product: jvm/app\n",
            "web": "product: wasm-js/app\n",
        }
        for module, yaml in modules.items():
            (self.root / module).mkdir(parents=True)
            (self.root / module / "module.yaml").write_text(yaml)
        for rel in ("app/shared/src/A.kt", "app/shared/src@jvm/B.kt", "app/shared/src@wasmJs/C.kt",
                    "app/shared/test@wasmJs/D.kt", "server/src/E.kt", "server/test/F.kt",
                    "server/build/G.kt", "web/src/H.kt", "plugins/x/src/I.kt"):
            (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
            (self.root / rel).write_text("")

    def tearDown(self):
        self.tmp.cleanup()

    def test_modules_come_only_from_modules_section(self):
        self.assertEqual(cq.project_modules(self.root), ["app/shared", "server", "web"])

    def test_jvm_module_detection(self):
        self.assertTrue(cq.is_jvm_module(self.root / "app/shared"))
        self.assertTrue(cq.is_jvm_module(self.root / "server"))
        self.assertFalse(cq.is_jvm_module(self.root / "web"))

    def test_jvm_only_roots_drop_other_platforms(self):
        roots = [d.name for d in cq.source_dirs(self.root / "app/shared", ("src",), jvm_only=True)]
        self.assertEqual(roots, ["src", "src@jvm"])


class ToolDownload(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        base = Path(self.tmp.name)
        self.repo, self.cache = base / "repo", base / "cache"
        (self.repo / "g/a/1").mkdir(parents=True)
        self.payload = b"jar bytes"
        (self.repo / "g/a/1/a-1.jar").write_bytes(self.payload)
        self.good = {"a": ("g/a/1/a-1.jar", hashlib.sha256(self.payload).hexdigest())}
        self.url = self.repo.as_uri()

    def tearDown(self):
        self.tmp.cleanup()

    def test_downloads_verifies_and_reuses_cache(self):
        jar = cq.ensure_tool("a", self.cache, self.url, self.good)
        self.assertEqual(jar.read_bytes(), self.payload)
        (self.repo / "g/a/1/a-1.jar").unlink()
        self.assertEqual(cq.ensure_tool("a", self.cache, self.url, self.good), jar)

    def test_checksum_mismatch_fails_without_leaving_files(self):
        bad = {"a": ("g/a/1/a-1.jar", "0" * 64)}
        with self.assertRaisesRegex(cq.QualityError, "Checksum mismatch"):
            cq.ensure_tool("a", self.cache, self.url, bad)
        self.assertEqual(list(self.cache.iterdir()), [])

    def test_tampered_cache_is_replaced(self):
        self.cache.mkdir()
        (self.cache / "a-1.jar").write_bytes(b"tampered")
        jar = cq.ensure_tool("a", self.cache, self.url, self.good)
        self.assertEqual(jar.read_bytes(), self.payload)

    def test_pinned_tools_have_sha256_digests(self):
        for rel, digest in cq.TOOLS.values():
            self.assertRegex(digest, r"^[0-9a-f]{64}$")
            self.assertTrue(rel.endswith(".jar"))


class CoverageThreshold(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.xml = Path(self.tmp.name) / "report.xml"

    def tearDown(self):
        self.tmp.cleanup()

    def status(self, covered, missed, minimum=cq.MIN_LINE_COVERAGE):
        self.xml.write_text(report_xml(covered, missed))
        with mock.patch("sys.stdout", io.StringIO()), mock.patch("sys.stderr", io.StringIO()):
            return cq.enforce_threshold(self.xml, minimum)

    def test_below_minimum_fails(self):
        self.assertEqual(self.status(699, 301), 1)
        self.assertEqual(self.status(899, 101, 90.0), 1)

    def test_at_or_above_minimum_passes(self):
        self.assertEqual(self.status(700, 300), 0)
        self.assertEqual(self.status(900, 100, 90.0), 0)

    def test_uses_top_level_line_counter(self):
        self.xml.write_text(report_xml(3, 1, [("X.kt", 0, 50)]))
        self.assertEqual(cq.line_coverage(self.xml), (3, 1, 75.0))
        self.assertEqual(list(cq.file_coverage(self.xml)), [(50, 0, "p/X.kt")])

    def test_empty_or_missing_counter_is_an_error(self):
        self.xml.write_text(report_xml(0, 0))
        with self.assertRaises(cq.QualityError):
            cq.line_coverage(self.xml)
        self.xml.write_text('<report name="r"/>')
        with self.assertRaises(cq.QualityError):
            cq.line_coverage(self.xml)


class ClassExtraction(unittest.TestCase):
    def test_copies_only_class_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            jar = Path(tmp) / "m.jar"
            with zipfile.ZipFile(jar, "w") as z:
                for name in ("org/A.class", "META-INF/versions/9/org/B.class", "module-info.class",
                             "res/x.xml", "../evil.class"):
                    z.writestr(name, b"x")
            dest = Path(tmp) / "out"
            self.assertEqual(cq.extract_classes(jar, dest), 1)
            self.assertTrue((dest / "org/A.class").is_file())
            self.assertFalse((Path(tmp) / "evil.class").exists())


class CheckPropagation(unittest.TestCase):
    def test_compatibility_commands_delegate_to_toolchain(self):
        with mock.patch.object(cq, "run", return_value=0) as run:
            root = Path("/repo")
            cq.lint(root, None)
            cq.lint(root, None, fix=True)
            cq.detekt(root, None)
        self.assertEqual(run.call_args_list, [
            mock.call([root / "kotlin", "check", "lint"], cwd=root),
            mock.call([root / "kotlin", "do", "format"], cwd=root),
            mock.call([root / "kotlin", "check", "detekt"], cwd=root),
        ])

    def test_check_preserves_coverage_and_toolchain_options(self):
        with mock.patch.object(cq, "run", return_value=1) as run, \
                mock.patch.object(cq, "coverage", return_value=0) as coverage, \
                mock.patch("sys.stderr", io.StringIO()):
            self.assertEqual(cq.check(Path("/repo"), None, build_dir="/alt", only=["core"]), 1)
        run.assert_called_once_with(
            [Path("/repo/kotlin"), "check", "--build-dir", "/alt", "-m", "core"], cwd=Path("/repo"))
        coverage.assert_called_once_with(Path("/repo"), None, cq.MIN_LINE_COVERAGE, "/alt", ["core"])

    def run_check(self, steps):
        with mock.patch("sys.stdout", io.StringIO()), mock.patch("sys.stderr", io.StringIO()) as err:
            return cq.check(None, None, steps=steps), err.getvalue()

    def test_all_steps_run_and_any_failure_fails(self):
        calls = []

        def step(name, result):
            def run():
                calls.append(name)
                if isinstance(result, Exception):
                    raise result
                return result
            return run

        status, err = self.run_check({"lint": step("lint", 1), "detekt": step("detekt", cq.QualityError("boom")),
                                      "coverage": step("coverage", 0)})
        self.assertEqual(status, 1)
        self.assertEqual(calls, ["lint", "detekt", "coverage"])
        self.assertIn("Failed checks: lint, detekt", err)

    def test_passes_when_every_step_passes(self):
        self.assertEqual(self.run_check({"lint": lambda: 0, "coverage": lambda: 0})[0], 0)


class CoverageRun(unittest.TestCase):
    """Drives coverage() with a fake toolchain to check freshness and failure handling."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "project.yaml").write_text("modules:\n  - lib\n  - app\n")
        for module, product in (("lib", "jvm/lib"), ("app", "jvm/app")):
            (self.root / module / "src").mkdir(parents=True)
            (self.root / module / "src/Main.kt").write_text("")
            (self.root / module / "module.yaml").write_text(f"product: {product}\n")
        (self.root / "lib/test").mkdir()
        (self.root / "lib/test/LibTest.kt").write_text("")
        self.stale = self.root / "build/reports/kover/stale.txt"
        self.stale.parent.mkdir(parents=True)
        self.stale.write_text("old")
        self.commands = []

    def tearDown(self):
        self.tmp.cleanup()

    def fake_run(self, test_status=0, covered=80):
        def run(args, cwd=None):
            args = [str(a) for a in args]
            self.commands.append(args)
            if args[1] == "test":
                arg_file = Path(args[-1].split("=file:", 1)[1])
                ic = Path(arg_file.read_text().splitlines()[0].split("=", 1)[1])
                ic.write_bytes(b"ic")
                return test_status
            if args[1] == "task":
                name = args[-1].split(":")[1]
                jar = self.root / f"build/tasks/_{name}_jarJvm/{name}-jvm.jar"
                jar.parent.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(jar, "w") as z:
                    z.writestr(f"org/{name}/K.class", b"x")
                return 0
            xml = Path(args[args.index("--xml") + 1])
            xml.write_text(report_xml(covered, 100 - covered))
            return 0
        return run

    def coverage(self, **kwargs):
        with mock.patch.object(cq, "ensure_tool", lambda name, cache: Path(f"/tools/{name}.jar")), \
                mock.patch("sys.stdout", io.StringIO()), mock.patch("sys.stderr", io.StringIO()):
            return cq.coverage(self.root, None, **kwargs)

    def test_fresh_reports_cover_every_jvm_module(self):
        with mock.patch.object(cq, "run", self.fake_run()):
            self.assertEqual(self.coverage(), 0)
        self.assertFalse(self.stale.exists())
        tests = [c for c in self.commands if c[1] == "test"]
        self.assertEqual([c[c.index("-m") + 1] for c in tests], ["lib"])
        report = next(c for c in self.commands if "report" in c)
        classfiles = [report[i + 1] for i, a in enumerate(report) if a == "--classfiles"]
        self.assertEqual([Path(c).name for c in classfiles], ["lib", "app"])

    def test_low_coverage_fails(self):
        with mock.patch.object(cq, "run", self.fake_run(covered=69)):
            self.assertEqual(self.coverage(), 1)

    def test_test_failure_is_propagated(self):
        with mock.patch.object(cq, "run", self.fake_run(test_status=1)):
            with self.assertRaisesRegex(cq.QualityError, "tests failed"):
                self.coverage()

    def test_module_filter_and_build_dir(self):
        with mock.patch.object(cq, "run", self.fake_run()):
            with self.assertRaisesRegex(cq.QualityError, "Unknown JVM modules"):
                self.coverage(only=("nope",))
            build = self.root / "alt"
            # The fake toolchain writes jars under build/, so an alternate dir finds none.
            with self.assertRaisesRegex(cq.QualityError, "Expected one jar"):
                self.coverage(build_dir=build, only=("lib",))
        self.assertIn("--build-dir", self.commands[0])
        self.assertTrue(os.path.isdir(build / "kover"))


if __name__ == "__main__":
    unittest.main()
