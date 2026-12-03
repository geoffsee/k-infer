"""Offline pipeline gates. Run: python3 -m unittest discover -s scripts -p 'test_native_*.py'."""
import copy
import json
from pathlib import Path
import stat
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import native_bundle as n


class NativeBundleTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.lock = n.read_lock(Path(__file__).resolve().parents[1] / "native/dependencies.lock.json")
        self.lock_path = self.root / "lock.json"
        self.lock_path.write_text(json.dumps(self.lock))

    def bundle(self, target=n.PLATFORMS[0], approved=False):
        bundle = self.root / "bundles" / target
        bundle.mkdir(parents=True)
        suffix, backend = ("dylib", "metal") if target == n.PLATFORMS[0] else ("so", "cuda")
        paths = [f"lib/libjnijavacpp.{suffix}", f"lib/libtritonserver.{suffix}",
                 f"lib/libjnitritonserver.{suffix}", f"backends/{backend}/libtriton_{backend}.so",
                 "bin/k-infer-probe", "licenses/LICENSE"]
        entries = []
        for relative in paths:
            p = bundle / relative
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(relative.encode())
            entries.append({"path": relative, "sha256": n.digest(p), "size": p.stat().st_size,
                            "executable": relative == "bin/k-infer-probe"})
        manifest = {
            "schema": 1, "version": self.lock["bundleVersion"], "platform": target,
            "tritonVersion": self.lock["tritonVersion"], "javacppVersion": self.lock["javacppVersion"],
            "releaseApproved": approved, "files": entries, "loadOrder": paths[:3],
            "probe": "bin/k-infer-probe", "components": [
                {"name": "fixture", "version": "1", "provenance": "test", "licenses": ["licenses/LICENSE"]}],
        }
        self.write_manifest(bundle, manifest)
        return bundle, manifest

    def write_manifest(self, bundle, manifest):
        (bundle / "manifest.json").write_text(json.dumps(manifest))

    def test_safe_paths(self):
        for value in ("../x", "/x", "a//b", "a/./b", "a\\b", "a:b", "", "a\0b"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                n.safe_path(value)
        self.assertEqual(n.safe_path("lib/a.so"), Path("lib/a.so"))

    def test_relative_input_cannot_escape_through_symlink(self):
        outside = self.root / "outside"
        outside.mkdir()
        inputs = self.root / "inputs"
        inputs.mkdir()
        (inputs / "escape").symlink_to(outside, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "escapes"):
            n.input_path(inputs, "escape/a")

    def test_pinned_hash(self):
        p = self.root / "input"
        p.write_bytes(b"data")
        n.verify_pinned(p, {"sha256": n.digest(p)})
        with self.assertRaisesRegex(ValueError, "corrupt"):
            n.verify_pinned(p, {"sha256": "0" * 64})

    def test_sdk_symlink_rejected(self):
        (self.root / "link").symlink_to(self.lock_path)
        with self.assertRaisesRegex(ValueError, "symlinks"):
            n.tree_hash(self.root)

    def test_narrow_external_allowlist(self):
        self.assertTrue(n.external("libcuda.so.1", n.PLATFORMS[1]))
        self.assertFalse(n.external("libcudart.so.13", n.PLATFORMS[1]))
        self.assertFalse(n.external("libstdc++.so.6", n.PLATFORMS[1]))
        self.assertFalse(n.external("/opt/homebrew/lib/libz.dylib", n.PLATFORMS[0]))

    def test_closure_fails_on_unresolved_dependency(self):
        with patch.object(n, "inspect", return_value={"dependencies": ["libmissing.so"], "baseline": "2.17"}):
            with self.assertRaisesRegex(ValueError, "Unresolved"):
                n.closure([self.root / "liba.so"], n.PLATFORMS[1], "2.39")

    def test_closure_fails_on_wrong_abi(self):
        with patch.object(n, "inspect", return_value={"dependencies": [], "baseline": "2.40"}):
            with self.assertRaisesRegex(ValueError, "ABI baseline exceeded"):
                n.closure([self.root / "liba.so"], n.PLATFORMS[1], "2.39")

    def test_closure_fails_on_ambiguous_soname(self):
        with patch.object(n, "inspect", return_value={"dependencies": [], "baseline": "2.17"}):
            with self.assertRaisesRegex(ValueError, "Ambiguous"):
                n.closure([self.root / "a/libx.so", self.root / "b/libx.so"], n.PLATFORMS[1], "2.39")

    def test_elf_relocation_replaces_absolute_dependencies(self):
        p = self.root / "backends/cuda/libtriton_cuda.so"
        info = {"dependencies": ["/machine/libx.so", "libc.so.6"]}
        with patch.object(n, "run") as run:
            n.relocate(p, n.PLATFORMS[1], info, {"libx.so": self.root / "lib/libx.so"})
        self.assertIn(unittest.mock.call("patchelf", "--replace-needed", "/machine/libx.so", "libx.so", p), run.call_args_list)
        self.assertIn(unittest.mock.call("patchelf", "--set-rpath", "$ORIGIN:$ORIGIN/../../lib", p), run.call_args_list)

    def test_relocation_validation_rejects_build_machine_rpath(self):
        info = {"dependencies": [], "rpaths": ["/machine/lib"], "ids": [], "baseline": "2.17"}
        with patch.object(n, "inspect", return_value=info):
            with self.assertRaisesRegex(ValueError, "rpath"):
                n.validate_relocated([self.root / "liba.so"], n.PLATFORMS[1], "2.39")

    def test_jar_symlink_entry_rejected(self):
        jar = self.root / "input.jar"
        entry = zipfile.ZipInfo("liba.so")
        entry.external_attr = (stat.S_IFLNK | 0o777) << 16
        with zipfile.ZipFile(jar, "w") as z:
            z.writestr(entry, "outside")
        with self.assertRaisesRegex(ValueError, "symlink"):
            n.copy_artifact({"path": "input.jar", "sha256": n.digest(jar), "entry": "liba.so"},
                            self.root, self.root / "output.so")

    def test_elf_rpath_must_reach_dependency(self):
        a, b = self.root / "backends/cuda/liba.so", self.root / "lib/libb.so"
        infos = {
            a: {"dependencies": ["libb.so"], "rpaths": ["$ORIGIN"], "ids": [], "baseline": "2.17"},
            b: {"dependencies": [], "rpaths": ["$ORIGIN"], "ids": [], "baseline": "2.17"},
        }
        with patch.object(n, "inspect", side_effect=lambda p, _: infos[p]):
            with self.assertRaisesRegex(ValueError, "cannot reach"):
                n.validate_relocated([a, b], n.PLATFORMS[1], "2.39")
            infos[a]["rpaths"] = ["$ORIGIN:$ORIGIN/../../lib"]
            n.validate_relocated([a, b], n.PLATFORMS[1], "2.39")

    def test_verify_hashes(self):
        bundle, _ = self.bundle()
        n.verify_bundle(bundle, n.PLATFORMS[0], release=False)
        (bundle / "lib/libtritonserver.dylib").write_bytes(b"tampered")
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            n.verify_bundle(bundle, n.PLATFORMS[0], release=False)

    def test_missing_license_evidence(self):
        bundle, m = self.bundle()
        m["components"][0]["licenses"] = []
        self.write_manifest(bundle, m)
        with self.assertRaisesRegex(ValueError, "redistribution"):
            n.verify_bundle(bundle, n.PLATFORMS[0], release=False)

    def test_unmanifested_contents(self):
        bundle, _ = self.bundle()
        (bundle / "unapproved.so").write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "Unmanifested"):
            n.verify_bundle(bundle, n.PLATFORMS[0], release=False)

    def test_symlinked_contents(self):
        bundle, _ = self.bundle()
        p = bundle / "lib/libtritonserver.dylib"
        p.unlink()
        p.symlink_to(self.lock_path)
        with self.assertRaisesRegex(ValueError, "symlink"):
            n.verify_bundle(bundle, n.PLATFORMS[0], release=False)

    def test_incomplete_manifest(self):
        bundle, m = self.bundle()
        m["loadOrder"] = m["loadOrder"][:1]
        self.write_manifest(bundle, m)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            n.verify_bundle(bundle, n.PLATFORMS[0], release=False)

    def test_unmanifested_symlink_directory(self):
        bundle, _ = self.bundle()
        (bundle / "empty-link").symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink"):
            n.verify_bundle(bundle, n.PLATFORMS[0], release=False)

    def test_negative_file_size(self):
        bundle, m = self.bundle()
        m["files"][0]["size"] = -1
        self.write_manifest(bundle, m)
        with self.assertRaisesRegex(ValueError, "metadata"):
            n.verify_bundle(bundle, n.PLATFORMS[0], release=False)

    def test_release_gate(self):
        self.bundle()
        with self.assertRaisesRegex(ValueError, "not approved"):
            n.assemble(self.lock_path, self.root / "bundles", self.root / "out", n.PLATFORMS[0])
        n.assemble(self.lock_path, self.root / "bundles", self.root / "out", n.PLATFORMS[0], development=True)
        self.assertTrue((self.root / "out/native" / n.PLATFORMS[0] / "manifest.json").is_file())

    def test_universal_requires_both_and_keeps_previous_output(self):
        self.bundle(approved=True)
        output = self.root / "out"
        (output / "native").mkdir(parents=True)
        sentinel = output / "native/previous"
        sentinel.write_bytes(b"keep")
        with self.assertRaises(FileNotFoundError):
            n.assemble(self.lock_path, self.root / "bundles", output, "universal")
        self.assertEqual(sentinel.read_bytes(), b"keep")
        self.bundle(n.PLATFORMS[1], approved=True)
        n.assemble(self.lock_path, self.root / "bundles", output, "universal")
        self.assertFalse(sentinel.exists())
        self.assertEqual(len(list((output / "native").iterdir())), 2)

    def test_mismatched_jvm_jni_versions(self):
        bundle, m = self.bundle(approved=True)
        m["javacppVersion"] = "wrong"
        self.write_manifest(bundle, m)
        with self.assertRaisesRegex(ValueError, "versions differ"):
            n.assemble(self.lock_path, self.root / "bundles", self.root / "out", n.PLATFORMS[0])

    def test_none_assembly_removes_only_owned_native_output(self):
        output = self.root / "out"
        (output / "native").mkdir(parents=True)
        (output / "unrelated").write_bytes(b"keep")
        n.assemble(self.lock_path, self.root / "missing", output, "none")
        self.assertFalse((output / "native").exists())
        self.assertTrue((output / "unrelated").exists())

    def test_acquisition_is_offline_by_default(self):
        lock = copy.deepcopy(self.lock)
        lock["platforms"][n.PLATFORMS[0]]["artifacts"] = [{
            "path": "missing", "sha256": "0" * 64, "url": "https://example.invalid/input"}]
        self.lock_path.write_text(json.dumps(lock))
        with patch.object(n.urllib.request, "urlopen") as download:
            with self.assertRaisesRegex(ValueError, "allow-download"):
                n.acquire(self.lock_path, self.root, n.PLATFORMS[0])
            download.assert_not_called()


if __name__ == "__main__":
    unittest.main()
