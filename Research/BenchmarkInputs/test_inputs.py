"""Offline tests with the three pinned plans and synthetic deployment files."""
from contextlib import ExitStack
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


SPEC = importlib.util.spec_from_file_location("preflight", Path(__file__).with_name("inputs.py"))
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return sha256(data).hexdigest()


class Anchors(unittest.TestCase):
    def test_published_identities(self):
        a = M.Inventory()
        inputs = M.anchors(a)
        p, q = inputs["OS_PROJECT_OBJECTS"], inputs["OS_ORDER_OBJECTS"]
        self.assertEqual(a.files, 3)
        self.assertEqual(sorted(p), sorted(q))
        self.assertEqual([k for k in p if p[k] == q[k]], ["_NumericsShims.o"])
        self.assertEqual(len(inputs["OS_PBENCH"]), 6)
        self.assertEqual(len(inputs["harness"]), 5)
        a.close()

    def test_impostor_plan(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder).resolve()
            put(d / "docs/prefill/project-cycle2/evidence" / next(iter(M.PLANS)), b"{}")
            with self.assertRaisesRegex(M.Mismatch, "digest_mismatch"):
                M.anchors(M.Inventory(), d)

    def test_no_default_local_search(self):
        for family in (*M.ROLES, "all"):
            r = M.inspect(family, {})
            self.assertEqual(r["reason"], "unset")
            self.assertFalse(r["can_launch"])

    def test_pinned_harness(self):
        a = M.Inventory()
        M.objects(a, M.REVIEW / "scripts", M.anchors(a)["harness"])
        a.close()
        self.assertEqual(a.files, 8)


class Deployment(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.d = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve() / "two words"
        self.env = {}
        for k in ("OS_PROJECT_QUEUE", *(k for group in M.ROLES.values() for k in group)):
            p = self.d / k
            p.mkdir(parents=True, exist_ok=False)
            self.env[k] = str(p)
        self.queue = self.d / "OS_PROJECT_QUEUE"
        ex = put(self.queue / "exclusive.sh", b"never execute this")
        cases = []
        for size in (8192, 32704):
            for i in range(11):
                name, rel = str(i), f"{size}/{i}.json"
                mark = put(self.queue / "fixtures" / rel, rel.encode())
                cases.append(dict(size=size, path=rel, name=name, sha256=mark))
        pin = put(self.queue / "fixtures/manifest.json", json.dumps(dict(cases=cases)).encode())
        specs = {"OS_PROJECT_QUEUE": {"exclusive.sh": ex, "fixtures/manifest.json": pin}}
        for k in ("OS_PROJECT_OBJECTS", "OS_ORDER_OBJECTS", "OS_PBENCH"):
            specs[k] = {"same": put(self.d / k / "same", k.encode())}
        bases = {k: {"base": put(self.d / k / "base", k.encode())} for k in M.BASES}
        specs["harness"] = {"sample": put(self.d / "scripts/sample", b"fixture")}
        self.folder = self.d / "OS_PBENCH/swift"
        digest = put(self.folder / "x.swift", b"sample")
        pin = sha256(f"x.swift {digest}\n".encode()).hexdigest()
        stack.enter_context(patch.object(M, "BASES", bases))
        stack.enter_context(patch.object(M, "REVIEW", self.d))
        stack.enter_context(patch.object(M, "BUNDLES", {"swift": (1, pin)}))
        stack.enter_context(patch.object(M, "anchors", return_value=specs))

    def test_positive_and_scope(self):
        for family in (*M.ROLES, "all"):
            r = M.inspect(family, self.env)
            self.assertTrue(r["matched"], r)
            self.assertFalse(r["can_launch"] or r["device_checked"] or r["launch_performed"])
            self.assertEqual(r["checkpoint_files_read"], 0)
        (self.d / "OS_ORDER_OBJECTS/same").unlink()
        self.assertTrue(M.inspect("project", self.env)["matched"])
        self.assertFalse(M.inspect("all", self.env)["matched"])

    def reject(self, component, reason, env=None):
        r = M.inspect("all", self.env if env is None else env)
        self.assertFalse(r["matched"] or r["can_launch"])
        self.assertEqual((r["component"], r["reason"]), (component, reason))
        self.assertNotIn(str(self.d), str(r))

    def test_swapped_release_trees(self):
        x, y = "OS_PROJECT_OBJECTS", "OS_ORDER_OBJECTS"
        self.reject(x, "digest_mismatch", {**self.env, x: self.env[y], y: self.env[x]})
        self.reject(y, "aliased_roles", {**self.env, y: self.env[x]})

    def test_new_wrapper_refused(self):
        put(self.queue / "exclusive.sh", b"replacement")
        self.reject("OS_PROJECT_QUEUE", "digest_mismatch")

    def test_edited_last_fixture(self):
        put(self.queue / "fixtures/32704/10.json", b"change")
        self.reject("fixtures", "digest_mismatch")

    def test_extra_or_changed_swift(self):
        other = self.folder / "unregistered.swift"
        put(other, b"hello")
        self.reject("swift", "swift_inventory")
        other.unlink()
        put(self.folder / "x.swift", b"other")
        self.reject("swift", "swift_digest")

    def test_link_even_to_identical_bytes(self):
        p = self.d / "OS_PBENCH/same"
        a = self.d / "other"
        p.rename(a)
        p.symlink_to(a)
        self.reject("OS_PBENCH", "noncanonical_file")

    def test_relative_and_aliased_roots(self):
        key = "OS_PROJECT_QUEUE"
        self.reject(key, "noncanonical_directory", {**self.env, key: "."})
        link = self.d / "queue"
        link.symlink_to(self.queue, target_is_directory=True)
        self.reject(key, "noncanonical_directory", {**self.env, key: str(link)})

    def test_replacement_after_hash(self):
        p = self.d / "OS_PBENCH/same"
        a = M.Inventory()
        a.read(p)
        temp = self.d / "temp"
        put(temp, p.read_bytes())
        os.replace(temp, p)
        with self.assertRaisesRegex(M.Mismatch, "changed_input"):
            a.close()

    def test_pipe_or_empty_file(self):
        p = self.d / "OS_QWEN_PREFILL/base"
        put(p, b"")
        self.reject("OS_QWEN_PREFILL", "file_size")
        p.unlink()
        os.mkfifo(p)
        self.reject("OS_QWEN_PREFILL", "expected_file")


if __name__ == "__main__":
    unittest.main()
