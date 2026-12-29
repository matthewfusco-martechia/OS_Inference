"""Source and recipe tests. No compiler, native execution, model, or hardware."""
from copy import deepcopy
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
M = runpy.run_path(str(HERE/"stage.py"))
S = M["S"]
digest,encode = M["digest"],M["encode"]
STAMP = "2ced01d02605878e36f0fef0b5f0be12411ee856f4b6ed0cb1e21b090b8b67d8"
HOST_SHA = "793a8da2af911051c85facdff98a71f4db9d5733ef6c49164c4b45dad53b9166"
BASE = None
if "--parent" in sys.argv:
    j = sys.argv.index("--parent")
    BASE = Path(sys.argv[j+1])
    del sys.argv[j:j+2]


def synthetic_build():
    return dict(schema=1,stage_sha256=STAMP,binary=digest(b"synthetic"),release_rechecked=True,
        objects={k:digest(k.encode()) for k in M["R"]["OBJECTS"]},
        release={k:digest(k.encode()) for k in M["R"]["RELEASE"]})


class Public(unittest.TestCase):
    def test_pins(self):
        self.assertEqual(digest(encode(S["receipt"]())), M["SERVICE_STAGE"])
        self.assertEqual(digest(encode(M["receipt"]())), STAMP)
        self.assertEqual(M["receipt"]()["parent"], "888664cc3d97e8681d0f29c0c21ce7994b4ffa1b")
        self.assertEqual(M["receipt"]()["loaded_cache_limit_bytes"],201326592)
        self.assertEqual(M["BIN"], S["BIN"])

    def test_receipt_refuses_serial_or_incomplete_build(self):
        good = synthetic_build()
        self.assertEqual(M["validate_build"](good),good)
        for changes in (dict(stage_sha256=M["SERVICE_STAGE"]),dict(release_rechecked=False),
                        dict(binary="0"*64),dict(objects={}),dict(release={}),dict(extra=1)):
            with self.assertRaises(ValueError):
                M["validate_build"](dict(good,**changes))

    def test_append_and_fields(self):
        swift = M["proof"]().decode()
        for text in ("fd >= 3","O_APPEND != 0","O_ACCMODE == O_RDWR","info.st_uid == geteuid()",
                     "info.st_nlink == 0","info.st_mode == 0o100600","info.st_size == offset",
                     "other.st_dev != info.st_dev || other.st_ino != info.st_ino",
                     "file.st_dev == device, file.st_ino == inode","size == data.count"):
            self.assertIn(text,swift)
        mark = swift.split("func mark(_ phase: Int) throws {")[1]
        self.assertEqual(mark.count("try verifyDescriptor()"),2)
        self.assertEqual(mark.count("Darwin.write("),1)
        self.assertIn(r'let line = "\(phase) \(tick) \(active) \(cached) \(peak) \(limit) \(usage.ru_maxrss)\n"',mark)
        self.assertIn("getrusage(RUSAGE_SELF, &usage) == 0",mark)
        self.assertNotIn("FileHandle",swift)
        self.assertNotIn("Memory.clearCache",swift)

    def test_cap_scope_and_immutable_parent(self):
        swift = M["proof"]().decode()
        start = swift.split("func start(loaded: Bool) throws {")[1].split("func restore()")[0]
        parts = ("initial = Memory.cacheLimit","try mark(0)","if loaded {",
                 "expected = min(initial, 192 << 20)","if expected != initial",
                 "changed = true","Memory.cacheLimit = expected","try mark(1)")
        self.assertEqual(sorted(parts,key=start.index),list(parts))
        self.assertEqual(swift.count("Memory.cacheLimit = "),2)
        self.assertIn("try mark(12)\n        restore()\n        try mark(13)",swift)
        self.assertIn("Memory.cacheLimit = initial",swift)
        with self.assertRaises(ValueError):
            M["overlay"]({})
        with self.assertRaises(ValueError):
            M["render"]({})


@unittest.skipIf(BASE is None,"add --parent PATH to test exact native source rendering")
class Source(unittest.TestCase):
    def setUp(self):
        self.original = M["F"]["inventory"](BASE)

    def test_host_only_and_fail_closed(self):
        parent = S["render"](self.original)
        copy = deepcopy(parent)
        result = M["overlay"](parent)
        self.assertEqual(parent,copy)
        self.assertEqual(M["tree"](result),M["SOURCE"])
        key = M["HOST"]
        self.assertEqual({k for k in parent.keys() | result.keys() if parent.get(k)!=result.get(k)},{key})
        self.assertEqual(digest(result[key]),HOST_SHA)
        for filename in (key,M["BUILD"],M["F"]["READER"]):
            with self.assertRaises(ValueError):
                M["overlay"](dict(parent,**{filename:parent[filename]+b"\n"}))

    def test_record_and_milestones(self):
        old = S["render"](self.original)[M["HOST"]].decode()
        new = M["render"](self.original)[M["HOST"]].decode()
        # Original result keys, calls, gates and argument configurations remain unchanged.
        payload = old.split("try record(")[-1].split(")\n    }")[0]
        self.assertIn("return "+payload,new)
        for item in ("static let actions","let edit =","let loaded =","switch index {"):
            self.assertEqual(old.split(item)[1].split("\n")[0],new.split(item)[1].split("\n")[0])
        self.assertEqual(old.split("switch index {")[1].split("try record(")[0],
                         new.split("switch index {")[1].split('return ["schema"')[0])
        hooks = ("defer { phases.restore() }","try await launch(boot, phases)",
                 "try phases.finish()","try record(payload)","let runner = try await ProjectReader(",
                 "try phases.start(loaded: loaded)","try phases.mark(2)","try runner.restorePrefix(",
                 "if loaded { try phases.mark(3) }","phases.observe(5)","guard !phases.failed",
                 "return ProjectChat(","replied = now(); phases.observe(6)",
                 "let before = refusal && slot == 0 ? 10 : [4,8,5][slot]",
                 "let after = before == 4 ? 7 : before + 1","try phases.mark(before)",
                 "u = try runner.generate(","cancelled: { phases.failed }",
                 "catch ProjectAccessError.deferForMemory where refusal","try phases.mark(after)")
        self.assertEqual(sorted(hooks,key=new.index),list(hooks))
        self.assertEqual(new.count("try phases.mark(after)"),2)
        for key in ("try runner.generate(","runner.auditBranch(","runner.exportPrefix(",
                    "lease.requireActive(","lease.authorize(","try check("):
            self.assertEqual(old.count(key),new.count(key))

    def test_source_and_build_reinspection(self):
        with TemporaryDirectory(dir=HERE) as d:
            root = Path(d)/"source"
            M["stage"](BASE,root)
            prior = root/M["BASE"]
            self.assertEqual(digest(encode(S["check"](BASE,prior))),M["SERVICE_STAGE"])
            self.assertEqual(digest(encode(M["check"](BASE,root))),STAMP)
            with self.assertRaises(ValueError):
                M["stage"](BASE,root)
            for p in (root/M["HOST"],prior/M["HOST"],root/"stage.json",prior/"stage.json"):
                old = p.read_bytes()
                p.write_bytes(old+b" ")
                with self.assertRaises(ValueError):
                    M["check"](BASE,root)
                p.write_bytes(old)
            slot = root/M["BIN"]
            slot.mkdir(parents=True)
            fake = synthetic_build()
            for name in fake["objects"]:
                (slot/name).write_bytes(name.encode())
            (slot/"project-probe").write_bytes(b"synthetic")
            (root/"build-inputs.json").write_bytes(encode(fake))
            release = {k:fake[k] for k in ("stage_sha256","release")}
            (slot/"release-before.json").write_bytes(encode(release))
            self.assertEqual(M["build_receipt"](BASE,root),fake)
            for p in (slot/"project-probe",slot/"release-before.json",slot/"Engine.cpp.o",
                      root/"build-inputs.json"):
                old = p.read_bytes()
                p.write_bytes(old+b"_")
                with self.assertRaises(ValueError):
                    M["build_receipt"](BASE,root)
                p.write_bytes(old)


if __name__=="__main__":
    unittest.main()
