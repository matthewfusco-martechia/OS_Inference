"""Portable receipt and layout checks. Optional pure source composition with --parent."""
from copy import deepcopy
import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
M = runpy.run_path(str(HERE/"stage.py"))
digest, encode = M["digest"], M["encode"]
STAMP = "c1420dd74bf8052e8847af1667aa04bd3a6ff8ac7a5cf4fe848f24af2d9ff1c3"


def option(name):
    if name in sys.argv:
        i = sys.argv.index(name)
        path = Path(sys.argv[i+1])
        del sys.argv[i:i+2]
        return path


PARENT, COMBINED = option("--parent"), option("--combined")


def sample():
    obj = M["baseline"]()
    obj.update(stage_sha256=STAMP, binary=digest(b"synthetic executable identity"))
    obj["objects"].update({k:digest(k.encode()) for k in M["CHANGED"]})
    return obj


class Portable(unittest.TestCase):
    def test_identity(self):
        s = M["receipt"]()
        self.assertEqual(digest(encode(s)), STAMP)
        self.assertEqual(s["parent"], "888664cc3d97e8681d0f29c0c21ce7994b4ffa1b")
        self.assertEqual(s["jobs"], ["fresh-a","fresh-b","fresh-edited-a","fresh-edited-b","fresh-chat"])
        self.assertEqual(s["size"], 32704)
        self.assertFalse(s["loaded"])
        self.assertEqual(s["switch"], "OS_PROJECT_RESTORE_KEYS")
        self.assertNotIn(s["execution"], (M["K"]["ORIGINAL"], M["K"]["PROFILE"]))
        self.assertEqual(str(M["BIN"]), ".build/project/service")
        self.assertEqual(len(M["baseline"]()["release"]), 20)
        self.assertRaises(ValueError, M["overlay"], {})
        self.assertRaises(ValueError, M["pinned"], M["CAP"], M["SHARED_GENERATOR"])

    def test_receipt_bindings(self):
        obj = sample()
        self.assertEqual(M["validate_build"](obj), obj)
        old = M["baseline"]()
        changes = [
            dict(stage_sha256=M["CAP_STAGE"]), dict(release_rechecked=False),
            dict(binary=old["binary"]), dict(binary=obj["objects"]["Engine.cpp.o"]),
            dict(objects=old["objects"]), dict(release={}), dict(schema=True), dict(extra=1)]
        for patch in changes:
            self.assertRaises(ValueError, M["validate_build"], dict(obj, **patch))
        for group in ("release", "objects"):
            for key in obj[group]:
                bad = deepcopy(obj)
                bad[group][key] = old[group][key] if key in M["CHANGED"] else digest(b"unregistered")
                with self.subTest(group=group, key=key):
                    self.assertRaises(ValueError, M["validate_build"], bad)

    def test_kv_payload_and_reservation(self):
        # K and V codes each store 128 nibbles per head. Each group has a BF16
        # scale and a BF16 affine offset. A final issued prediction owns no row.
        widths = tuple(w for g in (32,64) for w in (128//2, 2*128//g, 2*128//g))
        row = 40 * 8 * sum(widths)
        self.assertEqual(row, M["ROW"])
        self.assertEqual(M["RESERVE"], 124_518_400)
        for n,limit,work,active,pitch,required in (
            (32704,64,0,1_593_786_880,32768,1_718_353_920),
            (2048,256,3,112_017_920,2560,124_518_400)):
            logical = n + limit - 1
            self.assertEqual((logical+1+511)//512*512, pitch)
            self.assertEqual(logical*row, active)
            self.assertEqual(pitch*row + (M["RESERVE"] if work==0 else 0), required)
            self.assertLess(required, 2560 << 20)
            self.assertTrue(all(pitch*8*w % 16384 == 0 for w in widths))
        self.assertNotEqual(2304*8*widths[4] % 16384, 0)
        self.assertNotEqual(row, 40*8*2*(64+4+4))


@unittest.skipUnless(PARENT, "use --parent ../project-admission to render source")
class Source(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = M["F"]["inventory"](PARENT)
        cls.cap = M["C"]["render"](cls.original)
        cls.files = M["overlay"](cls.cap)
        cls.host = cls.files[M["HOST"]].decode()
        cls.reader = cls.files[M["READER"]].decode()

    def test_change_surface(self):
        self.assertEqual(M["tree"](self.cap), M["CAP_TREE"])
        self.assertEqual(M["tree"](self.files), M["SOURCE"])
        self.assertEqual({k for k in self.cap.keys() | self.files.keys() if self.cap.get(k)!=self.files.get(k)},
                         set(M["MATCHED"]) | {M["HOST"],M["READER"],M["CORE"]+"Engine.cpp",
                                               M["CORE"]+"ProjectPrefix.cpp"})
        for key in (M["HOST"], M["BUILD"], M["READER"], *M["MATCHED"]):
            altered = dict(self.cap)
            altered[key] += b"\n"
            self.assertRaises(ValueError, M["overlay"], altered)

    def test_narrow_contract_before_load(self):
        header = self.host.split("let root = URL(")[0]
        self.assertIn("static let actions = "+json.dumps(M["JOBS"]), header)
        for term in ('argv[2] == "32704"', r'argv[4] == "\(n)-service-0\(index)"',
                     'env["OS_PROJECT_RESTORE_KEYS"] == "1"', 'env["OS_PROJECT_RESTORE_SERVICE"] == "1"',
                     'env["OS_PROJECT_RESTORE_FIT"] == nil', 'env["OS_RESEARCH_ARCHIVE"] == nil',
                     'env["OS_RESTORE_TILE"] == nil', 'env["OS_PROJECT_RESTORE_CHUNK_MARKS"] == nil',
                     "getpagesize() == 16384", "env[\"OS_REQUIRE_POWER\"] == \"1\"", "fit = false"):
            self.assertIn(term, header)
        for term in ("FileHandle.standardInput", "runner.restorePrefix", "runner.exportPrefix",
                     "ProjectArchive(", "case 5:", "case 6:", "interrupt: true", "reuse: true"):
            self.assertNotIn(term, self.host)
        for term in ("!reuse, audit, serviceChat == nil", "branches.isEmpty, serviceAdmissions.isEmpty",
                     "limit == 64 && shareable == 30660", "limit == 256 && shareable == 0"):
            self.assertIn(term, self.reader.split("return try generateLocked")[0])

    def test_host_clocks_observer_and_original_inputs(self):
        old = self.cap[M["HOST"]].decode()
        for start,end in (("let root = URL(", "try phases.start("),
                          ("func audit() throws", "let reused ="),
                          ('r["status"] = "served"', "if saving, let folder"),
                          ("let ledger: [Record]", None)):
            block = old[old.index(start):old.index(end) if end else None]
            if start.startswith("let root"):
                block = block.replace("        let key = try folder == nil ? nil : ResearchKey()\n", "")
            if start.startswith("r["):
                block = block.replace("reuse: loaded || saving", "reuse: false")
            self.assertIn(block.rstrip(), self.host)
        self.assertIn(M["C"]["proof"]().decode(), self.host)
        self.assertIn("try phases.start(loaded: false)", self.host)
        self.assertIn("let ticket = Array(a.prefix(2048))", self.host)
        self.assertIn("u.prefixUsed == 0, u.sharedTokens == 0", self.host)
        self.assertIn("let disk = Record()", self.host)
        self.assertEqual(self.host.count("try runner.generate("), 1)

    def test_private_k32_and_short_turn(self):
        self.assertIn(M["K"]["trusted"](M["KEYS"].parent/"Append.swift.in",
                      M["K"]["APPEND"]).read_text().rstrip(), self.reader)
        for term in ("packed.updateQuantized","packed.groupSize","rowLayout[i % 3]"):
            self.assertNotIn(term,self.reader)
        for term in ("write(keys, 0, 32)", "write(values, 3, 64)", "if start == 0 { return (keys, values) }",
                     "groupSize: base == 0 ? 32 : 64", "dense[.ellipsis, start ..< offset, 0...] = live",
                     "let pitch = (rows + 511) / 512 * 512", "let stride = projectStride(index)",
                     "guard tensors.count == 240", "OSC_KV_CHAT", "if spec.width == 0 {",
                     "try ProjectLayer(layer: $0, project: project, shared: shared, capacity: pitch)"):
            self.assertIn(term, self.reader)
        self.assertEqual(self.reader.count("privateCache(capacity:"),2)

    def test_stage_and_tamper(self):
        with TemporaryDirectory(dir=HERE) as root:
            slot = Path(root)/"source"
            self.assertEqual(digest(encode(M["stage"](PARENT,slot))), STAMP)
            self.assertEqual(M["check"](PARENT,slot), M["receipt"]())
            self.assertRaises(ValueError,M["stage"],PARENT,slot)
            for file in (slot/"stage.json", slot/M["BASE"]/M["HOST"], slot/M["READER"],
                         slot/M["CORE"]/"Metal/ProjectAttention.hpp"):
                original = file.read_bytes()
                file.write_bytes(original+b" ")
                self.assertRaises(ValueError,M["check"],PARENT,slot)
                file.write_bytes(original)

    @unittest.skipUnless(COMBINED, "use --combined ../project-combined for independent SharedKeys bytes")
    def test_shared_arithmetic(self):
        prior, proof = M["K"]["compose"](COMBINED)
        self.assertEqual(digest(M["K"]["encode"](proof)), M["SHARED_STAGE"])
        for k in M["MATCHED"]:
            self.assertEqual(self.files[k], prior[k])


if __name__ == "__main__":
    unittest.main()
