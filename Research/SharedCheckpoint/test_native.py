"""Composition and scope checks. The separate C++ mock requires an isolated build."""
from hashlib import sha256
from pathlib import Path
import re
import runpy
import unittest

HERE = Path(__file__).resolve().parent
root = HERE.parents[1]
native = runpy.run_path(str(HERE / "native.py"))
raw = native["inputs"](root)
files = native["stage"](raw)
engine = files["Engine.cpp"].decode()
metal = files["Metal/MetalBackend.mm"].decode()
swift = runpy.run_path(str(HERE / "stage.py"))
entry = swift["stage"](swift["inputs"](root))["ProjectReader.swift"].decode()


class TestNative(unittest.TestCase):
    def test_bound(self):
        self.assertEqual({n: sha256(data).hexdigest() for n, data in files.items()}, {
            "Engine.cpp": "b4cd125f4effc0a0b1884aa94c8531c75dc9703f1602feba511ada726a109811",
            "Backend.hpp": "fe3c221f55232bbb930886215037068911e0386df88571d29307b373b7493a79",
            "Metal/MetalBackend.mm": "a0154ef8365829be2cf23951de1313e5a668498009b6d9967b1436ff3b926262",
            "include/OscillaEngine.h": "64de2b54dff0508870d47e7cbd2b12ced5227b3cdb0b02bfe331e70ef8b22825"})
        self.assertTrue(all(b.startswith(native["GUARD"].encode()) for b in files.values()))
        for name in raw:
            with self.subTest(name=name), self.assertRaises(ValueError):
                native["stage"]({**raw, name: raw[name]+b" "})
        with self.assertRaises(ValueError):
            native["stage"]({**raw, "extra": b""})

    def test_ownership(self):
        self.assertIn("PROT_READ, MAP_SHARED", engine)
        self.assertEqual(engine.count("readCheckpoint("), 1)
        self.assertEqual(engine.count("makeMetal("), 1)
        self.assertLess(engine.index("shared_ptr<const Checkpoint> storage"), engine.index("unique_ptr<Backend> gpu"))
        self.assertLess(engine.index("issued.exchange(true)"), engine.index("->newSession("))
        for s in ("!m->peer", "m->projectPrepared && m->yarnSet", "parent->source == peer->source",
                  "parent->storage == peer->storage", "peer->gpu->independentOf", "m->prefix.empty()"):
            self.assertIn(s, engine)

    def test_scratch(self):
        buffers = set()
        for line in re.findall(r"^    Buffer ([a-zA-Z0-9_, ]+);$", metal, re.M):
            buffers.update(line.split(", "))
        names = metal.split("std::vector<Buffer> workspace() const", 1)[1]
        names = names.split("return {", 1)[1].split("}", 1)[0]
        parts = [s.strip() for s in names.split(",")]
        self.assertEqual(buffers, set(parts) | {"frequencies"})
        self.assertEqual(len(parts), 24)
        self.assertEqual(len(set(parts)), 24)
        for check in ("!disjoint(instance->frequencies)", "!disjoint(buffer)",
                      "start < range.second && range.first < end", "b.contents != f->address",
                      "b != parent->files[i]", "queue == parent->queue", "!idle() || !parent->idle()",
                      "files = parent->files", "queue = [device newCommandQueue]"):
            self.assertIn(check, metal)

    def test_scoped_reads(self):
        for role, owner in (("agent_b", "orchard"), ("baseline", "orchard"), ("chat_short", "willow")):
            caller, folder, lease, pin = ("manifest", "root", "lease", "modelBytes")
            if owner == "willow":
                caller, folder, lease, pin = ("guest.manifest", "guest.root", "guest.lease", "guest.model")
            read = f'{caller}.input({folder}, 8192, "{role}")'
            proof = f'accessRecord({lease}, "{owner}", {pin})'
            self.assertEqual(entry.count(read), 1)
            before = entry[:entry.index(read)].splitlines()
            self.assertTrue(before[-2].endswith("= try " + proof))
            self.assertTrue(before[-1].strip().startswith("let ("))
        self.assertEqual(entry.count(".input("), 3)
        self.assertIn('result["access"] = ["agent_b": agentAccess, "baseline": donorAccess, "chat_short": chatAccess]', entry)


if __name__ == "__main__":
    unittest.main()
