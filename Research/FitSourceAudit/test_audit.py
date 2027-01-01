"""No original Git store, private files, models or binaries required."""
import hashlib
import json
from pathlib import Path
import runpy
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent
A = runpy.run_path(str(ROOT / "audit.py"))


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.witness, cls.host = A["readers"]()
        cls.observed = json.loads((ROOT / "observed.json").read_bytes())

    def test_published_inventory(self):
        doc = A["classes"](ROOT.parents[1] / "Review", A["sources"](self.witness))
        self.assertEqual({k: len(v) for k, v in doc.items()}, self.observed["mirror"])
        self.assertEqual([Path(x).name for x in doc["missing"]], ["Command.swift"])
        self.assertEqual({Path(x).name for x in doc["different"]},
                         {"Backend.hpp", "Engine.cpp", "MetalBackend.mm", "OscillaEngine.h"})

    def test_no_revision_substitution(self):
        with self.assertRaises(ValueError):
            A["sources"](dict(self.witness, STOCK="0"*40))
        with self.assertRaises(ValueError):
            A["sources"](dict(self.witness, G=dict(inputs=lambda: {str(i):"0"*64 for i in range(11)})))

    def test_contract(self):
        doc = self.observed
        self.assertIs(doc["launch_allowed"], False)
        for key in ("prompts_read", "forced_observations", "natural_observations"):
            self.assertEqual(doc[key], 0)
        self.assertEqual((doc["stock"], doc["generated"]), (11, 12))
        self.assertEqual((doc["objects"], doc["release_files"], doc["tokenizer_files"]), (20, 77, 26))
        frozen = json.loads((ROOT.parent / "FitTransferRetry/preflight.json").read_bytes())
        for name in ("output", "stage"):
            self.assertEqual(doc[name], frozen[name])
            self.assertEqual(doc[name], self.witness["G"]["MAP" if name == "output" else "STAGE"])
        self.assertEqual((doc["kit"], doc["package"], doc["revision"]),
                         (self.host["RELEASE"], A["PACKAGE"], A["PINNED"]))

    def test_drift_with_recomputed_manifest(self):
        fake = {str(i): bytes([i]) for i in range(12)}
        meta = {"output": {k:hashlib.sha256(v).hexdigest() for k, v in fake.items()}}
        with self.assertRaisesRegex(ValueError, "generated map"):
            A["assembly"](self.witness, fake, meta)
        with self.assertRaisesRegex(ValueError, "generated files"):
            A["assembly"](self.witness, dict(fake, extra=b""), meta)

    def test_links(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp).resolve()
            f = d / "tokenizers"
            f.mkdir()
            (f / "alias").symlink_to(d)
            with self.assertRaisesRegex(ValueError, "alias"):
                A["package"](f)
            with self.assertRaisesRegex(ValueError, "unsafe"):
                A["classes"](f, {"alias":"1"*64})

    def test_wrong_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp).resolve() / "tokenizers"
            folder.mkdir()
            for i in range(26):
                (folder / str(i)).write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError, "package drift"):
                A["package"](folder)

    def test_wrong_release(self):
        paths = {str(i): i for i in range(77)}
        host = dict(self.host, dependency_paths=lambda _: paths,
                    inventory=lambda _: {"role":"other"})
        with self.assertRaises(ValueError):
            A["release"](host, None)
        with self.assertRaisesRegex(ValueError, "dependency counts"):
            A["release"](dict(host, OBJECTS={}), None)


if __name__ == "__main__":
    unittest.main()
