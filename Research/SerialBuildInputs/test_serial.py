"""No real build, model or device required. Uses temporary, synthetic file trees."""
from pathlib import Path
import os
import runpy
import struct
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
S=runpy.run_path(str(HERE/"serial.py"))
ROOT=S["ROOT"]
Mismatch=S["B"]["Mismatch"]
Inventory=S["Inventory"]


class Check(unittest.TestCase):
    def setUp(self):
        temp=tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root=Path(temp.name).resolve()
        self.xc=self.root/"test"
        self.lib=self.xc/S["PRODUCTS"]
        self.lib.mkdir(parents=True)
        self.one=self.root/"a"
        self.two=self.root/"b"
        self.one.mkdir()
        self.two.mkdir()

    def mock_files(self):
        for n in S["NATIVE"]:
            for folder in (self.one,self.two):
                (folder/n).write_bytes(self.example(1)+n.encode())
        (self.one/"headers").mkdir()
        (self.one/"headers/module.modulemap").write_bytes(S["module_map"](ROOT,self.xc))
        # Use synthetic bytes in the output checks so older branch sources cannot pass as the integrated build.
        (self.one/"PromptReader.swift").write_bytes(b"uncompiled test")
        (self.one/"project-probe").write_bytes(self.example(2))
        (self.one/"project-probe").chmod(0o700)
        for bundle in S["RESOURCES"]:
            (self.lib/bundle).mkdir()
            (self.one/bundle).symlink_to(self.lib/bundle)
        ctx=S["outputs"].__globals__
        prior=ctx["SWIFT"]
        ctx["SWIFT"]=S["sha256"](b"uncompiled test").hexdigest()
        self.addCleanup(ctx.__setitem__,"SWIFT",prior)

    def example(self,kind):
        return struct.pack("<8I",0xfeedfacf,0x0100000c,0,kind,1,8,0,0)+b"\0"*8

    def outputs(self):
        return S["outputs"](ROOT,self.xc,self.one,self.two)

    def test_anchors(self):
        a=Inventory()
        r=S["B"]["anchors"](a,ROOT/"Review")
        a.close()
        pins=S["PINNED_ARTIFACTS"]
        self.assertEqual(S["fingerprint"](r["OS_PROJECT_OBJECTS"]), pins["objects"]["sha256"])
        self.assertNotEqual(S["fingerprint"](r["OS_ORDER_OBJECTS"]), pins["objects"]["sha256"])
        self.assertEqual(sum(v["count"] for v in pins.values()),111)

    def test_source_role(self):
        a=Inventory()
        recipe=a.read(ROOT/"scripts/project/build.sh")
        if recipe==S["RECIPE"]:
            self.assertEqual(len(S["sources"](a,ROOT)),12)
        else:
            with self.assertRaises(Mismatch):
                S["sources"](a,ROOT)
        a.close()

    def test_extra_source(self):
        path=self.root/S["CORE"]
        path.mkdir(parents=True)
        (path/"bad.cpp").write_bytes(b"unexpected")
        with self.assertRaisesRegex(Mismatch,"compile_set"):
            S["sources"](Inventory(),self.root)

    def test_hash_tree(self):
        (self.one/"file").write_bytes(b"same")
        sig=S["group"](Inventory(),self.root,[Path("a")])
        (self.one/"file").rename(self.one/"other")
        self.assertNotEqual(sig,S["group"](Inventory(),self.root,[Path("a")]))
        (self.one/"redirect").symlink_to(self.two)
        with self.assertRaises(Mismatch):
            S["group"](Inventory(),self.root,[Path("a")])

    def test_observed_file_change(self):
        a=Inventory()
        f=self.one/"observed"
        f.write_bytes(b"one")
        S["group"](a,self.root,[Path("a")])
        f.write_bytes(b"two changed")
        with self.assertRaises(Mismatch):
            a.close()

    def test_output(self):
        self.mock_files()
        result=self.outputs()
        self.assertEqual(len(result["native_objects"]),6)
        self.assertEqual(result["repeated"],6)
        self.assertFalse(result["can_launch"])
        self.assertNotIn(str(self.root),str(result))

    def test_independent_recompile(self):
        self.mock_files()
        (self.two/S["NATIVE"][0]).write_bytes(self.example(1)+b"changed")
        with self.assertRaisesRegex(Mismatch,"repeat_drift"):
            self.outputs()

    def test_no_alias(self):
        self.mock_files()
        leaf=S["NATIVE"][0]
        other=self.two/leaf
        other.unlink()
        os.link(self.one/leaf,other)
        with self.assertRaises(Mismatch):
            self.outputs()

    def test_no_substituted_swift(self):
        self.mock_files()
        (self.one/"PromptReader.swift").write_bytes(b"replaced")
        with self.assertRaisesRegex(Mismatch,"digest_mismatch"):
            self.outputs()

    def test_header_identity(self):
        self.mock_files()
        (self.one/"headers/module.modulemap").write_bytes(S["module_map"](ROOT,self.two))
        with self.assertRaisesRegex(Mismatch,"digest_mismatch"):
            self.outputs()

    def test_stale_outputs(self):
        self.mock_files()
        (self.one/"extra.o").write_bytes(b"bad")
        with self.assertRaisesRegex(Mismatch,"output_set"):
            self.outputs()

    def test_bundle_target(self):
        self.mock_files()
        name=S["RESOURCES"][0]
        (self.one/name).unlink()
        (self.one/name).symlink_to(self.two)
        with self.assertRaisesRegex(Mismatch,"wrong_bundle"):
            self.outputs()

    def test_mach_header(self):
        for kind in (1,2):
            f=self.one/"mock"
            f.write_bytes(self.example(kind))
            f.chmod(0o700)
            S["macho"](Inventory(),f,kind)
            as_other=3-kind
            with self.assertRaisesRegex(Mismatch,"mach_o_type"):
                S["macho"](Inventory(),f,as_other)
            f.write_bytes(self.example(kind)[:32])
            with self.assertRaisesRegex(Mismatch,"mach_o_type"):
                S["macho"](Inventory(),f,kind)
            f.write_bytes(b"bad")
            with self.assertRaisesRegex(Mismatch,"not_mach_o"):
                S["macho"](Inventory(),f,kind)


if __name__=="__main__":
    unittest.main()
