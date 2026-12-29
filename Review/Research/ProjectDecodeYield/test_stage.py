"""A mock of the exact generated C++ session. Does not invoke Metal."""
import argparse
from hashlib import sha256
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
S=runpy.run_path(str(HERE/"stage.py"))
Y=runpy.run_path(str(HERE/"study.py"))["YieldStudy"]
args,remaining=argparse.ArgumentParser(add_help=False),None
args.add_argument("--base",type=Path)
args.add_argument("--native",action="store_true")
opt,remaining=args.parse_known_args()


class Portable(unittest.TestCase):
    def test_anchors(self):
        self.assertEqual(S["BASE"],"0d5d6f2355884f63a13aa3f326a31e6dc7af2ac7ff0477a4e30b4baa3891c440")
        self.assertEqual(Y.files()["stage"],sha256((HERE/"stage.py").read_bytes()).hexdigest())
        self.assertEqual(Y.revision,S["V"]["Veto"].revision)
        with tempfile.TemporaryDirectory() as t:
            with self.assertRaises((ValueError,FileNotFoundError)):
                S["generate"](Path(t))


@unittest.skipIf(opt.base is None,"supply isolated precommit source for native checks")
class Native(unittest.TestCase):
    def test_inventory(self):
        base,after=S["inventory"](opt.base),S["generate"](opt.base)
        self.assertEqual(S["digest"](after),Y.source)
        self.assertEqual([Path(k).name for k in after if after[k]!=base[k]],
                         ["InteractiveProducer.swift","VetoControl.swift","WarmControl.swift","WarmRing.h",
                          "BeforeCommit.hpp","MetalBackend.mm"])
        source=after["Sources/OscillaEngine/Metal/MetalBackend.mm"].decode()
        self.assertEqual(source.count(S["METAL"].rstrip()),1)
        self.assertLess(source.index("dispatch(append4,"),source.index("check->boundary("))
        self.assertLess(source.index("check->boundary("),source.index("dispatch(argmax,"))
        self.assertEqual(base["Sources/OscillaEngine/DynamicDecode.hpp"],
                         after["Sources/OscillaEngine/DynamicDecode.hpp"])

    def test_source_drift(self):
        with tempfile.TemporaryDirectory() as t:
            tree=Path(t)/"out"
            self.assertEqual(S["stage"](opt.base,tree),Y.source)
            self.assertEqual(S["stage"](opt.base,tree,True),Y.source)
            self.assertRaises(FileExistsError,S["stage"],opt.base,tree)
            (tree/"Research/ProjectSession/WarmRing.h").write_text("changed")
            self.assertRaises(ValueError,S["stage"],opt.base,tree,True)

    @unittest.skipUnless(opt.native,"pass --native to compile the model-free C++ tests")
    def test_native(self):
        with tempfile.TemporaryDirectory() as t:
            tree=Path(t)/"out"
            S["stage"](opt.base,tree)
            binary=Path(t)/"exercise"
            subprocess.run(["clang++","-std=c++17","-Wall","-Wextra","-Werror",
                            "-DOS_PROJECT_DYNAMIC","-DOS_PROJECT_WARM","-DOS_PROJECT_VETO",
                            "-I"+str(tree/"Research/ProjectSession"),"-I"+str(tree/"Sources/OscillaEngine"),
                            str(HERE/"YieldTests.cpp"),"-o",str(binary)],check=True)
            subprocess.run([binary],check=True)


if __name__=="__main__":
    unittest.main(argv=[sys.argv[0],*remaining])
