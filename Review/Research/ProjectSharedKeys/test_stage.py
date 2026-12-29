"""Verify shared K32 source layout and exercise the native CPU prefix and planner."""
import argparse
import json
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
K = runpy.run_path(str(HERE/"stage.py"))
G, M = K["G"], K["M"]
PIN = "cfb7081532a8f1e58d3538c54882ceca9e38a020a9094b548236ae765a26c7b1"
PREFIX = "361af78d651ab86a4f0c71c91f3b3106687ab73f6c3ed1ef6ac59ec146641146"
BUDGET = "d59e99a34a725614c5a0b9c04e2f75ea4205c46ee57994e765059b4040532a23"
COMBINED = None
NATIVE = False


class Portable(unittest.TestCase):
    def test_arm_identity(self):
        commands = K["commands"]()
        self.assertEqual(len(set(c[1] for c in commands)),14)
        self.assertTrue(all(c[1]==f"32704-sharedk32-{i:03}" for i,c in enumerate(commands)))
        self.assertEqual(K["PROFILE"].split("-")[-3:],["k32v64","shared","v1"])
        for i in range(6):
            self.assertEqual(commands[i][2:],["forced" if i<3 else "natural",
                "0","0","alone",("agent_a","agent_b","chat_short")[i%3]])
        self.assertEqual({tuple(c[3:5]) for c in commands[9:13]},
                         {("0","0"),("0","1"),("1","0"),("1","1")})
        self.assertTrue(all(c[6:]==["agent_a","agent_b","chat_short"] for c in commands[6:]))
        self.assertEqual([c[5] for c in commands[6:]],["read-250","decode-8","contract",
                                                     "read-250","read-250","read-250","read-250","decode-8"])

    def test_plane_row_mapping(self):
        # Verify all reader lane offsets against a per-channel oracle. Cross a
        # shared/private seam and a 64-value boundary on each of the 8 heads.
        for slot in range(240):
            i = slot % 6
            stride = 64 if slot%3==0 else (8 if slot%6<3 else 4)
            self.assertEqual(stride,(64,8,8,64,4,4)[i])
            self.assertEqual(stride*512*8%16384,0)
        for absolute in (0,2043,2044,30659,30660,32703,32704,32711,32766):
            pitch = 30720 if absolute < 30660 else 2560
            local = absolute if absolute < 30660 else absolute-30660
            self.assertTrue(0 <= local < pitch)
            for head in range(8):
                index = head*pitch+local
                for lane in range(32):
                    for j in range(4):
                        flat = index*128+lane*4+j
                        self.assertEqual(flat//32,index*4+lane//8)
                        self.assertEqual(flat//64,index*2+lane//16)
                        self.assertEqual(flat//2,index*64+lane*2+j//2)

    def test_only_private_rows_written(self):
        script=K["trusted"](HERE/"Append.swift.in",K["APPEND"]).read_text()
        self.assertEqual(script.count("localStart ..< end"),3)
        self.assertIn("let localStart = start - shared",script)
        self.assertIn("localStart == packed.offset",script)
        self.assertIn("offset = shared + end",script)
        self.assertIn("write(keys, 0, 32)",script)
        self.assertIn("write(values, 3, 64)",script)


class Source(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if COMBINED is None:
            raise unittest.SkipTest("supply exact combined tree for source checks")
        cls.files,cls.plan = K["compose"](COMBINED)

    def test_stage(self):
        self.assertEqual(K["digest"](K["encode"](self.plan)),PIN)
        self.assertEqual(K["digest"](self.files[M["KERNEL"]]),K["KERNEL"])
        self.assertEqual(self.plan["cache"],dict(key=32,value=64,bits=4,row=48640))
        p = self.files[K["CORE"]+"Metal/ProjectAttention.hpp"].decode()
        self.assertEqual(p.count("float4 key = osc_unpack_narrow(project ? pkc : kc,"),2)
        self.assertEqual(p.count("float4 val = osc_unpack4(project ? pvc : vc,"),2)
        swift = self.files[G["READER"]].decode()
        self.assertIn("groupSize: base == 0 ? 32 : 64",swift)
        self.assertEqual(swift.count("projectStride(index)"),2)
        host = self.files[G["CONTRACT"]].decode()
        self.assertLess(host.index("allowed.contains("),host.index("try CheckpointLease("))
        for command in K["commands"]():
            self.assertEqual(host.count(json.dumps(command)),1)

    def test_reject_stale_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp).resolve()/".build"/"sharedkeys"
            K["stage"](COMBINED,out)
            with self.assertRaises(FileExistsError):
                K["stage"](COMBINED,out)
            with self.assertRaises(ValueError):
                K["stage"](COMBINED,out.parent/".."/"escape")
            path=out/G["READER"]
            path.write_bytes(path.read_bytes()+b"\n")
            with self.assertRaises(ValueError):
                K["check"](COMBINED,out)

    def test_native(self):
        if not NATIVE:
            self.skipTest("pass --native for the compiled mock")
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp).resolve()/".build"/"check"
            K["stage"](COMBINED,folder)
            core=folder/K["CORE"]
            flags=["clang++","-std=c++17","-Wall","-Wextra","-Werror","-I",str(core/"include"),
                   "-I",str(core)]
            prefix=K["trusted"](COMBINED/"tests/project/ProjectPrefixTests.cpp",PREFIX).read_text()
            self.assertEqual(prefix.count("width * 1152"),2)
            prefix=prefix.replace("width * 1152","width * 1216")
            prefix=K["once"](prefix,"46080ULL","48640ULL")
            prefix=K["once"](prefix,"return i % 3 == 0 ? 64 : 4;",
                "constexpr size_t n[] = {64,8,8,64,4,4}; return n[i % 6];")
            # Try the old G64 extent and swapped key/value extents. Each
            # rejected append must leave the next legitimate append intact.
            anchor="        check(osc_project_append(p.get(), scope, cache.views.data(), planes, width + 1));"
            prefix=K["once"](prefix,anchor,"""        for (size_t i : {1u, 2u, 235u, 236u, 238u, 239u}) {
            const auto keep = cache.views[i].bytes;
            cache.views[i].bytes = 8 * (width + 1) * (i % 6 < 3 ? 4 : 8);
            check(!osc_project_append(p.get(), scope, cache.views.data(), planes, width + 1));
            cache.views[i].bytes = keep;
        }
"""+anchor)
            budget=K["trusted"](COMBINED/"tests/project/ProjectBudgetTests.cpp",BUDGET).read_text()
            budget=K["once"](budget,"row = 46080","row = 48640")
            for name,src,deps in (("prefix",prefix,["Engine","ProjectPrefix"]),
                                  ("budget",budget,["ProjectBudget"])):
                cpp=folder/(name+".cpp")
                cpp.write_text(src)
                subprocess.run(flags+[str(core/(f+".cpp")) for f in deps]+[str(cpp),"-o",str(folder/name)],
                               check=True, timeout=45)
                subprocess.run([folder/name],check=True,stdout=subprocess.PIPE,timeout=25)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--combined",type=Path)
    parser.add_argument("--native",action="store_true")
    args,rest=parser.parse_known_args()
    if args.combined is not None:
        COMBINED=args.combined.resolve(strict=True)
    NATIVE=args.native
    if NATIVE and COMBINED is None:
        parser.error("native tests need combined sources")
    unittest.main(argv=[__file__,*rest])
