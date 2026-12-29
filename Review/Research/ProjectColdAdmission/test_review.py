"""Small CPU checks. The only subprocesses are a C++ compiler and its inert arithmetic test."""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
ENGINE = HERE.parents[1]/"Sources/OscillaEngine"
RESEARCH = HERE.parent
ENVELOPE = RESEARCH/"ProjectMemoryEnvelope"
ROUTES = RESEARCH/"ProjectRouteEvidence"
SKIP_NATIVE = False
R = runpy.run_path(str(HERE/"replay.py"))
T = "f7c07452fafc1d138ecd32107bc61da5b70a9ed6f462f5bc12ad7dda91c51aba"
TABLE = "cac151ce4ba601db5d086241978693413cb6160e944b61d191b6c675847508db"


def native_review(panel):
    for p,pin in {
        ENGINE/"ProjectBudget.cpp":"42c726c7640864665ac12709060c558f2cab381c5113d9056406f6ba34ec6012",
        ENGINE/"include/OscillaProjectBudget.h":"d3eee5bdb9e63656338ff5826c29b918a18f376df59bd9508d074ccc09370b98",
        ENVELOPE/"MemoryEnvelope.cpp":"4f9412534f27cc5005539b400b78de64e282863bb3530c621543dc99d746f546",
        ENVELOPE/"MemoryEnvelope.h":"b1db3c2e9d184b8c75a4e9180bb145b336d65762309a0c8f267baf9975a8320d",
        ROUTES/"Evidence.h":"28520f8f2b04b149c90ed10c53a32b9b552c69bfc36c4483b8e4984db4de11c6",
        HERE/"ColdSlots.h":TABLE,
    }.items():
        R["require"](p.resolve()==p and sha256(p.read_bytes()).hexdigest()==pin,"unrecognized "+p.name)
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        env = dict(os.environ,TMPDIR=tmp,CLANG_MODULE_CACHE_PATH=tmp+"/cache")
        binary = Path(tmp)/"check"
        subprocess.run(["c++","-std=c++17","-Wall","-Wextra","-Werror","-pedantic",
                        "-I",ENGINE/"include","-I",ENVELOPE,"-I",ROUTES,
                        HERE/"test.cpp",HERE/"ColdAdmission.cpp",ENVELOPE/"MemoryEnvelope.cpp",
                        ENGINE/"ProjectBudget.cpp","-o",binary],check=True,cwd=tmp,env=env)
        raw = subprocess.check_output([binary],cwd=tmp,env=env,text=True).splitlines()
    R["require"](len(raw)==17 and raw[-1].startswith("checks "),"missing native returns")
    for line,r in zip(raw[:-1],panel["observations"],strict=True):
        profile, = (v for v in panel["profiles"] if v["build"]==r["build"] and v["n"]==r["n"])
        expected = [r["index"],r["active_bytes"],r["allocated_bytes"],profile["kv_required_bytes"],
                    profile["process_comparison_floor"],profile["host_floor_including_chat_kv"],
                    (12<<30)-profile["example_host_margin_12gib_with_1gib_other"]]
        R["require"](list(map(int,line.split()))==expected,"independent accounting mismatch")
    return int(raw[-1].split()[1])


class Cases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = R["review"]()
        cls.rows = cls.panel["observations"]

    def test_only_timed(self):
        self.assertEqual(self.panel["native_slots_sha256"],TABLE)
        self.assertFalse(self.panel["authorized"])
        self.assertEqual([r["index"] for r in self.rows],[*range(2,10),*range(12,20)])
        self.assertEqual(len(set(r["ticket"] for r in self.rows)),16)
        self.assertEqual(sum(r["samples"] for r in self.rows),401)
        self.assertEqual(sum(r["exact"] for r in self.rows),4)

    def test_mismatched_slot(self):
        for key,value in (("index",3),("ticket","x"),("n",32704),("name","logbook-other"),
                          ("arm","current"),("rss_bytes",1),("sampled_bytes",42)):
            changed = deepcopy(self.rows)
            changed[0][key] = value
            self.assertNotEqual(sha256(R["render"](changed)).hexdigest(),TABLE)

    def test_independent_budget(self):
        expected = [10236822584,10229449760,11488494624,11757569056]
        for m,peak in zip(self.panel["profiles"],expected,strict=True):
            self.assertEqual(m["process_comparison_floor"],peak)
            self.assertEqual(m["kv_required_bytes"],(540 if m["n"]==8192 else 1597.5)*(1<<20))
            self.assertEqual(m["host_floor_including_chat_kv"]-peak,117964800)
            self.assertEqual(m["process_margin_at_most"],(12<<30)-peak-1)
        self.assertEqual(self.panel["profiles"][-1]["example_host_margin_12gib_with_1gib_other"],-64373792)

    def test_native(self):
        if SKIP_NATIVE:
            self.skipTest("Python checks only")
        count = native_review(self.panel)
        print(count, "native assertions, all 16 timed slots")
        self.assertGreaterEqual(count,1000)

    def test_optional_completed_diagnostics(self):
        # Same upstream synthetic fixtures. They can exercise a completed
        # diagnostic branch without any assignment of live authority.
        suite = R["module"]("ProjectTimedState/test_state.py",T)
        with tempfile.TemporaryDirectory(dir=HERE) as temp:
            root = Path(temp)/"suite"
            suite["records"](root)
            pin = suite["PIN"]
            stamp = suite["review"](root,pin)[2]["evidence"]
            report = R["timed_state"](root,pin,stamp)
            self.assertFalse(report["adaptive_authority"])
            self.assertFalse(report["applies_to_ac_binary"])
            self.assertEqual([v["slot"] for v in report["rows"]],[2,3,4,5,16,17,18,19])
            for k,code in ((pin,"b"*64),("b"*64,stamp),(None,stamp)):
                with self.assertRaises(ValueError):
                    R["timed_state"](root,k,code)
            (root/"07.json").write_bytes((root/"06.json").read_bytes())
            with self.assertRaises(ValueError):
                R["timed_state"](root,pin,stamp)
            short = Path(temp)/"incomplete"
            suite["records"](short,count=4)
            with self.assertRaises(ValueError):
                R["timed_state"](short,pin,stamp)


if __name__=="__main__":
    cli = ArgumentParser()
    cli.add_argument("--python-only",action="store_true")
    cli.add_argument("--engine",type=Path,default=ENGINE)
    opts,rest = cli.parse_known_args()
    SKIP_NATIVE = opts.python_only
    ENGINE = opts.engine.absolute()
    unittest.main(argv=[__file__,*rest])
