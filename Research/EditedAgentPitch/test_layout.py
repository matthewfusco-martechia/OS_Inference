"""Public evidence, negative bounds and native scalar agreement. No Metal or model."""
import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest

DIR = Path(__file__).resolve().parent
E = runpy.run_path(str(DIR / "estimate.py"))
LIMIT = 2560 << 20
STOCK = 16896
TIGHT = 16448


class TestPitch(unittest.TestCase):
    def test_source(self):
        prior,history = E["source"]()
        self.assertFalse(history["k32_restore_observed"])
        self.assertEqual(history["g64_failed_controls"],
                         ["fresh-a","fresh-edited-a","fresh-edited-b"])
        self.assertEqual(prior["G"]["bank"](STOCK), 78375*(1<<20)//100)
        self.assertEqual(prior["G"]["bank"](TIGHT), 765 << 20)
        self.assertEqual(prior["G"]["bank"](TIGHT,basis="payload"), TIGHT*48640)

    def test_require_pinned_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder).resolve()
            first=root/next(iter(E["PINS"]))
            first.parent.mkdir()
            first.write_bytes(b"")
            with self.assertRaisesRegex(ValueError,"source drift"):
                E["source"](root)

    def test_layout(self):
        r=E["report"]()
        self.assertEqual(r["private_prompt"]+63,r["private_active"])
        self.assertEqual(r["private_capacity"]-r["private_active"],33)
        self.assertEqual(r["pages_per_bank"],48960)
        self.assertEqual(r["end_padding_per_bank"],2129920)
        self.assertEqual([x["rounded_bytes"]//16384 for x in r["code_and_metadata"]],
                         [514,65,65,514,33,33])
        self.assertFalse(any([r["authorized"],r["release_qualified"]]))
        self.assertIsNone(r["measured_device_peak"])

    def test_two_agents_and_two_chats(self):
        a,b,c,d=E["report"]()["cases"]
        self.assertEqual([x["room"] for x in (a,b,c,d)],
                         [18350080,-1310720,-1310720,-20971520])
        self.assertEqual(a["components"],dict(mapped=760<<20,a=3075<<18,b=3075<<18,
                         retained=490<<18,reserve=490<<18,other=0))
        self.assertEqual(a["total"],2666004480)
        self.assertEqual(d["total"]-a["total"],150<<18)
        self.assertFalse(E["report"]()["replacement_while_retained"]["within_kv_only"])

    def test_boundary(self):
        bill=E["bounds"]
        a=bill(TIGHT,TIGHT)
        self.assertTrue(bill(TIGHT,TIGHT,cap=a["total"])["within_kv_only"])
        self.assertFalse(bill(TIGHT,TIGHT,cap=a["total"]-1)["within_kv_only"])
        self.assertTrue(bill(TIGHT,TIGHT,other=a["room"])["within_kv_only"])
        self.assertFalse(bill(TIGHT,TIGHT,other=a["room"]+1)["within_kv_only"])

    def test_unsupported(self):
        for v in (-1,True,1.0,None,16415,16416,16640,17000,2**64):
            with self.assertRaises(ValueError):
                E["bounds"](v,TIGHT)
        for k in [dict(other=True),dict(other=-1),dict(other=(1<<64)-1),
                  dict(cap=0),dict(cap=LIMIT+1)]:
            with self.assertRaises(ValueError):
                E["bounds"](TIGHT,TIGHT,**k)

    def test_native_oracle(self):
        # Compile once in a temporary directory. The host-only program exercises
        # descriptor rejection, partial tiles and all bytes in six sample planes.
        with tempfile.TemporaryDirectory() as folder:
            exe=Path(folder)/"verify"
            subprocess.run([os.environ.get("CXX","c++"),"-std=c++17","-O2","-Wall","-Wextra",
                            "-pedantic","-Werror",str(DIR/"verify.cpp"),"-o",str(exe)],
                           check=True,timeout=60)
            data=subprocess.run([str(exe)],check=True,capture_output=True,text=True,timeout=12)
            self.assertEqual(data.stderr,"")
        r=E["report"]()
        wanted=[f'ledger {x["a_pitch"]} {x["b_pitch"]} {x["total"]} {max(0,x["room"])}'
                for x in r["cases"]]
        wanted += [f'plane {i} {x["head_bytes"]} {x["logical_bytes"]} {x["rounded_bytes"]}'
                   for i,x in enumerate(r["code_and_metadata"])]
        self.assertEqual(data.stdout.splitlines(),wanted)


if __name__=="__main__":
    unittest.main()
