"""No compiler, model or device. Check boundary, ledger and bitwise rejection."""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
P=runpy.run_path(str(HERE/"trial.py"))
ap=ArgumentParser(add_help=False)
ap.add_argument("--vendor",type=Path)
opt,rest=ap.parse_known_args()
SAMPLE=dict(metal="a"*64,sme="b"*64)


def artificial(name,w=None):
    x,y=P["suite"]()[name]
    n=len(x)//1536
    left=y if y is not None else bytes(n*2048)
    right=bytearray(left)
    if w is not None:
        right[4*w+3] ^= 128
    return P["trace"](name,left,bytes(right))


class Trial(unittest.TestCase):
    def test_plan(self):
        r=P["plan"](SAMPLE)
        self.assertEqual(r["arms"],("metal","sme"))
        self.assertEqual([j["panels"] for j in r["jobs"]],[3,1,3,2,2,3,3,8,320,1088])
        self.assertEqual(sum(x["panels"] for x in r["jobs"]),1433)
        self.assertFalse(r["dispatch"] or r["ttft"] or r["weights"])
        for m in ({},dict(SAMPLE,sme=SAMPLE["metal"]),dict(SAMPLE,metal="a"*63)):
            with self.assertRaises(ValueError):
                P["plan"](m)

    def test_oracle_even_on_identical_routes(self):
        wrong=bytes(2048*3)
        r=P["trace"]("mapping",wrong,wrong)
        self.assertEqual(P["classify"]([r])["disposition"],"oracle_failure")
        with self.assertRaises(ValueError):
            P["classify"]([r,artificial("layout")])

    def test_first_signed_zero_and_incomplete(self):
        good=[artificial(k) for k in ("mapping","layout","carry")]
        bad=artificial("cancel_a",512+63)
        r=P["classify"](good+[bad])
        self.assertEqual(r["disposition"],"arithmetic_mismatch")
        self.assertEqual(r["checked"][-1]["first"],dict(panel=1,k=32,row=1,column=31,
            words_different=1,bits=dict(metal="00000000",sme="80000000")))
        self.assertEqual(r["pending"][0],"cancel_b")
        for rows in ([],good,good[::-1],good+[bad,artificial("cancel_b")]):
            with self.assertRaises(ValueError):
                P["classify"](rows)

    def test_untrusted_witness(self):
        bad=artificial("cancel_a",0)
        for kind in ("index","bits","none","missing","extra","name"):
            r=deepcopy(bad)
            if kind=="index": r["sample"]["index"]=False
            if kind=="bits": r["sample"]["metal"]=r["sample"]["sme"]
            if kind=="none": r["sample"]=None
            if kind=="missing": r["sme"].pop()
            if kind=="extra": r["credit"]=True
            if kind=="name": r["name"]="cancel_b"
            with self.assertRaises(ValueError):
                P["compare"](r,"cancel_a")

    def test_finite_words(self):
        for raw in (bytes(2047),bytes(2049),bytes.fromhex("0000807f")*512,bytes.fromhex("ffffffff")*512):
            with self.assertRaises(ValueError):
                P["output"](raw,1)

    def test_no_return_means_incomplete(self):
        fail=dict(name="mapping",arm="sme",problem="exit",code=-4)
        self.assertEqual(P["classify"]([],fail)["disposition"],"interrupted")
        for key,val in (("name","carry"),("code",0),("code",True),("arm","cpu"),("problem","timeout")):
            with self.assertRaises(ValueError):
                P["classify"]([],dict(fail,**{key:val}))

    def test_all_jobs_still_no_credit(self):
        r=P["classify"]([artificial(k) for k in P["suite"]()])
        self.assertEqual(r["words_per_arm"],733696)
        self.assertEqual(r["pending"],[])
        self.assertTrue(r["all_cases"])
        self.assertFalse(r["timing_eligible"] or r["release"] or r["dispatch"] or r["reader_eligible"])

    def test_sealed_replay(self):
        with TemporaryDirectory() as raw:
            box=Path(raw).resolve()
            plan=P["enc"](P["plan"](SAMPLE))
            pin=sha256(plan).hexdigest()
            (box/"plan.json").write_bytes(plan)
            (box/"started.json").write_bytes(P["enc"](dict(pin=pin)))
            end=dict(pin=pin,attempts=1,failed=None,verdict="oracle_failure",
                     clock=dict(start="AC Power",finish="AC Power",swapouts=0,duration_ns=1))
            (box/"terminal.json").write_bytes(P["enc"](end))
            (box/"00.json").write_bytes(P["enc"](artificial("mapping",1)))
            result=P["replay"](box,pin)
            self.assertEqual(P["replay"](box,pin,result["evidence"]),result)
            with self.assertRaises(ValueError):
                P["replay"](box,pin,pin)
            (box/"01.json").write_bytes(P["enc"](artificial("layout")))
            with self.assertRaises(ValueError):
                P["replay"](box,pin,result["evidence"])

    def test_process_stamp(self):
        x,y=P["suite"]()["mapping"]
        for arm,msg in (("metal",b""),("sme",b"SME_PARITY 1 3 64 0 0\n")):
            with patch("subprocess.run") as f:
                f.return_value.returncode=0
                f.return_value.stdout=y
                f.return_value.stderr=msg
                self.assertEqual(P["run_once"](HERE,arm,x),(y,None))
                f.return_value.stderr=b"changed"
                with TemporaryDirectory() as root:
                    self.assertEqual(P["run_once"](Path(root),arm,x)[1]["problem"],"stderr")

    @unittest.skipUnless(opt.vendor,"supply --vendor to check local source assembly")
    def test_local_source(self):
        with TemporaryDirectory() as root:
            where=Path(root).resolve()/"stage"
            P["stage"](where,opt.vendor)
            self.assertEqual(sha256((where/"registered.metal").read_bytes()).hexdigest(),P["GEN"])
            self.assertEqual({p.name for p in where.iterdir()},
                             {"registered.metal","capture.mm","sme.cpp","build.sh"})


if __name__=="__main__":
    unittest.main(argv=["test_trial.py",*rest])
