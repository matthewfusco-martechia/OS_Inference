"""Synthetic receipt checks. Never open a GPU or model."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import runpy
import unittest

R=runpy.run_path(str(Path(__file__).resolve().with_name("probe.py")))
sha,dump,verify,expected=[R[k] for k in ("sha","dump","verify","expected")]


def cases():
    _,_,host=R["F"].archives()
    frozen=R["plan"](host,{k:dict(exe=c*64,source=R["INPUTS"][k]) for k,c in zip(R["LAYOUTS"],"ab")})
    stamp=sha(dump(frozen))
    def boundary(n):
        return dict(power="AC Power",monotonic_ns=n,unix_ns=100+n,swapouts_pages=4)
    rows=[dict(layout=k,binary=frozen["built"][k]["exe"],pin=stamp,lines=expected(k),
               start=boundary(2*i+1),end=boundary(2*i+2),power_checks=2) for i,k in enumerate(R["LAYOUTS"])]
    return frozen,stamp,host,rows


class Check(unittest.TestCase):
    def test_geometry_and_credit(self):
        frozen,stamp,host,rows=cases()
        out=verify(frozen,stamp,host,rows)
        self.assertEqual((out["successful_unmaps"],out["checked_bytes_per_api"]),(4,96993280))
        self.assertEqual((out["mlx_finalizers"],out["metal_finalizers"]),(960,960))
        self.assertEqual(out["grant_bytes"],0)
        self.assertFalse(out["live_authority"] or out["release_qualified"] or out["timing_eligible"])
        for layout in R["LAYOUTS"]:
            steps=expected(layout)
            self.assertEqual(len(steps),13)
            self.assertEqual(steps.count("record 3 1 0 240 0 240 1 1 0"),2)
            self.assertTrue(steps[2].startswith("record 1 1 0 240 240 0"))
            self.assertTrue(steps[9].startswith("record 1 0 240 0 0 240"))

    def test_no_credit_if_an_event_changes(self):
        frozen,stamp,host,good=cases()
        for i in range(2):
            for j in range(13):
                rows=deepcopy(good)
                rows[i]["lines"][j]+=" 1"
                with self.subTest(i=i,j=j),self.assertRaises(ValueError):
                    verify(frozen,stamp,host,rows)
        for invalid in (good[:1],good+good,list(reversed(good))):
            with self.assertRaises(ValueError):
                verify(frozen,stamp,host,invalid)

    def test_no_substitution(self):
        frozen,stamp,host,good=cases()
        for change in ({"pin":"c"*64},{"power_checks":1},{"binary":good[0]["binary"]},
                       {"layout":"g64"},{"extra":True}):
            rows=deepcopy(good)
            rows[1].update(change)
            with self.assertRaises(ValueError):
                verify(frozen,stamp,host,rows)
        for k,v in (("unix_ns",2),("swapouts_pages",5),("monotonic_ns",40_000_000_000),("power","Battery Power")):
            rows=deepcopy(good)
            rows[1]["end"][k]=v
            with self.assertRaises(ValueError):
                verify(frozen,stamp,host,rows)
        for k in ("model","live_authority"):
            with self.assertRaises(ValueError):
                f=dict(frozen,**{k:True})
                verify(f,sha(dump(f)),host,good)

    def test_pinned_folder(self):
        frozen,stamp,host,rows=cases()
        with TemporaryDirectory() as tmp:
            d=Path(tmp).resolve()
            seal=sha(dump(rows))
            (d/"plan.json").write_bytes(dump(frozen))
            (d/"steps.json").write_bytes(dump(rows))
            (d/"seal.sha256").write_text(seal+"\n")
            replay=R["replay"]
            self.assertEqual(replay(d,stamp,seal)["evidence_sha256"],seal)
            for a,b in [(stamp,"c"*64),("d"*64,seal)]:
                with self.assertRaises(ValueError):
                    replay(d,a,b)
            (d/"steps.json").write_bytes(dump(rows)+b"\n")
            with self.assertRaises(ValueError):
                replay(d,stamp,seal)


if __name__=="__main__":
    unittest.main()
