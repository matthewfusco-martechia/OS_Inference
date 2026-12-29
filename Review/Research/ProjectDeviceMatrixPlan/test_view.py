"""Only synthetic receipts. No new capture, execution or import from a model."""
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
F = runpy.run_path(str(HERE/"test_probe.py"))
view = runpy.run_path(str(HERE/"view.py"))["replay"]
P = F["P"]


class Views(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=HERE)
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.folder = self.out/"records"
        self.folder.mkdir()
        plan = P["encode"](P["layout"]("2"*64))
        self.pin = P["digest"](plan)
        (self.folder/"plan.json").write_bytes(plan)

    def use(self,data,partial=False):
        raw,clock,_ = F["records"](data,self.pin)
        (self.folder/"samples.jsonl").write_bytes(raw)
        if not partial:
            (self.folder/"clock.json").write_bytes(P["encode"](clock))
        hashes = {p.name:P["digest"](p.read_bytes()) for p in self.folder.iterdir()}
        return self.out,self.pin,P["digest"](P["encode"](hashes))

    def test_direction_and_denominator(self):
        report = view(*self.use(F["rows"](600)))
        self.assertEqual(report["disposition"],"review_only")
        self.assertFalse(report["ttft_measured"] or report["reader_test_authorized"])
        for n,r in report["lengths"].items():
            t=r["useful_bundle_tops"]
            self.assertAlmostEqual(t["control"]/t["candidate"],.94)
            ops = 2*5120*64512*(int(n)-1)
            self.assertAlmostEqual(t["control"],ops/(10**10*(4 if n=="8192" else 16)))
            for case in r["conditional_sensitivity"].values():
                self.assertAlmostEqual(case["delta_saved_s"],.06*case["projection_s"])
                self.assertAlmostEqual(case["gap_to_60_s"],
                                       r["ac_current_s"]-.06*case["projection_s"]-.4*r["ac_original_s"])
        loss = view(*self.use(F["rows"](-100)))
        self.assertEqual(loss["disposition"],"stop")
        for r in loss["lengths"].values():
            self.assertLess(r["conditional_sensitivity"]["exclusive"]["delta_saved_s"],0)

    def test_one_length_and_tamper(self):
        args=self.use(F["rows"](400))
        result=view(*args)
        self.assertTrue(result["lengths"]["8192"]["screen_pass"])
        self.assertFalse(result["lengths"]["32704"]["screen_pass"])
        self.assertEqual(result["disposition"],"stop")
        self.assertRaises(ValueError,view,self.out,self.pin,None)
        self.assertRaises(ValueError,view,self.out,self.pin,"3"*64)
        self.assertRaises(ValueError,view,self.out,"3"*64,args[2])
        data = F["rows"]()
        data[0]["prefixes"][0]["bf16"] = 1
        self.assertRaises(ValueError,view,*self.use(data))

    def test_terminal_never_has_projections(self):
        for data in ([],F["rows"]()[:1],F["rows"]()):
            result=view(*self.use(data,partial=True))
            self.assertFalse(result["complete"] or result["lengths"])
            self.assertEqual(result["disposition"],"stop")
        (self.folder/"clock.json").write_bytes(b"{}")
        self.assertRaises(ValueError,view,self.out,self.pin,"a"*64)


if __name__=="__main__":
    unittest.main()
