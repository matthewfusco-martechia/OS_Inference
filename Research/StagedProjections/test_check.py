import copy
from pathlib import Path
import runpy
import unittest

X = runpy.run_path(str(Path(__file__).resolve().with_name("check.py")))


class Coverage(unittest.TestCase):
    def setUp(self):
        self.data = X["read"]()

    def rejects(self, path, value):
        doc = copy.deepcopy(self.data)
        here = doc
        for key in path[:-1]:
            here = here[key]
        here[path[-1]] = value
        with self.assertRaises(ValueError):
            X["review"](doc)

    def test_counts(self):
        got = X["review"](self.data)
        self.assertEqual(got, dict(coefficients=4620288, fp32_carries=591396864,
            bf16_outputs=106954752, traced_outputs=320864256, peak_bytes=1200702928,
            credit_for_speed=False))
        self.assertEqual(X["buffer_peak"](),1120216324)
        self.assertEqual(X["layout"]()[-1]["fp32_carries"],213909504)

    def test_order_and_shape(self):
        rows = self.data["roles"]
        for change in [rows[::-1],rows[:-1],rows+rows[:1]]:
            self.rejects(["roles"],change)
        self.rejects(["roles",2,"starts",1],0)
        self.rejects(["roles",1,"entry"],"plain")
        self.rejects(["roles",6,"reduction"],5120)

    def test_digest(self):
        ids = self.data["roles"][0]["reference_sha256"]
        for change in [ids[0], "0"*64, "x"*64, "1"*64]:
            self.rejects(["roles",1,"reference_sha256",1],change)
        self.rejects(["roles",0,"reference_sha256"],ids[::-1])
        self.rejects(["source","plain.metal"],"b"*64)
        self.rejects(["device_build"],"c"*64)

    def test_output_and_trace(self):
        for field in self.data["totals"]:
            self.rejects(["totals",field],1)

    def test_refusal_kept(self):
        for field, value in [("arithmetic",True),("wrapper",0),("system_swap_delta",[0,0]),("child",True)]:
            self.rejects(["refusal",field],value)

    def test_no_promotion(self):
        for flag in self.data["flags"]:
            self.rejects(["flags",flag],True)
        for field in self.data["exits"]:
            self.rejects(["exits",field],False)
        self.rejects(["decision"],"qualified")

    def test_admission(self):
        self.rejects(["load","idle",3,0],64)
        self.rejects(["load","gpu",1],16)
        self.rejects(["load","system_swap_delta"],[0,1])
        self.rejects(["compile","completed"],7)

    def test_coverage(self):
        name = "observation_ns_resident_wired_mappedResident_mappedWired"
        self.rejects([name],self.data[name][1:])
        self.rejects([name,0,0],1500000001)
        self.rejects([name,0,2],12 << 30)
        self.rejects([name,1,3],1 << 36)
        self.rejects(["process_peak"],1)


if __name__ == "__main__":
    unittest.main()
