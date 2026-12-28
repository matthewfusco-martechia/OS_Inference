"""Exercise the independent CLI receipt using only the standard synthetic records."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
import tempfile
import unittest

HERE=Path(__file__).resolve().parent
R=runpy.run_path(str(HERE/"receipt.py"))
T=runpy.run_path(str(HERE/"milestone_test.py"))


class Receipt(unittest.TestCase):
    def read(self,mode=None):
        with tempfile.TemporaryDirectory() as temp:
            d=Path(temp)
            path,events=T["mocked_measurement"](d,mode)
            return R["STOCK"]["replay"](path,T["raw_file"](d,events),TOKENIZER)

    def test_coefficient_layouts(self):
        a={"tiles":{f"{key} {layout} {stage}":dict(equal=n-(key=="mixed"),total=n)
             for key in ("safe","mixed") for layout in ("head-major","position-major")
             for stage,n in (("one-pass",864),("two-pass",4224))}}
        self.assertEqual(R["tiles"](a),dict(safe=dict(equal=10176,total=10176),
                                           mixed=dict(equal=10172,total=10176)))
        a["tiles"].pop("safe head-major one-pass")
        with self.assertRaises(ValueError):
            R["tiles"](a)

    def test_full(self):
        confirmed=R["audit"](self.read())
        self.assertEqual(confirmed["aligned_id_matches"],2890)
        self.assertEqual(confirmed["decoded"]["context_32k"]["before_stop"],5)
        self.assertEqual(confirmed["follow_up_identical"],1)
        self.assertTrue(confirmed["stock_pass"] and confirmed["recorded_ac_no_swaps_no_gap"])
        self.assertFalse(confirmed["release_qualified"])

    def test_speed_effect(self):
        with tempfile.TemporaryDirectory() as temp:
            path,_=T["mocked_measurement"](Path(temp))
            data=R["STOCK"]["parse"](path.read_bytes())
        d=data["cases"]["context_16k"]
        for row,speed in zip(d["pairs"],[96.,96.1,96.9,98.,99.],strict=True):
            row["oscilla"]["decode_tps"]=speed
        d["summary"]["speed_ratio"]=96.9/100
        d["pairs"][2]["before"]["mlx"]["gpu_busy_pct"]=100
        x=R["sensitivity"](data)
        self.assertEqual(x["context_16k"]["prelaunch_gpu_above_15"],1)
        self.assertEqual(x["context_16k"]["pairs_meeting_floor"],2)
        self.assertEqual(x["context_16k"]["omissions_meeting_floor"],3)
        self.assertLess(x["context_16k"]["ratio_of_medians"],.97)
        self.assertIsNone(x["context_32k"]["change_to_floor_pct"])
        d["summary"]["speed_ratio"]=.97
        with self.assertRaisesRegex(ValueError,"ratio disagreement"):
            R["sensitivity"](data)

    def test_real_gate_failure_preserved(self):
        self.assertFalse(R["audit"](self.read("gates"))["stock_pass"])

    def test_conditions(self):
        current=self.read()
        for change in [dict(system_swapouts_pages=None),dict(system_swapouts_pages=1),
                       dict(power_modes=["Battery Power"]),dict(max_abs_clock_gap_s=50)]:
            alt=dict(current,streams=dict(current["streams"],**change))
            self.assertFalse(R["audit"](alt)["recorded_ac_no_swaps_no_gap"])

    def test_missing_evidence(self):
        current=self.read()
        for change in [dict(recorded_footer=False),dict(process_count=32),
                       dict(compared_pair_ids=0),dict(unreported_process_indices=[1])]:
            with self.assertRaises(ValueError):
                R["audit"](dict(current,streams=dict(current["streams"],**change)))
        for changed in [dict(completed=False),dict(parity_evidence="runner_claim_only"),
                        dict(recall_evidence="runner_claim_only")]:
            with self.assertRaises(ValueError):
                R["audit"](dict(current,**changed))
        altered=deepcopy(current)
        altered["workloads"]["context_32k"]["raw_comparisons"][-1]["matching_positions"]-=1
        with self.assertRaises(ValueError):
            R["audit"](altered)


if __name__=="__main__":
    ap=ArgumentParser()
    ap.add_argument("--tokenizer",required=True,type=Path)
    a,rest=ap.parse_known_args()
    TOKENIZER=a.tokenizer
    unittest.main(argv=[__file__,*rest])
