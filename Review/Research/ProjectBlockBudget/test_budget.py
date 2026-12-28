"""Offline replay and negative controls for the packed block model."""
from argparse import ArgumentParser
import copy
import json
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
model = runpy.run_path(str(HERE/"budget.py"))
repo = HERE.parents[1]


class Accounting(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = model["inputs"](repo)

    def test_recorded_output(self):
        raw = json.dumps(model["report"](repo), indent=2, sort_keys=True, allow_nan=False)
        self.assertEqual((raw+"\n").encode(), (HERE/"report.json").read_bytes())

    def test_controller_geometry(self):
        for m in (2048,2047,2044,2043):
            b = model["block"](m,m<2047)
            self.assertEqual(b["padded_rows"],2048)
            self.assertEqual(b["gate_up_threadgroups"],32*544)
            self.assertEqual(b["down_threadgroups"],32*80)
            self.assertEqual(b["gate_up_intermediate_write_bytes"],4*m*17408 if m>2044 else 0)
            self.assertEqual(b["activated_write_bytes"],2*m*17408)
            self.assertEqual(b["down_output_write_bytes"],2*m*5120)
            self.assertEqual(b["useful_mac_ops"],6*m*5120*17408)
            self.assertEqual(b["issued_shape_mac_ops"],2*16*32*16*b["mma_16x32x16_calls"])
            self.assertEqual(b["decoded_coefficients"],3*32*17408*5120)
            self.assertEqual(b["packed_rhs_once_bytes"],3*17408*5120//64*(32+2+2))
            self.assertEqual(b["metadata_lane_load_bytes"],2*b["metadata_distinct_per_tile_bytes"])
            self.assertEqual(b["bf16_rhs_scratch_load_bytes"],4*b["bf16_rhs_scratch_store_bytes"])
            self.assertEqual(b["bf16_down_panel_load_bytes"],80*2048*17408*2)
            self.assertEqual(b["packed_words"],128*4*b["k64_steps"])
        for m,fused in ((2047,True),(2044,False),(2032,False),(2049,True)):
            with self.assertRaises(ValueError):
                model["block"](m,fused)

    def test_overlap_and_separate_clocks(self):
        # One inclusive interval 0..10, one fixed interval 7..14.
        rows = [[0,0,stage,0,0,h,h+1,a,b,0,0,0,1] for stage,h,a,b in
                ((7,20,0,6),(9,24,3,10),(0,28,7,14))]
        timing = model["clocks"](rows,{7,9})
        self.assertEqual(timing["command_sum_ns"],13)
        self.assertEqual(timing["command_union_ns"],10)
        self.assertEqual(timing["command_exclusive_ns"],7)
        self.assertEqual(timing["overlap_other_ns"],3)
        self.assertEqual(timing["host_submit_union_ns"],2)
        self.assertEqual(timing["host_open_wait_union_ns"],2)
        with self.assertRaises(ValueError):
            model["union"]([(10,10)])

    def test_bad_rows(self):
        for n in (8192,32704):
            _,_,metal = model["trace"](n,self.data)
            for field, bad in ((2,4),(3,1),(4,0),(6,0),(7,10**12),(12,10**12)):
                rows = copy.deepcopy(metal)
                next(r for r in rows["rows"] if r[2] == 7)[field] = bad
                with self.assertRaises(ValueError):
                    model["account"](n,rows)

    def test_changed_marker_or_traffic_counter(self):
        for leaf, field, bad in (("", "marker", []),("", "reused_tokens", 1),
                                 (".metal", "traffic_counter_names", 1)):
            key = model["EV"]+f"tail-8192/records/dictionary-gpu-8192{leaf}.json"
            d = {**self.data, key: {**self.data[key], field:bad}}
            with self.assertRaises(ValueError):
                model["trace"](8192,d)

    def test_partial_state_and_forecast(self):
        for n, count in ((8192,156),(32704,624)):
            result = model["length"](n,self.data)
            totals = result["modeled_control"]
            stream = result["modeled_channel_streaming"]
            scen = result["scenarios"]
            self.assertEqual(totals["blocks"],count)
            self.assertEqual(totals["rows"],(n-1)*39)
            self.assertEqual(stream["all_partial_spills_bytes"],(n-1)*39*5120*271*8)
            self.assertGreater(stream["net_added_device_bytes_if_all_spilled"],0)
            self.assertGreater(stream["min_retained_pct_to_break_even"],73)
            self.assertLess(scen["optimistic_no_exposed_overhead"]["saved_pct"],7)
            self.assertEqual(scen["historical_targets"]["60pct"]["required_ffn_speedup"] is None,n==32704)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=repo)
    repo = p.parse_args().repo
    unittest.main(argv=["test_budget"])
