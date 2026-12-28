"""CPU checks for inputs, guardrails, schedule and numerical accounting."""
from argparse import ArgumentParser
import json
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
repo = HERE.parents[1]
h = runpy.run_path(str(HERE/"history.py"))


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.budget, cls.data = h["load"](repo)

    def test_replay(self):
        report = h["report"](repo)
        raw = (json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()
        self.assertEqual(raw,(HERE/"report.json").read_bytes())
        self.assertIsNone(report["lengths"]["8192"]["proposed_pair"])
        pair = report["lengths"]["32704"]["proposed_pair"]
        self.assertEqual(pair["scratch_per_group_bytes"], 16384)
        self.assertEqual(pair["device_bytes_saved"], 7*pair["added_scratch_store_bytes"])
        self.assertLess(pair["scenarios"]["inclusive"]["idealized_saving_pct"],7)
        self.assertIsNone(pair["historical_goals"]["60pct"]["required_attention_speedup"])

    def test_precision_and_fanout(self):
        for n,w,count in ((8192,2048,4),(32704,2044,16)):
            v, resident = h["volume"](n)
            old = 39*w*count*(count-1)//2
            live = 39*(n-w-1)
            self.assertEqual(v["past_rows"],old)
            self.assertEqual(v["current_rows"],live)
            self.assertEqual(v["dense_pair_bytes"],(old+live)*4096)
            self.assertEqual(v["packed_history_payload_bytes"],old*1152)
            self.assertEqual(v["packed_current_payload_decoded_then_overwritten_bytes"],
                             live*1152 if n==8192 else 0)
            self.assertEqual(v["current_bf16_source_bytes"],live*4096)
            if n==8192:
                self.assertIsNone(resident)
            else:
                self.assertEqual(resident["historical_kv_load_bytes"],old*4096*640)
                self.assertEqual(v["packed_history_lane_bytes"],old*1536)
                self.assertEqual(resident["padded_qk_pv_ops"],resident["simd_mma_calls"]*16384)
                self.assertEqual((resident["score_slots"]-resident["invalid_slots"])*512,
                                 v["useful_qk_pv_ops"])

    def test_adjacent_tiles_preserve_limits(self):
        # Each half must process its original K sequence. A common prefix
        # never includes the mixed-precision slab. Shorter suffixes still
        # require all eight groups to participate in synchronization.
        for c in range(1,16):
            start,m = h["geometry"](32704,c)
            row = h["tiles"](start,m)
            seam = start//32
            visits = idle = loaded = 0
            for q in range(0,m,128):
                limits = [(start+min(m,r+64)+31)//32 for r in (q,q+64)]
                for r,k in zip((q,q+64),limits):
                    self.assertLessEqual(seam*32,start)
                    self.assertGreater((seam+1)*32,start)
                    self.assertLessEqual(seam,k)
                    self.assertLess((k-1)*32,start+min(m,r+64))
                    self.assertGreaterEqual(k*32,start+min(m,r+64))
                    visits += k
                    idle += max(limits)-k
                    loaded += min(k*32,start+m)
            self.assertEqual(row["complete_history_visits"],32*40*seam)
            self.assertEqual(row["mixed_seam_visits"],32*40 if start%32 else 0)
            self.assertEqual(row["tile_visits"],visits*40)
            self.assertEqual(row["paired_suffix_idle_visits"],idle*40)
            self.assertEqual(row["historical_kv_load_bytes"]+row["current_kv_load_bytes"],
                             loaded*40*4*128*4)
        for shape in ((2048,2048),(0,2044),(2045,2044),(30660,2044)):
            with self.assertRaises(ValueError):
                h["tiles"](*shape)

    def test_prior_and_counterexample(self):
        result = h["prior"](self.data)
        self.assertEqual(result["panels"]["paired_wins"],119)
        self.assertEqual(result["lookahead"]["paired_wins"],0)
        self.assertEqual(result["panel_engine"]["faster_on"],1)
        key = h["EV"]+"panels/records/panelprobe.jsonl"
        rows = json.loads(json.dumps(self.data[key]))
        rows[0]["trials"][0]["bf16_diff_count"] = 1
        with self.assertRaises(ValueError):
            h["prior"]({**self.data,key:rows})

    def test_first_chunk_excluded_and_bounds(self):
        for n,count in ((8192,117),(32704,585)):
            _,_,trace = self.budget["trace"](n,self.data)
            v,_ = h["volume"](n)
            clocks = h["clocks"](n,trace,self.budget,v)
            self.assertEqual(clocks["attention"]["commands"],count)
            self.assertEqual(clocks["first_native"]["commands"],39)
            self.assertEqual(clocks["combined"]["commands"],2*count)
            rows = [r[:] for r in trace["rows"]]
            next(r for r in rows if r[2] == 3)[4] += 1
            with self.assertRaises(ValueError):
                h["clocks"](n,dict(trace,rows=rows),self.budget,v)

    def test_source_identity(self):
        bad = {**self.data,h["SRC"]+"M5AttentionNext.swift":b""}
        with self.assertRaises(ValueError):
            h["source_ids"](bad)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=repo)
    repo = p.parse_args().repo
    unittest.main(argv=["test_history"])
