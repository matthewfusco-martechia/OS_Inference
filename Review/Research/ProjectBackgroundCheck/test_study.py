"""Negative tests with synthetic clocks. Never a benchmark or a device input."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

s = runpy.run_path(str(Path(__file__).with_name("study.py")))
mock = runpy.run_path(str(s["PROBE"]/"mock.py"))["mock"]
encode, digest = s["encode"], s["digest"]
BINARY, ACK, ELAPSED = "a"*64, 35_980_000_000, 36_000_000_000


def host(pin):
    def counters(n):
        return dict(clean_bytes=n, dirty_bytes=0, reclaimable_bytes=0, resident_bytes=n,
                    swapped_or_compressed_bytes=0, wired_bytes=0)
    trace = dict(attempted=44, binary_sha256=BINARY, command=s["CMD"], elapsed_s=36.,
                 wall_s=36., missed=[], power_start="AC Power", power_end="AC Power",
                 sampled_peak_bytes=1<<30, swapouts=0,
                 samples=[dict(seconds=0.8*i, rows={"TOTAL":counters(1<<30), "mapped file":counters(4096)})
                          for i in range(1,45)])
    return dict(pin=pin, trace=trace, started_ns=1, ended_ns=1+ELAPSED, elapsed_ns=ELAPSED,
                swap_before=1, swap_after=1, ack_ns=ACK)


class Check(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = s["S"]["context"](s["ROOT"], TOKENIZER)
        cls.plan = s["plan"](cls.ctx, BINARY)
        cls.pin = digest(encode(cls.plan))

    def setUp(self):
        slot = TemporaryDirectory()
        self.addCleanup(slot.cleanup)
        self.root = Path(slot.name)
        self.event = mock()
        self.meta = host(self.pin)
        self.write("plan.json", self.plan)
        (self.root/"started").write_text(self.pin+"\n", encoding="ascii")
        self.write("events.jsonl", self.event)
        self.write("trace.json", self.meta)

    def write(self, name, data):
        (self.root/name).write_bytes(encode(data))

    def replay(self):
        return s["review"](self.ctx, self.root, self.pin)

    def reject(self, paths):
        for path in paths:
            with self.subTest(path=path):
                e = deepcopy(self.event)
                obj = e
                for k in path[:-2]:
                    obj = obj[k]
                obj[path[-2]] = path[-1]
                with self.assertRaises(ValueError):
                    s["service"](self.ctx, self.plan, [e], ACK)

    def test_offline_contract(self):
        r = self.replay()
        self.assertEqual((r["matched_ids"], r["exact_turns"], r["distinct_inputs"]), (98,5,3))
        self.assertEqual((r["audited_snapshots"],r["slot_checks"]), (6,18))
        self.assertEqual((r["retained_chat_bytes"],r["fresh_seed_reused"]), (23592960,0))
        self.assertEqual(r["allocation_by_turn"],[401080320,519045120,542638080,542638080,424673280])
        self.assertFalse(r["timing_eligible"] or r["release_qualified"])
        self.assertTrue(r["contract_verified"])
        self.assertAlmostEqual(r["max_poll_gap_s"],.8)
        self.assertEqual(r["process"]["samples"],44)

    def test_access_and_replay(self):
        self.reject([("owner_denied",False), ("checks","stale_denied",1),
                     ("checks","owner_refused",False), ("checks","replay_denied",False),
                     ("checks","retained_denied",False), ("checks","retained_callbacks",1),
                     ("checks","approvals",3), ("checks","new",False)])

    def test_natural_replies_and_slots(self):
        self.reject([("turns",0,"slot",False), ("turns",1,"case","agent_a"),
                     ("turns",2,"ids",-1,0), ("turns",3,"ids",0,151645),
                     ("turns",4,"prompt_sha256","a"*64), ("turns",4,"forced",False),
                     ("turns",4,"active_tokens",8192), ("turns",self.event["turns"][:-1]),
                     ("new",0), ("turns",0,"cache_sha256","0"*64)])

    def test_full_ledger_at_replacement_and_reseed(self):
        t = self.event["turns"]
        self.reject([("turns",0,"admission","candidate",0), ("turns",1,"reused",0),
                     ("turns",2,"prefix_used",1), ("turns",2,"private_bytes",0),
                     ("turns",3,"admission","held",t[1]["allocated_bytes"]),
                     ("turns",3,"admission","peak",t[2]["allocated_bytes"]),
                     ("turns",4,"admission","held",0), ("turns",4,"reused",6144),
                     ("turns",4,"allocated_bytes",t[0]["allocated_bytes"]),
                     ("turns",4,"processed",2048), ("retained_charge_bytes",0),
                     ("turns",4,"peak_mlx_bytes",0)])

    def test_every_present_and_absent_slot(self):
        for key, snapshot in self.event["audits"].items():
            for slot in ("0","1","2"):
                if slot in snapshot:
                    self.reject([("audits",key,slot,"cache_sha256","b"*64),
                                 ("audits",key,slot,"active_tokens",0)])
                else:
                    self.reject([("audits",key,slot,self.event["audits"]["before"][slot])])

    def test_no_clock_reordering(self):
        t = self.event["turns"]
        self.reject([("turns",0,"first_ns",True), ("turns",1,"start_ns",t[0]["end_ns"]),
                     ("turns",2,"token_times_ns",1,t[2]["first_ns"]),
                     ("turns",3,"token_times_ns",t[3]["token_times_ns"][:-1]),
                     ("release_ns",t[3]["end_ns"]), ("released_ns",t[4]["start_ns"]),
                     ("audited_ns",ACK+1), ("clock_ns",1), ("end_ns",t[3]["end_ns"])])

    def test_gaps_misses_and_residency_block_acceptance(self):
        for scenario in ("gap","miss","peak"):
            with self.subTest(scenario=scenario):
                meta = host(self.pin)
                h = meta["trace"]
                if scenario == "peak":
                    h["sampled_peak_bytes"] = 12<<30
                    total = h["samples"][4]["rows"]["TOTAL"]
                    total["clean_bytes"] = total["resident_bytes"] = 12<<30
                else:
                    seconds = h["samples"].pop(12)["seconds"]
                    if scenario == "miss":
                        h["missed"] = [seconds]
                    else:
                        h["attempted"] -= 1
                self.write("trace.json",meta)
                self.assertFalse(self.replay()["contract_verified"])

    def test_fail_closed_trace_and_file_checks(self):
        for path, value in ((("elapsed_ns",),ELAPSED-1), (("swap_after",),2),
                            (("trace","command"),["live"]), (("trace","power_start"),"Battery Power"),
                            (("ack_ns",),self.event["end_ns"]), (("trace","samples"),[]),
                            (("trace","sampled_peak_bytes"),True), (("extra",),1)):
            with self.subTest(path=path):
                meta = host(self.pin)
                (meta if len(path)==1 else meta["trace"])[path[-1]] = value
                self.write("trace.json",meta)
                with self.assertRaises(ValueError):
                    self.replay()
        self.write("trace.json",self.meta)
        (self.root/"unknown").touch()
        with self.assertRaises(ValueError):
            self.replay()

    def test_plan_rebinding_and_double_events(self):
        raw = encode(self.event)
        (self.root/"events.jsonl").write_bytes(raw+raw)
        with self.assertRaises(ValueError):
            self.replay()
        self.write("events.jsonl",self.event)
        bad = dict(self.plan, timing_eligible=True)
        self.write("plan.json",bad)
        with self.assertRaises(ValueError):
            s["read_plan"](self.ctx,self.root,digest(encode(bad)))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--tokenizer", type=Path, required=True)
    args, rest = p.parse_known_args()
    TOKENIZER = args.tokenizer
    unittest.main(argv=["test_study.py",*rest])
