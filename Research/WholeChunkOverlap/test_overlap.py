"""No native execution. All parity records here are deliberately synthetic."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import runpy
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
M = runpy.run_path(str(HERE / "overlap.py"))
A = M["A"]
F = runpy.run_path(str(A["checked"](M["FRONTIER"], M["SOURCE"])))


class Schedule(unittest.TestCase):
    def test_rows_and_owner(self):
        for n, heads, count in [(8192, [0], 39), (32704, [0, 3, 6, 9, 12, 14], 234)]:
            sequence = list(M["events"](n))
            self.assertEqual(M["validate"](n, sequence), count)
            self.assertEqual([j for action,l,j,m in sequence if action == "join" and l == 17], heads)
            for layer in range(40):
                writes = [(j,m) for action,l,j,m in sequence if action == "publish" and l == layer]
                self.assertEqual(sum(m for _,m in writes), n-1)
                self.assertEqual([j for j,_ in writes], list(range(len(writes))))
            self.assertEqual(sequence[-1], ("singleton", 40, n-1, 1))

    def test_cache_order_mutations(self):
        n = 32704
        s = list(M["events"](n))
        join = next(i for i,x in enumerate(s) if x[0] == "join")
        for bad in (s[1:], s[::-1], s[:-1], s+[False], s[:join]+s[join+1:],
                    s[:join]+[s[join+1], s[join]]+s[join+2:],
                    s[:1]+[("finish_gpu", 0, 0, 2044)]+s[2:],
                    s[:-2]+[("publish", 39, 15, 2044),s[-1]]):
            with self.assertRaises(ValueError):
                M["validate"](n,bad)

    def test_exclusive_charge(self):
        n = 32704
        trace = F["read"](F["TRACE"].format(n))
        ns = M["exclusive"](n, trace)
        self.assertEqual(sum(d == 0 for d in ns.values()), 19)
        self.assertEqual(len(ns), 16*39*5)
        self.assertLess(sum(ns.values()), sum(t[8]-t[7] for t in trace["rows"] if t[2] in M["JOINT"]))
        for items in (trace["rows"][:-1], trace["rows"]+[trace["rows"][0]]):
            with self.assertRaises(ValueError):
                M["exclusive"](n, {"rows": items})
        trace["rows"][-1][3] += 1
        with self.assertRaises(ValueError):
            M["exclusive"](n, trace)

    def test_cost_and_inverse(self):
        # Pre=1, suffix=2, worker=3, fixed=4. At full overlap the window takes 1+3.
        c = M["Cost"](4, (M["Lane"](1,2,1,3),))
        self.assertEqual(c.elapsed(1), 8)
        self.assertEqual(c.elapsed(None), 7)
        self.assertEqual(c.floor_rate(7), 1.5)
        self.assertEqual(c.floor_rate(8), 1)
        self.assertIsNone(c.floor_rate(6.99))
        self.assertEqual(replace(c, overlap=0).elapsed(1), 10)
        self.assertEqual(c.needed_overlap(1, 9), .5)
        self.assertEqual(replace(c, overlap=.5, join=.1, setup=.4).elapsed(1), 9.5)
        for wrong in (dict(overlap=1.01), dict(setup=-1), dict(join=-1), dict(gpu_slow=-.1)):
            with self.assertRaises(ValueError):
                replace(c, **wrong)

    def test_joint_alternative(self):
        for n in M["WIDTH"]:
            result = M["analyze"](F, F["read"](F["AC"]), n)
            p = result["projected"]
            joint = p["joint_60"]
            rates = joint["if_projection_2_25x"]
            self.assertAlmostEqual(joint["fixed_s"]+joint["projection_s"]/2.25+
                                   joint["attention_s"]/rates["attention_factor"], p["target60_s"], places=5)
            self.assertGreater(joint["projected_s_at_double_both"], p["target60_s"])
            grouped = p["grouped_60"]
            self.assertAlmostEqual(grouped["even_split_floor_s"]-joint["projected_s_at_double_both"],
                                   grouped["total_join_ms"]/1000, places=5)
            self.assertGreater(grouped["five_eighths_min_uniform_helper_tops"], 40)
            self.assertIsNone(joint["attention_only_factor"])
            self.assertEqual(len(p["all_slots_instant_s"]), 4)
            for case in p["scenarios"].values():
                self.assertIsNone(case["min_tops_60"])
                self.assertLessEqual(case["instant_worker_s"], case["at_15_tops_s"])
            self.assertLess(p["scenarios"]["perfect"]["min_tops_30"],
                            p["scenarios"]["slow2_join50us_overlap75"]["min_tops_30"])
            if n == 32704:
                self.assertGreater(p["optimistic_all_ffn_free_s"],p["target60_s"])

    def test_changed_source_and_missing_document(self):
        with self.assertRaises(ValueError):
            A["checked"](M["FRONTIER"], "a"*64)
        ac = F["read"](F["AC"])
        ac["lengths"]["8192"]["per_document_s"]["current"].popitem()
        with self.assertRaises(ValueError):
            M["analyze"](F, ac, 8192)


class Arithmetic(unittest.TestCase):
    def test_rounding(self):
        w = A["witness"]()
        self.assertNotEqual(w["missing_silu_cast"], w["activation"])
        self.assertNotEqual(w["narrowed_carry"], w["correct_carry"])
        self.assertEqual(A["bf"](1+2**-8), 0x3f80)
        self.assertEqual(A["bf"](1+3*2**-8), 0x3f82)
        self.assertEqual(A["bf"](-0.), 0x8000)
        for x in [float("inf"), float("nan"), -float("inf")]:
            with self.assertRaises(ValueError):
                A["bf"](x)

    def test_table_byte_contract_only(self):
        # Dummy reference for checking extent and comparison, no measured exp or device.
        buf = bytearray(131072)
        struct.pack_into("<H", buf, 2*0x8000, 0x8000)
        struct.pack_into("<H", buf, 2*0x3fa0, 0x3f79)
        ref = bytes(buf)
        self.assertEqual(A["verify_table"](ref,ref), 65280)
        for word in (0x8000, 0xff7f):
            changed = bytearray(ref)
            changed[2*word+1] ^= 128
            with self.assertRaises(ValueError):
                A["verify_table"](ref,bytes(changed))
        with self.assertRaises(ValueError):
            A["verify_table"](ref,ref[:-2])

    def test_sparse_ordered_prefix(self):
        for k in (5120,17408):
            stream, actual = A["sparse_prefixes"](k, k-1, {k-1:0x3f80, k-2:0x4000})
            self.assertEqual(stream, [bytes(4)]*(k//16-1)+[struct.pack("<f",1)])
            self.assertEqual(actual, 0x3f80)


class Proof(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.parent = A["trial"]()

    def make(self, box, stop="pass", battery=False):
        p = self.parent
        files = {}
        def put(name, obj):
            raw = p["enc"](obj)
            files[name] = sha256(raw).hexdigest()
            (box/name).write_bytes(raw)
            return files[name]
        pin = put("plan.json", p["plan"]({"metal":"a"*64,"sme":"b"*64}))
        put("started.json", dict(pin=pin))
        attempts, failed = [], None
        for name,(inputs,ref) in p["suite"]().items():
            if stop == "failure":
                failed = dict(arm="sme",name=name,code=7,problem="exit")
                break
            left = ref if ref else bytes(len(inputs)//1536*2048)
            right = bytearray(left)
            if name == "cancel_a" and stop == "mismatch":
                right[3] = 128
            row = p["trace"](name, left, bytes(right))
            put(f"{len(attempts):02}.json", row)
            attempts.append(row)
            if row["sample"]:
                break
        result = p["classify"](attempts, failed)
        clock = dict(start="AC Power",finish="Battery Power" if battery else "AC Power",
                     swapouts=0,duration_ns=1)
        put("terminal.json", dict(pin=pin,attempts=len(attempts),failed=failed,
                                  clock=clock,verdict=result["disposition"]))
        return (box,pin,sha256(p["enc"](files)).hexdigest())

    def test_pinned_replay_never_grants(self):
        with TemporaryDirectory(dir=HERE) as temp, patch("subprocess.run", side_effect=AssertionError):
            box = Path(temp)
            proof = self.make(box)
            verdict = A["parity"](self.parent, proof)
            self.assertEqual(verdict["decision"], "packed_arithmetic_check_only")
            self.assertEqual(verdict["words_per_arm"],733696)
            for bad in (proof[:2],(box,proof[1],"e"*64),(box,"a"*64,proof[2])):
                with self.assertRaises(ValueError):
                    A["parity"](self.parent,bad)
            (box/"01.json").unlink()
            with self.assertRaises(OSError):
                A["parity"](self.parent,proof)

    def test_dispositions(self):
        outcomes = [("failure",False,"hold_interruption_or_environment"),
                    ("mismatch",False,"retire_sme_path"),("pass",True,"hold_interruption_or_environment")]
        for stop,battery,decision in outcomes:
            with self.subTest(stop=stop), TemporaryDirectory(dir=HERE) as temp:
                proof = self.make(Path(temp), stop, battery)
                result = A["parity"](self.parent,proof)
                self.assertEqual(result["decision"],decision)
                if stop == "mismatch":
                    self.assertEqual(result["first"]["bits"],{"metal":"00000000","sme":"80000000"})

    def test_frozen_report(self):
        report = M["report"]()
        self.assertFalse(any(report[k] for k in ("reader_eligible","timing_credit","launch","release")))
        self.assertEqual(report["parity"]["decision"], "hold_missing_parity")
        self.assertEqual(json.dumps(report, indent=2, sort_keys=True)+"\n", (HERE/"report.json").read_text())


if __name__ == "__main__":
    unittest.main()
