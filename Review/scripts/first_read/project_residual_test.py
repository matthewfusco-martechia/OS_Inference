"""CPU-only contracts. These cannot establish Metal output equality."""
import copy
from pathlib import Path
import runpy
import struct
import unittest


HERE = Path(__file__).resolve().parent
run = runpy.run_path(str(HERE/"project_residual_run.py"))
account = runpy.run_path(str(HERE/"project_gpu_account.py"))
_, controls = run["v"]["archive"]()


def bf16(x):
    # Finite BF16 test inputs, round to nearest with ties to even.
    word, = struct.unpack("<I", struct.pack("<f", x))
    rounded = (word + 0x7fff + ((word >> 16) & 1)) & 0xffff0000
    return struct.unpack("<f", struct.pack("<I", rounded))[0]


class StoreTest(unittest.TestCase):
    def test_geometry(self):
        # Grid and within-tile bijections separately cover all 5120
        # output columns and every row. Check both ends of the BF16 tail.
        for m in (2048, 2047, 2044, 2043):
            tiles = (m+63)//64
            expected = {(x,y) for x in range(80) for y in range(tiles)}
            local = {((x + 80*(y & 3))//4, (y & ~3) + (x & 3)) for x,y in expected}
            self.assertEqual(local, expected)
            for height in {64, m-64*(tiles-1)}:
                addresses = []
                for group in range(4):
                    for lane in range(32):
                        qid = lane >> 2
                        col = ((qid & 2) | (lane & 1))*4
                        row = (qid & 4) | ((lane >> 1) & 3)
                        for i in range(2):
                            r = 16*group + row + 8*i
                            if r < height:
                                for j in range(4):
                                    off = r*64 + col + j*16
                                    self.assertEqual(off % 4, 0)
                                    addresses.extend(range(off, off+4))
                self.assertEqual(sorted(addresses), list(range(height*64)))

    def test_conversion(self):
        # Cancellation distinguishes the original packed store then add
        # from a single, non-equivalent FP32 residual add before rounding.
        prior, accumulated = -1.0, 1.0 + 2**-8
        self.assertEqual(bf16(prior + bf16(accumulated)), 0.0)
        self.assertNotEqual(bf16(prior + accumulated), 0.0)
        source = (HERE/"project_residual.metal").read_text()
        self.assertLess(source.index("static_cast<U>(part"), source.index("previous + rounded"))

    def test_schedule(self):
        for n in (8192,32704):
            plan = run["layout"](n, "1"*64, "2"*64)
            self.assertEqual(len(plan["schedule"]), 12 if n == 8192 else 9)
            for name in plan["schedule"]:
                phase, role, length = name.split("-")
                spec = plan["builds"][run["spec_key"](name)]
                ref = controls[length,phase]
                row = dict(ref, arm=run["alias"](phase,role), settings=spec["settings"],
                           binary_sha256=spec["binary"], marker=run["marker"](n,role,controls))
                run["compare"](row, name, spec, controls)
                if role == "candidate":
                    self.assertEqual(row["marker"][-3:], ["residual","312" if n == 8192 else "1248","78"])
                    with self.assertRaises(ValueError):
                        run["compare"](dict(row,marker=row["marker"][:-3]),name,spec,controls)
                if phase == "audit":
                    with self.assertRaises(ValueError):
                        run["compare"](dict(row,cache_sha256="0"*64),name,spec,controls)
                if role == "fallback":
                    self.assertEqual(spec["binary"],plan["builds"]["audit-candidate"]["binary"])
                    self.assertEqual(row["marker"],[])
                    self.assertEqual(spec["settings"],{})
            with self.assertRaises(ValueError):
                run["layout"](n,"1"*64,"1"*64)

    def test_terminal_poll_accounting(self):
        row = dict(controls["8192","dictionary"],ttft_s=2.,decode_tps=63.,peak_gib=1.)
        trace, polls = [], []
        for t, b in ((.85,2**30),(2.11,1),(3.38,0)):
            counters = [b,0,0,0,0]
            trace.append([t,t]+counters+[0]*5)
            total = dict(zip(run["v"]["memory"]["counters"],counters))
            polls.append(dict(system=dict(seconds=t),process=dict(seconds=t,rows=dict(TOTAL=total),
                         estimate=dict(seconds=t,estimated_resident_bytes=b))))
        raw = dict(row,samples=polls,input_tokens=8192,peak_estimate=dict(estimated_resident_bytes=2**30))
        with self.assertRaises(ValueError):
            run["v"]["trace"](trace,row,"strict")
        report = account["monitor"](raw,trace,row,"diagnostic")
        self.assertEqual(report["zero_total_s"],[3.38])
        self.assertEqual(report["positive"],2)
        with self.assertRaises(ValueError):
            account["monitor"](raw,trace[:-1],row,"diagnostic")
        bad = copy.deepcopy(raw)
        bad["samples"][-1]["process"]["rows"]["mapped file"] = {}
        with self.assertRaises((KeyError,ValueError)):
            account["monitor"](bad,trace,row,"diagnostic")


if __name__ == "__main__":
    unittest.main()
