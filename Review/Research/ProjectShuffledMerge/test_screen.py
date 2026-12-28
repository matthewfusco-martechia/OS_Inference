"""CPU-only symbolic lane, source, registration and replay checks. No files written."""
from argparse import ArgumentParser
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
D = runpy.run_path(str(HERE / "screen.py"))
G, P, digest, encode, parse = [D[k] for k in ("G", "P", "digest", "encode", "parse")]
PRIOR = HERE.parents[1] / "docs/prefill/project-cycle2/evidence/merge-01/data"
ORIGINAL = (PRIOR / "records/samples.json").read_bytes()


def mock(saving=100000):
    # Retain the pinned stock witnesses. All timings are synthetic and stay in memory.
    d = parse(ORIGINAL)
    d["sources"] = D["METAL"].copy()
    for row in d["rows"]:
        row["times"] = [[a, 500000 - saving * a, 800000] for a in P["ORDER"]]
    return d


class Test(unittest.TestCase):
    def test_parent_and_source(self):
        self.assertEqual(digest(ORIGINAL), "7bd0815dedfd9292889de89ffdc9fdd8cd0dd937c4ed532b4c707046a133d032")
        old = P["replay"](PRIOR, "05e2fb9894c2131cb79e045f1d41bf159c9fe7e38f2efb1d7acbecc36836acd8",
                          "a3a5065d0acfcc3d5cec5bdd555252948363463ee27e20fdd9256c5006688e83")
        self.assertFalse(old["allow_full_comparison"])
        self.assertAlmostEqual(old["saved_batch_us"], 70.69013492063493)
        self.assertEqual(P["ORDER"], [0,1,1,0,1,0,0,1,1,0,0,1,0,1,1,0])
        if not ENGINE:
            self.skipTest("supply --engine for in-memory shader extraction")
        data, orig = G["files"](ENGINE), G["B"]["files"](ENGINE)
        self.assertEqual(digest(G["manifest"](data)), D["STAGE"])
        for name in ("stock.metal", "config.h", "build.sh"):
            self.assertEqual(data[name], orig[name])
        host = data["probe.mm"].decode().replace(G["NEW"], G["OLD"]).replace("shuffled.metal", "planes.metal")
        self.assertEqual(host.encode(), orig["probe.mm"])
        old, alt = orig["planes.metal"].decode(), data["shuffled.metal"].decode()
        self.assertEqual(alt.count("simd_shuffle(lane_factor, static_cast<ushort>(simd_gid))"), 1)
        self.assertEqual(alt.count("fast::exp("), 1)
        self.assertEqual(alt.count("sum_exp_score = simd_sum("), 1)
        self.assertIn(alt, data["opt-in.diff"].decode().replace("\n+", "\n"))
        pivot = "max_score = simd_max(max_score);"
        self.assertEqual(old.split(pivot)[0], alt.split(pivot)[0].replace(G["NEW"], G["OLD"]))
        self.assertEqual(old.split("outputs[i * PLANE", 1)[1],
                         alt.split("outputs[i * PLANE", 1)[1].replace(G["NEW"], G["OLD"]))
        with self.assertRaises(ValueError):
            G["shuffle"](old.replace("maxs[simd_gid]", "maxs[simd_lid]"))
        # Model registration entirely in memory.
        root = Path("virtual")
        virtual = data | {"manifest.json": G["manifest"](data), "bench": b"test only"}
        getter = lambda p: virtual[p.name] if p.parent == root else D["get"](p)
        with patch.dict(D["registration"].__globals__, get=getter):
            self.assertEqual(D["registration"](root), D["plan"](digest(virtual["bench"])))
            virtual["stock.metal"] += b" "
            with self.assertRaises(ValueError):
                D["registration"](root)

    def test_ordered_terms(self):
        # Model every denominator and every per-channel numerator as an ordered
        # list of (index of exp input, index of multiplied term) before simd_sum.
        rounds = [list(range(i, i + 32)) for i in range(0, 256, 32)]
        for lane in range(32):
            den = [(r[lane], r[lane]) for r in rounds]
            self.assertEqual(den, [(i, i) for i in range(lane, 256, 32)])
            for group in range(32):
                for c in range(4):
                    offset = 4 * lane + c
                    stock = [(i, i * 128 + offset) for i in range(group, 256, 32)]
                    shuffled = [(r[group], (group + b * 32) * 128 + offset) for b, r in enumerate(rounds)]
                    self.assertEqual(stock, shuffled)

    def test_unchanged_gate(self):
        self.assertTrue(D["analyze"](mock())["allow_full_comparison"])
        self.assertFalse(D["analyze"](mock(99999))["allow_full_comparison"])
        a = mock(180000)
        for row in a["rows"]:
            for i in range(0, 16, 2):
                if row["times"][i][0]:
                    row["times"][i][1] = 510000
        self.assertFalse(D["analyze"](a)["allow_full_comparison"])
        for change in (lambda x: x["rows"].pop(), lambda x: x.update(sources=P["METAL"]),
                       lambda x: x["rows"][0]["input"].__setitem__(2, "b"*64),
                       lambda x: x["rows"][0].update(oracle="a"*64),
                       lambda x: x["rows"][0].update(words=0),
                       lambda x: x["rows"][0]["times"][0].__setitem__(0, 1)):
            bad = mock()
            change(bad)
            with self.assertRaises(ValueError):
                D["analyze"](bad)

    def test_receipt(self):
        binary = "1" * 64
        p = D["plan"](binary)
        self.assertEqual(parse(p)["gate"], parse(P["plan"](binary))["gate"])
        source = encode(mock(95000))
        clock = dict(elapsed_ns=2_000_000_000, wall_ns=2_000_000_000, power=["AC Power"]*2,
                     swapouts=0, pin=digest(p), samples=digest(source))
        virtual = {"plan.json": p, "samples.json": source, "clock.json": encode(clock)}
        def replay():
            stamp = digest(encode({k: digest(v) for k, v in virtual.items()}))
            return D["replay"](Path("virtual"), digest(virtual["plan.json"]), stamp)
        with patch.object(Path, "iterdir", lambda x: (x / k for k in virtual)), \
             patch.dict(D["replay"].__globals__, get=lambda p: virtual[p.name]):
            self.assertFalse(replay()["allow_full_comparison"])
            virtual["clock.json"] = encode(dict(clock, swapouts=1))
            with self.assertRaises(ValueError):
                replay()
            virtual["plan.json"] = P["plan"](binary)
            virtual["clock.json"] = encode(dict(clock, pin=digest(virtual["plan.json"])))
            with self.assertRaises(ValueError):
                replay()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path)
    ENGINE = parser.parse_args().engine
    unittest.main(argv=["test_screen.py", "-v"])
