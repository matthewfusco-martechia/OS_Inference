"""CPU only. The optional --parent checks the generated Metal in memory."""
from argparse import ArgumentParser
from copy import deepcopy
import json
from pathlib import Path
import runpy
import tempfile
import unittest

p = runpy.run_path(str(Path(__file__).with_name("probe.py")))
base = p["base"]
STAGE = "976783f14c2f24bca5dbd45a41c48c631f6e3306894ba42636d2d6eab402d44e"
PARENT = None


def synthetic():
    cases = deepcopy(p["palette"]["PROOFS"])
    for case in cases:
        for series in case["times"].values():
            for sample in series:
                sample[1] = 9000 if sample[0] else 10000
                sample[2] = 4096
    return cases


def record(root, rows):
    out = root / "records"
    out.mkdir()
    plan = p["encode"](p["layout"]("1" * 64))
    pin = p["digest"](plan)
    raw = b"".join(json.dumps(row).encode() + b"\n" for row in rows)
    clock = dict(start_power="AC Power", end_power="AC Power", registration=pin,
                 elapsed_ns=10000000, wall_ns=10000000, samples_sha256=p["digest"](raw), swapouts=0)
    (out / "plan.json").write_bytes(plan)
    (out / "samples.jsonl").write_bytes(raw)
    (out / "clock.json").write_bytes(p["encode"](clock))
    return pin


def replay(rows):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        return p["replay"](root, record(root, rows))


def set_primary(row, new):
    for i, sample in enumerate(row["times"]["all"]):
        if sample[0]:
            sample[1] = new(i) if callable(new) else new


class Geometry(unittest.TestCase):
    def test_loader(self):
        # Compare the exact symbolic source of each of 4096 BF16 slots
        # against the 128-lane loader. Include the fused 32+32 split and
        # independently check both ends and midpoint of the K span.
        for k, n, fused in [(5120, 17408, False), (5120, 17408, True), (17408, 5120, False)]:
            cols = 32 if fused else 64
            for col0 in (0, n - cols):
                for k0 in (0, k//2, k-64):
                    def tile(special):
                        words = 8 if special else 4
                        result = {}
                        scales = []
                        for g in (range(4, 6) if special else range(4)):
                            upper = int(fused and (g == 5 if special else g >= 2))
                            local = (0 if fused else g & 1) if special else (g & 1 if fused else g)
                            for lane in range(32):
                                row, word = divmod((32 * local + lane) * words, 8)
                                ch = col0 + row
                                self.assertLess(ch, n)
                                scale = (upper, ch * (k//64) + k0//64)
                                scales.append(scale)
                                start = ch * (k//8) + k0//8 + word
                                self.assertLessEqual(start + words, n*k//8)
                                for i in range(8*words):
                                    dst = (upper*32 + row)*72 + 8*word + i
                                    self.assertNotIn(dst, result)
                                    result[dst] = (scale, start + i//8, i%8)
                        self.assertEqual(len(scales), 64 if special else 128)
                        self.assertEqual(len(set(scales)), 64)
                        return result

                    actual = tile(True)
                    self.assertEqual(actual, tile(False))
                    self.assertEqual(set(actual), {r*72+j for r in range(64) for j in range(64)})
                    for offset, value in actual.items():
                        r, j = divmod(offset, 72)
                        channel = col0 + (r % cols)
                        pos = channel*k + k0 + j
                        self.assertEqual(value, ((r//cols, pos//64), pos//8, pos%8))

    def test_barriers(self):
        # At a barrier the next panel is complete, and only the previous
        # bank can now be overwritten. Test both possible arrival orders.
        for k in (5120, 17408):
            for readers_first in (True, False):
                banks, ready, seen = [0, None], 64, []
                for step, current in enumerate(range(0, k, 64)):
                    for read in (readers_first, not readers_first):
                        if read:
                            self.assertEqual(banks[step & 1], current)
                            seen.extend(range(current, current + 64, 16))
                        elif current + 64 < k:
                            self.assertEqual(ready, current + 64)
                            banks[(step + 1) & 1] = ready
                            ready = current + 128 if current + 128 < k else None
                self.assertIsNone(ready)
                self.assertEqual(seen, list(range(0, k, 16)))

    def test_grid(self):
        for n, cols in ((5120, 64), (17408, 64), (17408, 32)):
            blocks = []
            for y in range(32):
                for x in range(n//cols):
                    ix = x + n//cols * (y & 3)
                    blocks.append((ix//4, (y & ~3) + (ix & 3)))
            self.assertEqual(sorted(blocks), [(x, y) for x in range(n//cols) for y in range(32)])
        for m in (2048, 2047, 2044, 2043):
            rows = []
            for y in range(0, 2048, 64):
                left = min(64, m-y)
                for g in range(6):
                    start = 16*(g & 3)
                    count = 0 if g >= 4 else min(16, left-start)
                    rows.extend(range(y + start, y + start + count))
                    self.assertLess(y + min(start+15, left-1), m)
            self.assertEqual(rows, list(range(m)))

    def test_registration(self):
        self.assertEqual(p["digest"](p["encode"](p["manifest"]())), STAGE)
        self.assertEqual(p["run"].__globals__["PROBE"], "producersprobe")
        self.assertEqual(p["run"].__globals__["inputs"].__globals__["generated"], p["generated"])
        self.assertEqual(p["palette"]["run"].__globals__["PROBE"], "paletteprobe")
        self.assertEqual(base["run"].__globals__["PROBE"], "devicematrix")
        self.assertEqual(p["manifest"]()["staged"]["Bench.swift"],
                         base["manifest"]()["staged"]["Bench.swift"])
        self.assertEqual(p["layout"]("1"*64)["order"], [0, 1, 0, 1, 1, 0, 1, 0, 0, 1])
        swift = p["adapter"]().decode()
        for fragment in ("let threads = control ? 128 : 192", "grid: (n/64*threads,32,1)",
                         "n/32*192,32,1), threadGroup: (192,", "72,64,64,4> loader",
                         "audit ? ProducerSource.audit : ProducerSource.fused",
                         'control ? "qmm_t_nax_staged_impl" : "oscilla_producer_single"'):
            self.assertIn(fragment, swift)

    def test_real_source(self):
        if PARENT is None:
            self.skipTest("Use --parent for pinned private Swift source verification")
        files = p["generated"](PARENT)
        self.assertEqual(p["digest"](files["manifest.json"]), STAGE)
        for name, pin in base["CONTROL"].items():
            self.assertEqual(p["digest"](files[name]), pin)
        vector = p["literal"](files["M5PackedSource.swift"], "vector")
        start = vector.index("METAL_FUNC void qmm_t_nax_staged_impl(")
        ordered = vector[start:vector.index("\n}", start) + 2]
        helper = p["literal"](files["M5UnifiedFusionSource.swift"], "helper")
        for key, control in (("single", ordered), ("fused", helper)):
            text = p["literal"](files["ProducerSource.swift"], key)
            self.assertEqual(text.count("threadgroup_barrier("), 2)
            self.assertIn("is_loader_group && more", text)
            self.assertIn("const int rows = is_loader_group ? 0", text)
            self.assertIn("2 * SIMD_SIZE,", text)
            self.assertIn("simd_gid == 5u" if key == "fused" else "simd_gid & 1u,", text)
            at = "const int kn = more ?"
            finish = "    if (more) {\n      loader_w.store("
            # Same activation prefetches, K16 update, output and tail paths.
            self.assertEqual(control[control.index(at):control.index(finish)],
                             text[text.index(at):text.rindex("    threadgroup_barrier(")])
            self.assertEqual(control[control.index("  if (rows <= 0)"):],
                             text[text.index("  if (rows <= 0)"):])
            self.assertLess(text.rindex("loader_w.store("), text.index(at))
        self.assertIn("gateAudit.store_rows", p["literal"](files["ProducerSource.swift"], "audit"))


class Decision(unittest.TestCase):
    def test_numeric_boundaries(self):
        for short, long, winners in [(9551, 9381, [8192, 32704]), (9552, 9381, [32704]),
                                     (9551, 9382, [8192]), (9552, 9382, [])]:
            rows = synthetic()
            for row in rows:
                set_primary(row, short if row["m"] >= 2047 else long)
            result = replay(rows)
            self.assertEqual(result["advance_lengths"], winners)
            self.assertEqual(result["advance_primary"], bool(winners))
            self.assertTrue(result["all_exact"])
            self.assertEqual(result["checked_warm_and_measured_outputs"], 480)
            self.assertFalse(result["eligible_for_release"])
            self.assertTrue(result["lengths"]["32704"]["stats"]["block"]["clears_threshold"])

    def test_bad_order_or_growth(self):
        for what in ("order", "growth", "zero", "full", "wins"):
            rows = synthetic()
            for r in rows:
                if r["m"] < 2047:
                    continue
                if what == "order":
                    set_primary(r, lambda i: 7500 if i in (3, 9) else 10001)
                elif what == "growth":
                    r["times"]["all"][1][2] += 1
                elif what == "zero":
                    r["times"]["all"][2][2] = 0
                else:
                    lose = ((r["layer"] != 0 and r["m"] == 2048) if what == "full"
                            else r["m"] == 2047)
                    set_primary(r, 10001 if lose else 7000)
            result = replay(rows)
            self.assertEqual(result["advance_lengths"], [32704], what)
            self.assertTrue(result["lengths"]["8192"]["stats"]["all"]["clears_block_minimum"])

    def test_global_exactness(self):
        rows = synthetic()
        rows[0]["down_errors"][0] = 1
        with self.assertRaises(ValueError):
            replay(rows)
        for role in ("all", "down"):
            del rows[0]["times"][role]
        result = replay(rows)
        self.assertFalse(result["primary_exact"])
        self.assertEqual(result["advance_lengths"], [])
        self.assertFalse(result["lengths"]["32704"]["passed"])

    def test_receipt_and_registration(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pin = record(root, synthetic())
            result = p["replay"](root, pin)
            self.assertEqual(p["replay"](root, pin, result["evidence_sha256"]), result)
            with self.assertRaises(ValueError):
                p["replay"](root, pin, "1"*64)
            clock = root / "records" / "clock.json"
            before = json.loads(clock.read_bytes())
            for k, v in (("swapouts", 1), ("start_power", "Battery Power"), ("wall_ns", 10**9),
                         ("elapsed_ns", 30), ("samples_sha256", "f"*64)):
                clock.write_bytes(p["encode"](dict(before, **{k: v})))
                with self.assertRaises(ValueError):
                    p["replay"](root, pin)
            plan = root / "records" / "plan.json"
            forged = json.loads(plan.read_bytes())
            forged["minimum_saved_basis_points"]["32704"] = 618
            plan.write_bytes(p["encode"](forged))
            replacement = p["digest"](plan.read_bytes())
            clock.write_bytes(p["encode"](dict(before, registration=replacement)))
            with self.assertRaises(ValueError):
                p["replay"](root, replacement)

    def test_bad_records(self):
        for edit in (lambda r: r["refs"].__setitem__(1, "a"*64),
                     lambda r: r["weights"].reverse(),
                     lambda r: r.__setitem__("timed_errors", False),
                     lambda r: r["times"]["all"][2].__setitem__(0, 1),
                     lambda r: r["times"]["block"].pop(),
                     lambda r: r["producer_errors"].__setitem__(0, 1),
                     lambda r: r["expansion_errors"].__setitem__(0, 1)):
            rows = synthetic()
            edit(rows[0])
            with self.assertRaises(ValueError):
                replay(rows)
        with self.assertRaises(ValueError):
            replay(synthetic()[:-1])


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--parent", type=Path)
    PARENT = ap.parse_args().parent
    unittest.main(argv=["test_probe.py"])
