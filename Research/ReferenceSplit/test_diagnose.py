import copy
from pathlib import Path
import runpy
import unittest

D = runpy.run_path(str(Path(__file__).resolve().with_name("diagnose.py")))


class TestSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ref = D["load"]()
        cls.raw, cls.gold = cls.ref["fixture"](16)
        cls.x, cls.w = D["operands"](cls.raw)
        cls.block = D["wire"](D["product"](D["compact"](cls.x), D["compact"](cls.w)))
        cls.observed = D["record"](D["HERE"] / "observed.json", D["RECORD"])

    def test_reproduction(self):
        self.assertEqual(D["replay"](), dict(output_sha256=D["SPLIT"], reconstructed=512,
                         incorrect=512, shared_values=0, opposite_signs=231, paired_entries=128,
                         rank_full=16, rank_split=8, sampled_resident_max=67289688,
                         disposition="reject"))

    def test_first_pair(self):
        block = D["product"](D["compact"](self.x), D["compact"](self.w))
        full = D["product"](self.x, self.w)
        self.assertEqual((block[0][0], block[8][8], full[0][0]), (255678, 297852, 553530))

    def test_alternate_indexing(self):
        # Independent address expression for each of the four 8-column groups.
        out = []
        for i in range(16):
            row = []
            for j in range(32):
                row.append(sum(self.x[i & 7][k + ((i & 8) >> 2)] *
                               self.w[(j & 7) | ((j & 16) >> 1)][k + ((j & 8) >> 2)]
                               for k in (0, 1, 4, 5, 8, 9, 12, 13)))
            out.append(row)
        self.assertEqual(D["wire"](out), self.block)

    def test_omitted_rows(self):
        for orig in (self.x, self.w):
            changed = copy.deepcopy(orig)
            for row in changed[len(orig)//2:]:
                row[:] = [0] * len(row)
            self.assertEqual(D["compact"](orig), D["compact"](changed))
            changed[0][3] += 1
            self.assertNotEqual(D["compact"](orig), D["compact"](changed))

    def test_never_qualifies(self):
        with self.assertRaisesRegex(ValueError, "K16 arithmetic"):
            self.ref["require_previous"](5120, self.block, D["SPLIT"])

    def test_mutated_output(self):
        for candidate in (self.gold, self.block[:-1], self.block[:-1] + bytes([self.block[-1] ^ 1])):
            with self.assertRaises(ValueError):
                D["verify_observation"](self.observed, self.ref, candidate, self.gold)

    def test_reject_inconsistencies(self):
        for section, field, val in (
            ("completed", "contained", False), ("completed", "lock_released", False),
            ("completed", "swap_delta_pages", [4, 0]), ("completed", "cpu_idle_percent", [[64,99]]*4),
            ("completed", "gpu_busy_percent", [1,1,16,1]), ("completed", "events_ns", []),
            ("completed", "samples_us_resident_wired_mapped_compressed", []),
            ("completed", "exits", dict(self.observed["completed"]["exits"], arithmetic_verifier=0)),
            ("first_attempt", "arithmetic", "pass"), ("first_attempt", "terminal_swap", [0, 0]),
            ("arithmetic", "different_words", 511), ("decision", "k5120", "allowed"),
            ("decision", "mixed_timing", True), ("decision", "service", True),
            ("compiler", "mode", "runtime"), ("hardware", "shape", [16, 32, 5120])):
            with self.subTest(section=section, field=field):
                bad = copy.deepcopy(self.observed)
                bad[section][field] = val
                with self.assertRaises(ValueError):
                    D["verify_observation"](bad, self.ref, self.block, self.gold)

    def test_rank(self):
        self.assertEqual(D["rank"]([[0, 0], [0, 0]]), 0)
        self.assertEqual(D["rank"]([[0, 1], [1, 0], [4, 1]]), 2)
        self.assertEqual(D["rank"]([[2, 3], [4, 6]]), 1)


if __name__ == "__main__":
    unittest.main()
