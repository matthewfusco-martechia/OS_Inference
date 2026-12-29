"""Pass the sealed directory as a positional argument. No writes to that directory."""
import copy
from pathlib import Path
import runpy
import sys
import unittest

MODULE = runpy.run_path(str(Path(__file__).with_name("check.py")))
M = MODULE["M"]


class TestPeak(unittest.TestCase):
    def test_bracket(self):
        w = MODULE["window"]
        self.assertFalse(w([(100, 9), (110, 9)], 90, 110)["covers_all_maxima"])
        self.assertFalse(w([(90, 9), (100, 9)], 90, 110)["covers_all_maxima"])
        self.assertTrue(w([(100, 9), (109, 9)], 90, 110)["covers_all_maxima"])
        self.assertIsNone(w([(100, 9)], 30, 40)["peak_bytes"])

    def test_fixed_panel(self):
        out = MODULE["check"](FOLDER)
        self.assertEqual(out["forced_ids"], 2048)
        self.assertEqual(out["unchanged_b_peak_hits"], 0)
        self.assertEqual(out["observed_overshoot_original_bytes"], 57_100_736)
        self.assertEqual([x["scope"] for x in out["jobs"]], ["chat", "chat", "a_after_chat", "b"])
        self.assertEqual([x["peak_occurrences"] for x in out["jobs"]], [1, 1, 3, 2])
        self.assertEqual(out["jobs"][-1]["peak_bytes"], 11_868_998_056)
        self.assertEqual(out["jobs"][-1]["kv_bytes"]["b_required"], 2430<<20)
        self.assertEqual(len(out["agent_failures"]), 3)
        self.assertFalse(out["release_qualified"] or out["allocation_credit"])

    def test_no_cross_credit(self):
        pins = (FOLDER, MODULE["PIN"], MODULE["SEAL"])
        r = M["sealed"](*pins)[2][-1]
        case = M["review"](pins)["cap_32k"]["cases"][-1]
        for index, key in [(2, "in_flight_bytes"), (3, "held_private_bytes"),
                           (3, "chat_reserve_bytes"), (4, "required_bytes")]:
            changed = copy.deepcopy(r)
            changed["row"]["admissions"][index][key] -= 1
            with self.assertRaises(ValueError):
                MODULE["live"](9, changed, case)
        changed = copy.deepcopy(r)
        changed["row"]["snapshots"][-1].pop("2")
        with self.assertRaises(ValueError):
            MODULE["live"](9, changed, case)

    def test_unlinked_inventory(self):
        with self.assertRaises(ValueError):
            M["sealed"](FOLDER, MODULE["PIN"], "0"*64)


if __name__ == "__main__":
    FOLDER = Path(sys.argv.pop(1))
    unittest.main()
