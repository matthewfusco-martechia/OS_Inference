"""CPU tests using three published records with invented sweep endpoints."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import runpy
import unittest


HERE = Path(__file__).resolve().parent
witness = runpy.run_path(str(HERE / "witness.py"))["witness"]
BASE = HERE.parents[1] / "docs/prefill/project-cycle2/evidence/rc-32704-01"
INDEX = "35be0132fc24f603a25101901b34755811039f45b706bbd65bbde21ab98074da"


def checked(path, pin):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("changed public test input")
    return json.loads(raw)


def marks(rec):
    return {m["point"]: m for m in rec["phases"]["marks"]}


class WitnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture = {}
        inventory = checked(BASE / "index.json", INDEX)["files"]
        for i in (5, 6, 9):
            f = f"{i:02}.json"
            rec = checked(BASE / "data" / f, inventory[f])
            starts = [round(s["seconds"] * 10**9) for s in rec["trace"]["samples"]]
            rec["sweep_ns"] = [[t - 20_000_000, t + 10_000] for t in starts]
            cls.fixture[i] = rec

    def test_parent_shapes_and_no_mutation(self):
        for i, original in self.fixture.items():
            rec = deepcopy(original)
            self.assertIs(witness(rec, i), True)
            self.assertEqual(original, rec)
            if i != 5:
                rec["row"]["tile" if i == 6 else "chunk_marks"] = {"other_checker": True}
                self.assertIs(witness(rec, i), True)
            with self.assertRaises(ValueError):
                witness(rec, 9 if i != 9 else 6)

    def test_reported_residual_and_lifetime(self):
        for i in (5, 6, 9):
            r = self.fixture[i]
            m = marks(r)
            self.assertEqual(m[12]["active"], 8)
            if i != 5:
                self.assertEqual(m[5]["active"] - m[4]["active"] -
                                 r["row"]["admissions"][2]["held_bytes"], 131072)
            for point in m:
                rec = deepcopy(r)
                marks(rec)[point]["active"] += 1
                with self.subTest(i=i, point=point), self.assertRaises(ValueError):
                    witness(rec, i)
        for i in (6, 9):
            r = deepcopy(self.fixture[i])
            for point in (5, 6):
                marks(r)[point]["active"] -= 256
            with self.assertRaises(ValueError):
                witness(r, i)

    def test_impossible_nested_phases(self):
        for i in (6, 9):
            original = self.fixture[i]
            offset = original["row"]["entry_offset_ns"]
            chat, a, b = original["row"]["turns"][:3]
            for point, t in ((5, a["start_ns"] - 1), (5, chat["start_ns"]),
                             (6, chat["end_ns"]), (6, a["first_ns"] + 1),
                             (7, a["end_ns"]), (8, b["start_ns"]), (9, b["end_ns"])):
                r = deepcopy(original)
                marks(r)[point]["offset_ns"] = offset + t
                with self.subTest(i=i, point=point, t=t), self.assertRaises(ValueError):
                    witness(r, i)
        r = deepcopy(self.fixture[9])
        r["row"]["turns"][-1]["first_ns"] = 1
        with self.assertRaises(ValueError):
            witness(r, 9)

    def test_clock_and_action(self):
        for i in (5, 6, 9):
            for change in ("phase", "turn", "done", "cap", "high", "extra"):
                r = deepcopy(self.fixture[i])
                row, m = r["row"], marks(r)
                if change == "phase":
                    r["phases"]["marks"].pop()
                elif change == "turn":
                    t = row["turns"][0]
                    t["first_ns"] = t["last_ns"]
                elif change == "done":
                    row["done_ns"] = m[12]["offset_ns"] - row["entry_offset_ns"]
                elif change == "cap":
                    m[1]["limit"] = 0
                elif change == "high":
                    m[13]["rss_high"] = 12 << 30
                else:
                    row["chunk_marks" if i == 6 else "tile"] = {}
                with self.subTest(i=i, change=change), self.assertRaises(ValueError):
                    witness(r, i)
        for index in (True, 5.0, 7, 8):
            with self.assertRaises(ValueError):
                witness(self.fixture[5], index)

    def test_sweep_bounds(self):
        original = self.fixture[9]
        t = round(original["trace"]["samples"][1]["seconds"] * 10**9)
        for span in ([t + 1000, t + 5000], [t - 5000, t - 1000]):
            r = deepcopy(original)
            r["sweep_ns"][1] = span
            self.assertIs(witness(r, 9), True)
        for span in ([0, t], [True, t], [t - 1.0, t], [t], [t, t], [t, t - 1],
                     [t + 1001, t + 5000], [t - 5000, t - 1001], [t, original["elapsed_ns"]],
                     [original["sweep_ns"][0][1], t]):
            r = deepcopy(original)
            r["sweep_ns"][1] = span
            with self.subTest(span=span), self.assertRaises(ValueError):
                witness(r, 9)

    def test_sweep_inventory(self):
        for change in ("absent", "short", "reverse", "nonfinite", "count", "poll"):
            r = deepcopy(self.fixture[6])
            if change == "absent":
                del r["sweep_ns"]
            elif change == "short":
                r["sweep_ns"].pop()
            elif change == "reverse":
                r["sweep_ns"].reverse()
            elif change == "nonfinite":
                r["trace"]["samples"][1]["seconds"] = float("nan")
            elif change == "count":
                r["trace"]["attempted"] += 1
            else:
                r["phases"]["poll_ns"] += 1
            with self.subTest(change=change), self.assertRaises(ValueError):
                witness(r, 6)

    def test_confirmed_exit_only(self):
        r = deepcopy(self.fixture[5])
        r["exit_poll"] = True
        trace = r["trace"]
        # Move the last successful observation earlier to leave a final poll interval.
        trace["samples"].pop()
        r["sweep_ns"].pop()
        trace["missed"] = [round((r["elapsed_ns"] - 10_000_000) / 1e9, 6)]
        self.assertIs(witness(r, 5), True)
        r["exit_poll"] = False
        with self.assertRaises(ValueError):
            witness(r, 5)
        r["exit_poll"] = True
        trace["missed"] = [round((marks(r)[13]["offset_ns"] - 5_000_000) / 1e9, 6)]
        with self.assertRaises(ValueError):
            witness(r, 5)


if __name__ == "__main__":
    unittest.main()
