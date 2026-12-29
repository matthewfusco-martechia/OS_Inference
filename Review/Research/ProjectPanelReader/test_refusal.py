"""Test the measured decision and try to make an ineligible panel look valid."""
from copy import deepcopy
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
P = runpy.run_path(str(HERE/"refusal.py"))
PUBLIC = HERE.parents[1]/"docs/prefill/project-cycle2/evidence/matrix-plan-01/data"


class TestRefusal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = (PUBLIC/"records/samples.jsonl").read_bytes()
        cls.data = [json.loads(line) for line in cls.raw.splitlines()[1:]]
        cls.checked = P["P"]["replay"](PUBLIC,P["PIN"],P["EVIDENCE"])

    def test_observed(self):
        r = P["replay"](PUBLIC)
        self.assertTrue(r["exact_operator"])
        self.assertFalse(r["stage_allowed"] or r["reader_measured"])
        self.assertEqual(r["disposition"],"retire_k64")
        for k,loss,minimum in (("8192",49.9729,31.1366),("32704",46.855,31.8268)):
            v = r["lengths"][k]
            self.assertEqual(v["all_roles"]["extra_time_pct"],loss)
            self.assertEqual(v["rate_for_gate_tops"],minimum)
            for key in ("all_roles","ffn_only"):
                self.assertEqual(v[key]["shape_wins"],0)
                for order in ("ab_ns","ba_ns"):
                    a,b = v[key][order]
                    self.assertLess(a,b)

    def test_missing_layer(self):
        with self.assertRaises(ValueError):
            P["totals"](self.data[1:],2048,3,"all")

    def test_order_labels(self):
        bad = deepcopy(self.data)
        row = next(x for x in bad if x["m"]==2044)
        row["times"]["ffn"][2][0] = 1
        with self.assertRaises(ValueError):
            P["totals"](bad,2044,15,"ffn")

    def test_false_win(self):
        bad = deepcopy(self.data)
        row = next(x for x in bad if x["m"]==2048)
        for x in row["times"]["all"]:
            if x[0]==1:
                x[1] = 1
        with self.assertRaises(ValueError):
            P["totals"](bad,2048,3,"all")

    def test_warmup_never_enters_median(self):
        bad = deepcopy(self.data)
        for row in bad:
            row["times"]["all"][0][1] = 10**15
        self.assertEqual(P["totals"](self.data,2044,15,"all"),P["totals"](bad,2044,15,"all"))

    def test_changed_seal(self):
        with TemporaryDirectory() as temp:
            dst = Path(temp).resolve()/"records"
            dst.mkdir()
            for f in (PUBLIC/"records").iterdir():
                (dst/f.name).write_bytes(f.read_bytes())
            (dst/"samples.jsonl").write_bytes(self.raw+b"\n")
            with self.assertRaises(ValueError):
                P["replay"](dst.parent)

    def test_conflicting_gates(self):
        for key in ("reader_test_authorized","review_only_if_both_pass","all_exact"):
            with patch.dict(P["P"],replay=lambda *_:dict(self.checked,**{key:not self.checked[key]})):
                with self.assertRaises(ValueError):
                    P["replay"](PUBLIC)

    def test_per_length_threshold(self):
        for key in ("8192","32704"):
            changed = deepcopy(self.checked)
            changed["lengths"][key]["minimum_bps"] -= 1
            with patch.dict(P["P"],replay=lambda *_:changed):
                with self.assertRaises(ValueError):
                    P["replay"](PUBLIC)


if __name__=="__main__":
    unittest.main()
