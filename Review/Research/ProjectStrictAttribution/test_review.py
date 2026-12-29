"""Closed public replay and synthetic adversarial cases, without model or tokenizer."""
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

R = runpy.run_path(str(Path(__file__).with_name("review.py")))
K, G, BASE, ORDER, SS = (R[k] for k in ("K", "G", "BASE", "ORDER", "SHARED"))
grade, Ledger = R["classify"], R["Ledger"]
P = "c"*64
GOLD = {"one": "123456", "two": "234567", "three": "345678"}


def ids(*words, stop=151645):
    data = [220 if c == " " else int(c)+15 for c in " ".join(words)]
    return (data + ([] if stop is None else [stop]) + [220]*64)[:64]


class Attribution(unittest.TestCase):
    def test_pinned_replay(self):
        doc = R["review"]()
        self.assertEqual([doc["unique_demands"], doc["affected_demands"]], [12,8])
        self.assertEqual(doc["paired"][G]["exact_stopped"], 4)
        self.assertEqual(doc["paired"][K]["exact_stopped"], 8)
        self.assertEqual(doc["paired_outcomes"]["loss"], [])
        self.assertEqual(doc["observed"][G]["lost_position"], dict(filtered=13, elsewhere=6, absent=17))
        self.assertEqual([r["name"] for r in doc["failures"] if r["status"]=="last_only"], ["archive_logbook"])
        self.assertEqual(sum(r["missing_slot"] for r in doc["failures"]), 7)
        self.assertEqual(doc["coverage"], dict(solo_forced=54,service_forced=16,solo_natural=4,service_natural=24))
        with patch.dict(R["INDEX"], {BASE: "9"*64}):
            with self.assertRaisesRegex(ValueError, "unregistered"):
                R["review"]()

    def test_displaced_is_not_final_only(self):
        proper = grade(ids("123456","234567"), GOLD)
        wrong = grade(ids("123456","345678"), GOLD)
        self.assertEqual((proper["status"], proper["final"]), ("last_only","absent"))
        self.assertEqual((wrong["status"], wrong["final"]), ("identity_or_order","earlier"))
        self.assertEqual((proper["stop_index"], wrong["stop_index"]), (13,13))
        self.assertEqual(wrong["first_canonical_difference"], 7)

    def test_malformed_does_not_shift_raw_slot_or_grant_substring(self):
        bad = grade(ids("1234567","234567","345678"), GOLD)
        self.assertEqual(bad["status"], "malformed")
        self.assertFalse(any(bad["fields"].values()))
        self.assertEqual(bad["raw"], dict(one=False,two=True,three=True))
        self.assertEqual(bad["present"], bad["raw"])
        lit = grade(ids("123457","234567","345678"),GOLD)
        self.assertEqual(lit["status"], "other_literal")
        self.assertEqual(lit["first_canonical_difference"], 5)
        self.assertTrue(lit["format_ok"])

    def test_format_and_actual_stop(self):
        raw = ids(*GOLD.values(),stop=None)
        capped = grade(raw,GOLD)
        self.assertTrue(capped["strict"])
        self.assertEqual(capped["status"], "cap")
        self.assertEqual(R["totals"]([capped])["exact_stopped"], 0)
        self.assertEqual(grade([39087,271]+raw[:20]+[151645]+[220]*41,GOLD)["status"],"grammar_only")
        for bad in (raw[:-1], [True]+raw[1:], [8888]+raw[1:]):
            with self.assertRaises(ValueError):
                grade(bad,GOLD)

    def test_post_stop_tail_cannot_gain_or_drift(self):
        a = ids("123456","234567",stop=151643)
        b = a[:]
        b[14:20] = ids("345678")[:6]
        self.assertEqual(grade(a,GOLD),grade(b,GOLD))
        ledger = Ledger()
        ledger.add(P, "d", K, a, BASE, anchor=GOLD)
        with self.assertRaises(ValueError):
            ledger.add(P,"d",K,b,ORDER)
        ledger.add(P,"d",K,b[:14],SS,natural=True,state="4"*64)
        with self.assertRaises(ValueError):
            ledger.add(P,"d",K,b[:15],SS,natural=True,state="4"*64)

    def test_identity_and_history_layers(self):
        a, ledger = ids(*GOLD.values()), Ledger()
        ledger.add(P,"d",K,a,BASE,anchor=GOLD)
        ledger.add(P,"d",K,a,ORDER,anchor=GOLD)
        self.assertEqual(len(ledger.cases),1)
        for source in ("schema-01","matched-history","cross-history","ac-current"):
            with self.assertRaises(ValueError):
                ledger.add(P,"d",K,a,source)
        with self.assertRaises(ValueError):
            ledger.add(P,"d",K,a,ORDER,anchor=dict(reversed(list(GOLD.items()))))
        with self.assertRaises(ValueError):
            ledger.add("a"*64,"d",K,a,SS,state="f"*64)
        with self.assertRaises(ValueError):
            ledger.add(P,"d",G,a,BASE)
        ledger.add(P,"d",K,a,SS,state="f"*64)
        ledger.add(P,"d",K,a[:21],SS,natural=True,state="a"*64)
        with self.assertRaises(ValueError):
            ledger.add(P,"d",K,a,SS,state="a"*64)


if __name__ == "__main__":
    unittest.main()
