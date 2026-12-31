import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from plan import plan, compare, service


class TestPlan(unittest.TestCase):
    def test_coverage(self):
        for n, expected, scores in [(8192, [6144, 2048, 0, 6144], [True, None, None, True]),
                                    (32704, [30660, 14308, 0, 30660], [True, False, None, False])]:
            cases = plan(n)["cases"]
            self.assertEqual([c["expected_rows"] for c in cases], expected)
            self.assertEqual([c["reference"] and c["reference"]["exact"] for c in cases], scores)
            for c in cases:
                if not c["reference"] or not c["reference"]["exact"]:
                    with self.assertRaisesRegex(ValueError, "historical"):
                        compare(plan(n), c, [])

    def test_mutations(self):
        for n in (8192, 32704):
            p = plan(n)
            c = p["cases"][0]
            rows = [dict(c["reference"], mode=m, role=c["role"], prompt=c["prompt"],
                         checkpoint=p["checkpoint"], donor=p["donor"], isolated=True, guards=True,
                         grant=p["grant"], reused=hit, processed=n-hit, startup=1, peak=2,
                         reserved=p["limit"], first_ns=5, complete_ns=10)
                    for m in c["order"] for hit in [p["grant"] if m == "auto" else 0]]
            compare(p, c, rows)
            for k, v in dict(mode="fresh", role="foreign_scope", grant=0, reused=0, startup=None,
                             peak=p["ceiling"], reserved=p["limit"]+1, isolated=False,
                             guards=False, state="bad", active=n, exact=False, complete_ns=4,
                             ids=[0]+rows[1]["ids"][1:]).items():
                with self.subTest(k=k), self.assertRaises(ValueError):
                    compare(p, c, [rows[0], dict(rows[1], **{k: v}), *rows[2:]])

    def test_service(self):
        ref = plan(8192)["cases"][0]["reference"]
        cancel = dict(ids=ref["ids"][:4], retired=True, published=False)
        service(ref, cancel, ref, 100, 110)
        for change, ratio in [({}, 111), (dict(retired=False), 100), (dict(published=True), 100),
                              (dict(ids=ref["ids"][:3]), 100)]:
            with self.assertRaises(ValueError):
                service(ref, dict(cancel, **change), ref, 100, ratio)


if __name__ == "__main__":
    unittest.main()
