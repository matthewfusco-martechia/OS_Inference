from pathlib import Path
import runpy
import unittest

D = Path(__file__).resolve().parent
R = runpy.run_path(str(D/"review.py"))
C = R["C"]
fixture = runpy.run_path(str(D.parent/"PrefixComparison/test_collect.py"))["fixture"]


class Digits:
    def decode(self, ids, **kw):
        return "".join(str(x-15) if 15 <= x <= 24 else " " if x == 220 else "?" for x in ids)


def worker():
    rows = fixture()
    for r in rows:
        r.update(setup_begin_ns=300000000, setup_end_ns=400000000, done_ns=17000000000,
                 memory=dict(peak_footprint_bytes=10 << 30, peak_resident_bytes=9 << 30,
                             peak_mlx_bytes=9 << 30), boundary=8191)
        for e in r["events"]:
            e.update(selected_bytes=46080*e["reused"])
        r["events"][1].update(processed=128)
        r["donor"].update(checked_ns=2200000000)
    return rows


def evaluate(r):
    return R["review"](r["index"], r, Digits(), r["samples"], 1, True)


class Worker(unittest.TestCase):
    def test_pair(self):
        self.assertEqual(R["fifo_anchors"](), [10, 12])
        rows = [evaluate(r) for r in worker()]
        self.assertEqual(len(C["collect"](rows)), 4)
        self.assertEqual(rows[0]["setup_ns"], 100000000)

    def test_cancel(self):
        r = worker()[1]
        r.update(index=7, cancelled=r["events"][0]["ids"][:4])
        evaluate(r)
        r["cancelled"].pop()
        with self.assertRaises(ValueError):
            evaluate(r)

    def test_mutation(self):
        for f in [lambda r: r.update(boundary=2048), lambda r: r["events"][0].update(processed=8192),
                  lambda r: r["events"][1]["ids"].pop(), lambda r: r["samples"].pop(3),
                  lambda r: r["memory"].update(peak_resident_bytes=12 << 30)]:
            r = worker()[1]
            f(r)
            with self.assertRaises(ValueError):
                evaluate(r)

    def test_negative_controls(self):
        for i in (4, 5, 6):
            r = worker()[0]
            r.update(index=i)
            del r["donor"]
            r["events"].pop()
            n, role = R["ROLES"][i]
            event = r["events"][0]
            fresh = C["references"]()["fresh_only"][i-4]
            event.update(case=role, length=n, prompt_sha256=fresh["prompt"], processed=n,
                         active_tokens=n+27, tail_bytes=((n+575)//512)*512*46080)
            event["ids"][0] = 18
            self.assertFalse(evaluate(r)["events"][0]["exact"])
            event["reused"] = 6144
            with self.assertRaises(ValueError):
                evaluate(r)


if __name__ == "__main__":
    unittest.main()
