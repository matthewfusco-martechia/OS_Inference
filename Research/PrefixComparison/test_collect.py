from copy import deepcopy
from pathlib import Path
import runpy
import unittest

here = Path(__file__).resolve().parent
api = runpy.run_path(str(here/"collect.py"))
sample = runpy.run_path(str(here.parent/"StartupFootprint/test_check.py"))["sample"]


def fixture():
    spec = api["P"]["plan"](8192)
    rows = []
    for i, mode in enumerate(spec["cases"][0]["order"]):
        hit = 6144 if mode == "auto" else 0
        b, c = api["control"](6), api["control"](7)
        shift = b["arrival_ns"] + 250_000_000 - c["arrival_ns"]
        for key in ("arrival_ns", "first_ns", "last_ns", "visible_ns", "end_ns"):
            c[key] += shift
        c["token_times_ns"] = [t+shift for t in c["token_times_ns"]]
        tail = (8704-hit)*46080
        b.update(exact=True, reused=hit, reuse_enabled=bool(hit), processed=8192-hit,
                 tail_bytes=tail)
        c.update(exact=True, tail_bytes=512*46080)
        donor = dict(prompt=spec["donor"], verified=True, digest="a"*64,
                     bytes=api["DONOR"], begin_ns=10**9, end_ns=2*10**9)
        rows.append(dict(index=i, mode=mode, donor=donor, events=[b, c], isolated=True,
                         checkpoint=spec["checkpoint"], guards=True, lifetime_peak=10 << 30,
                         grant=6144, reserved=api["DONOR"]+tail+spec["reserve"],
                         samples=[dict(sample(9 << 30), seconds=t+.2) for t in range(18)]))
    return rows


class Adapter(unittest.TestCase):
    def test_references(self):
        refs = api["references"]()
        self.assertEqual([(r["n"], r["role"]) for r in refs["fresh_only"]],
                         [(8192, "edit_before"), (8192, "foreign_scope"), (32704, "foreign_scope")])
        self.assertEqual(refs["held"], [(32704, "edit_before"), (32704, "agent_a")])

    def test_collection(self):
        rows = fixture()
        out = api["collect"](rows)
        self.assertEqual(out[0]["reserved_bytes"], 802160640)
        self.assertEqual(out[1]["reserved_bytes"], 519045120)
        self.assertEqual(out[0]["peak_bytes"], 10 << 30)
        self.assertEqual(out[0]["donor_ns"], 10**9)
        for role, event in zip(("agent_ns", "chat_ns"), rows[0]["events"]):
            for measure, clock in [("visible", "visible_ns"), ("complete", "end_ns"), ("stop", "last_ns")]:
                self.assertEqual(out[0][role][measure], event[clock]-event["arrival_ns"])

    def test_refusal(self):
        base = fixture()
        for change in [lambda x: x.update(reserved=x["reserved"]-api["DONOR"]),
                       lambda x: x.update(lifetime_peak=12 << 30),
                       lambda x: x["donor"].update(digest="0"*64),
                       lambda x: x["samples"].pop(3),
                       lambda x: x["samples"][0]["rows"].pop("mapped file"),
                       lambda x: x["events"][1].update(exact=False),
                       lambda x: x["events"][1].update(visible_ns=1),
                       lambda x: x["events"][0].update(cache_sha256="bad"),
                       lambda x: x["events"][0].update(reused=0)]:
            rows = deepcopy(base)
            change(rows[1])
            with self.assertRaises(ValueError):
                api["collect"](rows)


if __name__ == "__main__":
    unittest.main()
