"""Public predictions with synthetic clocks, counters, lease proofs and envelopes."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import runpy
import unittest

api = runpy.run_path(str(Path(__file__).with_name("review.py")))
fixture = runpy.run_path(str(api["ROOT"]/"Research/PrefixWorker/test_worker.py"))
tok = fixture["Digits"]()
build = "b"*64
origin = 1
elapsed = 17300000000
proofs = {
    "orchard": ("1c24a733b793a0f8c41521402a49d5ea8b11901cb05476b6a33b263c02fc1c14",
                "0298a60f33c5e79ea954dbd6a43ad0def396352ef52f9964b6846fe8bb2d04a0"),
    "willow": ("49be359ebedda63d6f4b55b83d9c58f4b789b778dac25fb2ade07283e9337373",
               "9478ebb8000558f13b053f144643e7d3e02bfcb34d6dad0851a879af39627a5a"),
}


def make():
    rows = []
    for f in fixture["worker"]():
        raw = {k:f[k] for k in ("index","mode","boundary","checkpoint","grant","reserved",
                                 "setup_begin_ns","setup_end_ns","done_ns","memory")}
        raw["donor"] = {k:v for k,v in f["donor"].items() if k != "verified"}
        raw["memory"].update(at_ns=16999999000,footprint_bytes=8<<30,resident_bytes=8<<30,
                             active_mlx_bytes=7<<30,cache_mlx_bytes=1<<30)
        fields = ("case","prompt_sha256","length","ids","active_tokens","cache_sha256","forced",
                  "arrival_ns","first_ns","visible_ns","last_ns","end_ns","token_times_ns",
                  "reuse_enabled","reused","selected_bytes","processed","tail_bytes")
        raw["events"] = [{k:e[k] for k in fields} for e in f["events"]]
        b,c = raw["events"]
        if raw["mode"] == "auto":
            for k in ("first_ns","last_ns","visible_ns","end_ns"):
                b[k] -= 10**9
            b["token_times_ns"] = [v-10**9 for v in b["token_times_ns"]]
        raw["guest"] = dict(setup_ns=2300000000,ready_ns=2900000000,selected_ns=3600000000,
                            authorized_ns=3700000000,selection_elapsed_ns=100000000,retired_ns=4700000000,
                            mapped_and_reserved_bytes=8307916800+f["reserved"],peer_verified=True,
                            held_bytes=6144*46080,paused_bytes=b["tail_bytes"],child_bytes=c["tail_bytes"])
        raw["access"] = {}
        for name,project,clock in (("agent_b","orchard",310000000),("baseline","orchard",600000000),
                                   ("chat_short","willow",3700000000)):
            scope,binding = proofs[project]
            raw["access"][name] = dict(scope=scope,binding=binding,authorized_ns=clock,read_ns=clock+1)
        rows.append(dict(slot=raw["index"],raw=raw,samples=f["samples"],origin=origin,elapsed=elapsed/1e9,
                         reaped=True,contained=True,accepted=True,phase="checked",exit=0,wall_ns=elapsed+100,
                         supply_pct=[45]*len(f["samples"]),ready_ns=100000000,swap=[1,3],build=build,
                         load=dict(swaps=[1,3],window=dict(swaps_unchanged=True))))
    return rows


def evaluate(r):
    return api["review"](r["slot"],r["raw"],tok,r["samples"],origin,elapsed)


def pack(rows):
    chain = []
    for row in rows:
        blob = json.dumps(dict(row, history=[x[1] for x in chain])).encode()
        chain.append((blob,sha256(blob).hexdigest(),0))
    return chain


class PeerReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = make()

    def bad(self,*changes):
        for change in changes:
            r = deepcopy(self.data[1])
            change(r["raw"])
            with self.subTest(change=change), self.assertRaises(ValueError):
                evaluate(r)

    def test_pair(self):
        result = api["summary"](pack(self.data),build,tok)
        self.assertEqual([x["mode"] for x in result["rows"]],["fresh","auto","auto","fresh"])
        for x in result["rows"]:
            self.assertEqual(x["donor_ns"],10**9)
            self.assertEqual(x["donor_audit_ns"],200000000)
            self.assertEqual(x["guest_setup_ns"],600000000)
            self.assertEqual(x["reserved_bytes"],802160640-x["selected_bytes"])
            self.assertEqual(x["sampled_peak_bytes"],(9<<30)+20)
        for pair in result["comparisons"]:
            self.assertEqual(pair["auto_minus_fresh"]["agent_ns"]["complete"],-10**9)
            self.assertEqual(pair["auto_minus_fresh"]["chat_ns"]["complete"],0)
            self.assertEqual(pair["auto_minus_fresh"]["reserved_bytes"],-6144*46080)

    def test_uninstrumented(self):
        rows = deepcopy(self.data)
        del rows[0]["raw"]["access"]
        self.assertFalse(evaluate(rows[0])["access_verified"])
        with self.assertRaisesRegex(ValueError,"unproven"):
            api["summary"](pack(rows),build,tok)

    def test_authorization(self):
        self.bad(lambda r:r.update(isolated=True),
                 lambda r:r["access"].pop("chat_short"),
                 lambda r:r["access"]["agent_b"].update(read_ns=450000000),
                 lambda r:r["access"]["chat_short"].update(authorized_ns=3699999999),
                 lambda r:r["access"]["chat_short"].update(read_ns=3699999999),
                 lambda r:r["access"]["baseline"].update(binding="f"*64),
                 lambda r:r["access"]["chat_short"].update(scope=proofs["orchard"][0]),
                 lambda r:r["guest"].update(peer_verified=1))

    def test_quality(self):
        self.bad(lambda r:r["events"][0]["ids"].__setitem__(0,18),
                 lambda r:r["events"][1]["ids"].__setitem__(-1,24),
                 lambda r:r["events"][0].update(cache_sha256="a"*64),
                 lambda r:r["events"][1].update(cache_sha256=r["events"][0]["cache_sha256"]),
                 lambda r:r["events"][1].update(reuse_enabled=True),
                 lambda r:r["events"][1].update(forced=True),
                 lambda r:r["events"][0].update(active_tokens=8192),
                 lambda r:r["events"][0].update(selected_bytes=0))

    def test_foreign_output_fails_even_with_reference_ids(self):
        class Leak(fixture["Digits"]):
            def decode(self, ids, **kw):
                text = super().decode(ids, **kw)
                return text if kw.get("skip_special_tokens") else text + " " + api["R"]["W"]["SECRETS"]["visitor"]
        r = self.data[1]
        with self.assertRaisesRegex(ValueError,"natural answer"):
            api["review"](1,r["raw"],Leak(),r["samples"],origin,elapsed)

    def test_timeline(self):
        self.bad(lambda r:r["guest"].update(retired_ns=16999990000),
                 lambda r:r["guest"].update(selection_elapsed_ns=1),
                 lambda r:r["events"][1].update(visible_ns=r["events"][1]["last_ns"]),
                 lambda r:r["events"][0].update(arrival_ns=3100000000),
                 lambda r:r["guest"].update(setup_ns=1999999999),
                 lambda r:r["memory"].update(at_ns=1),
                 lambda r:r["donor"].update(end_ns=2200000001))

    def test_memory(self):
        self.bad(lambda r:r.update(reserved=23592960),
                 lambda r:r["guest"].update(mapped_and_reserved_bytes=1),
                 lambda r:r["guest"].update(held_bytes=0),
                 lambda r:r["guest"].update(paused_bytes=0),
                 lambda r:r["memory"].update(peak_resident_bytes=12<<30),
                 lambda r:r["memory"].update(peak_mlx_bytes=1))
        for change in (lambda r:r["samples"].pop(5),lambda r:r["samples"].pop(),
                       lambda r:r["samples"][0]["rows"].pop("mapped file"),
                       lambda r:r["samples"][1]["rows"]["TOTAL"].update(swapped_or_compressed_bytes=1)):
            r = deepcopy(self.data[1])
            change(r)
            with self.assertRaises(ValueError):
                evaluate(r)

    def test_cancel_separate(self):
        r = deepcopy(self.data[1])
        r["slot"] = r["raw"]["index"] = 7
        r["raw"]["cancelled"] = r["raw"]["events"][0]["ids"][:4]
        self.assertTrue(evaluate(r)["access_verified"])
        r["raw"]["cancelled"].pop()
        with self.assertRaises(ValueError):
            evaluate(r)

    def test_batch_failures(self):
        for change in (lambda r:r.reverse(), lambda r:r[2]["raw"]["donor"].update(digest="e"*64),
                       lambda r:r[2].update(contained=False),lambda r:r[2]["supply_pct"].pop(),
                       lambda r:r[3].update(swap=[2,3])):
            rows = deepcopy(self.data)
            change(rows)
            with self.assertRaises(ValueError):
                api["summary"](pack(rows),build,tok)
        records = pack(self.data[:2])
        records[-1] = (*records[-1][:2],1)
        report = api["summary"](records+[(None,None,None)]*2,build,tok)
        self.assertIsNone(report["comparisons"])
        self.assertEqual(len(report["failures"]),3)


if __name__ == "__main__":
    unittest.main()
