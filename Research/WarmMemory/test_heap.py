"""Read the pinned public exports and exercise an in-memory, inert observer."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
A,S,C = (runpy.run_path(str(HERE/name)) for name in ("audit.py","stage.py","contract.py"))
M = 1<<20


def synthetic(i, high=False, effect=True):
    variant = C["ARMS"][i]
    action = variant == "relief"
    bump = 8 if high else 0
    saved = 8 if high and action and effect else 0
    points = []
    for step, val in enumerate([4,20,76+bump,76+bump-saved,85+bump-saved,94+bump-saved]):
        used = 3 if step<2 else 34
        points.append([5000,used*M,128*M,val*M,0,(val+20)*M,(val+25)*M,150*M,160*M])
    return dict(arm="old",mode="alone",run=C["command"](i)[1],n=32704,ring="one",decoders=[],
                preload=dict(start_ns=500,end_ns=600,reset_ns=800),
                before=dict(at_ns=900,peak_resident_bytes=161*M,peak_footprint_bytes=152*M),
                heap=dict(variant=variant,goal=8*M if action else 0,reported=saved*M,
                          start_ns=250,end_ns=280,points_ns=[[t,t+5] for t in (50,100,200,300,400,700)],
                          counters=points))


def series():
    return [dict(command=C["command"](i),heap=C["strip"](synthetic(i,i%2==0),i)[1],
                 missed_polls=0,swapouts=0,ticket_correct=True,all_visible=True,
                 **{k:200*M for k in C["PEAKS"]}) for i in range(8)]


class Published(unittest.TestCase):
    def test_inventory(self):
        data = A["audit"]()
        self.assertEqual(data["footprint-02"]["32704"]["high"],3)
        self.assertEqual(data["footprint-02"]["8192"]["low"],3)
        for tag,hi in [("w-generation-32704-01",79),("w-prompt-32704-01",90),("v-screen-32704-01",4)]:
            grouped = data[tag]["by_mode"]
            self.assertFalse(data[tag]["original_target"])
            self.assertEqual(sum(x["high"] for x in grouped.values()),hi)
            for summary in grouped.values():
                for key in ("active_mlx_bytes","cache_mlx_bytes","peak_mlx_bytes"):
                    self.assertEqual(summary["high_minus_low_median_bytes"]["before_"+key],0)
        self.assertEqual(len(data["v-screen-32704-01"]["original_memory_vetoes"]),5)

    def test_no_clear_modes(self):
        self.assertRaises(ValueError,A["summarize"],[[3],[5]],["counter"],4)

    def test_bad_pin(self):
        self.assertRaises(ValueError,A["read"],HERE/"stage.py","0"*64)


class Source(unittest.TestCase):
    def test_small_footprint(self):
        parent = S["control"]()
        files = S["render"]()
        h,k = S["H"],S["K"]
        self.assertEqual({f for f in files if files[f]!=parent[f]},
            {h+"Probe.swift",h+"WarmControl.swift",h+"ArchiveIO.h",k,S["BUILD"]})
        self.assertEqual(files[k].count(b'tokenizer = try await AutoTokenizer.from'),1)
        self.assertLess(files[k].index(b'AutoTokenizer.from'),files[k].index(b'observeHeap.intervention'))
        self.assertLess(files[k].index(b'observeHeap.intervention'),files[k].index(b'native.promptModel'))
        self.assertEqual(files[h+"ArchiveIO.h"].count(b"malloc_zone_pressure_relief("),1)
        extra = files[h+"WarmControl.swift"].split(b"final class WarmHeap")[1]
        self.assertNotIn(b"clearCache",extra)
        self.assertNotIn(b"synchronize",extra)
        self.assertIn(b'if variant == "relief" { reported = osc_warm_heap_relieve',extra)

    def test_wrong_inventory(self):
        parent = S["control"]()
        parent[S["K"]] += b" "
        self.assertRaises(ValueError,S["transform"],parent)

    def test_normalized_timing(self):
        rel = S["recipe"]()["V"]["L"]["C"]["relative"]
        m = synthetic(1)
        norm = rel(m,10)
        self.assertEqual(norm["heap"]["points_ns"][2],[190,195])
        self.assertEqual(norm["heap"]["counters"],m["heap"]["counters"])
        clean,d = C["strip"](norm,1)
        self.assertEqual(d["action_ns"],30)
        self.assertEqual(clean,{k:v for k,v in norm.items() if k!="heap"})
        self.assertIn("heap",norm)


class Witness(unittest.TestCase):
    def test_ambiguous_or_malformed(self):
        for fn in (lambda x:x.update(variant="watch"),lambda x:x.update(start_ns=300),
                   lambda x:x.update(end_ns=301),lambda x:x["points_ns"].pop(),
                   lambda x:x["counters"][1].__setitem__(1,True),
                   lambda x:x["counters"][3].__setitem__(-1,10),
                   lambda x:x["counters"][4].__setitem__(1,129*M),
                   lambda x:x.update(extra=0)):
            m = synthetic(1)
            fn(m["heap"])
            self.assertRaises(ValueError,C["strip"],m,1)
        m = synthetic(0)
        m["heap"]["reported"] = M
        self.assertRaises(ValueError,C["strip"],m,0)
        m = synthetic(0)
        m["preload"]["reset_ns"] = 701
        self.assertRaises(ValueError,C["strip"],m,0)
        m = synthetic(0)
        m["mode"] = "decode"
        self.assertRaises(ValueError,C["strip"],m,0)
        self.assertRaises(ValueError,C["strip"],synthetic(1),2)

    def test_live_bytes_and_peak_veto_are_independent(self):
        rows = series()
        rows[2]["lifetime_rss_bytes"] += 1
        v = C["compare"](rows)
        self.assertEqual(v["diagnosis"],"pressure_response")
        self.assertEqual(v["regressions"],["lifetime_rss_bytes"])
        self.assertFalse(v["eligible"])
        self.assertEqual(v["credit_bytes"],0)
        rows[0]["lifetime_rss_bytes"] = 12<<30
        self.assertFalse(C["compare"](rows)["under_limit"])

    def test_false_release_and_rebound(self):
        for key in ("change","through_reset"):
            rows = series()
            rows[2]["heap"][key]["internal"] += 8*M
            self.assertEqual(C["compare"](rows)["diagnosis"],"no_persistent_response")
        rows = series()
        rows[2]["heap"]["reported_bytes"] = 0
        self.assertEqual(C["compare"](rows)["diagnosis"],"no_persistent_response")
        rows = series()
        for row in rows[::2]:
            row["heap"]["tokenizer"]["used"] += 8*M
        self.assertEqual(C["compare"](rows)["diagnosis"],"malloc_in_use_split")

    def test_no_selection(self):
        rows = series()
        self.assertRaises(ValueError,C["compare"],rows[:-1])
        for k in ("swapouts","missed_polls","all_visible","ticket_correct"):
            bad = deepcopy(rows)
            bad[1][k] = not bad[1][k]
            self.assertRaises(ValueError,C["compare"],bad)
        for row in rows[::2]:
            row["heap"]["tokenizer"]["internal"] -= 8*M
        self.assertEqual(C["compare"](rows)["diagnosis"],"no_unique_gap")


if __name__=="__main__":
    unittest.main()
