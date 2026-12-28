"""Offline arithmetic, baseline and evidence rejection checks."""
from copy import deepcopy
import json
from pathlib import Path
import runpy
from statistics import mean
import tempfile
import unittest

D = Path(__file__).resolve().parent
p = runpy.run_path(str(D/"budget.py"))
ROOT = p["ROOT"]


def fixture():
    """Artificial waits to exercise the coordinator API. Never archived."""
    trial = {}
    for n,w,score in [(8192,8,15),(32704,44,4)]:
        keys = [f"{task}-{n}-{i}" for task in ("dictionary","logbook") for i in (1,2)]
        original = dict(zip(keys,[w+1,w+2,w+2,w+1]))
        current = dict(zip(keys,[w,w+1,w+1,w]))
        a,b = mean(original.values()),mean(current.values())
        trial[str(n)] = dict(mean_s=dict(original=a,current=b),peak_gib=dict(original=10,current=11),
                             per_document_s=dict(original=original,current=current),
                             paired_wins=4,saved_pct=100*(1-b/a),target30_s=.7*a,target60_s=.4*a,
                             correct_fields_per_panel=score)
    return dict(plan=p["AC_PLAN"],device_s=500,lengths=trial,cache_audits=4,timed_predictions=1024,
                max_gpu_start_pct=15)


class Estimate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = p["evidence"](ROOT)
        cls.out = p["report"]()

    def test_original_arithmetic(self):
        self.assertEqual(p["union"]([[0]*7+[i,j] for i,j in ((1,4),(2,3),(3,7),(8,10))]),8)
        self.assertIsNone(p["stage_math"](8,4,.5,1000)["required_multiplier"])
        self.assertEqual(p["stage_math"](8,5,.75,1000)["required_multiplier"],2)
        for n,x in self.out["lengths"].items():
            prior = self.data[p["EV"]+"throughput.json"]["lengths"][n]
            modeled = x["baselines"]["historical_goal_vs_ac_trace"]
            for role in ("projections","combined"):
                for i,name in enumerate(("overlap_assigned_to_selected","overlap_assigned_to_fixed")):
                    ref = prior["groups"][role][name]
                    goal = modeled["estimates"]["60"][role]
                    self.assertAlmostEqual(goal["required_multiplier"][i],ref["required_speedup"])
                    self.assertAlmostEqual(goal["required_useful_tops"][i],ref["required_useful_tops"])
                    self.assertAlmostEqual(modeled["curves"][role]["zero_time_floor_s"][i],
                                           ref["zero_cost_floor_s"])

    def test_target_reconstruction(self):
        for x in self.out["lengths"].values():
            for block in x["baselines"].values():
                for percent,estimate in block["estimates"].items():
                    t = block["original_s"]*(1-int(percent)/100)
                    self.assertAlmostEqual(t,estimate["goal_s"])
                    for role in ("projections","combined"):
                        for f,s in zip(x["profile"]["groups"][role]["share"],
                                       estimate[role]["required_multiplier"]):
                            self.assertAlmostEqual(t,block["current_s"]*(1-f+f/s))
                    for i,required in enumerate(estimate["mixed"]["min_attention_if_projection_doubled"]):
                        if required is None:
                            continue
                        f = x["profile"]["groups"]["projections"]["share"][i]
                        a = x["profile"]["groups"]["combined"]["share"][i]-f
                        self.assertAlmostEqual(t,block["current_s"]*(1-f-a+f/2+a/required))

    def test_screen_and_projection_sensitivity(self):
        a,b = [self.out["lengths"][k] for k in ("8192","32704")]
        self.assertEqual(a["screens"]["streams"]["wins"],29)
        self.assertEqual(b["screens"]["streams"]["wins"],92)
        self.assertLess(b["screens"]["palette"]["saved_pct"],-60)
        self.assertEqual(a["baselines"]["historical_battery"]["estimates"]["60"]
                         ["mixed"]["min_attention_if_projection_doubled"],[None,None])
        self.assertGreater(b["baselines"]["historical_goal_vs_ac_trace"]["estimates"]["60"]
                           ["projections"]["required_multiplier"][1],34)
        self.assertLess(b["baselines"]["historical_battery"]["estimates"]["60"]
                        ["projections"]["required_multiplier"][1],12)

    def test_coordinator_api(self):
        raw = fixture()
        out = p["fresh"](raw)
        with tempfile.TemporaryDirectory() as d:
            file = Path(d)/"report.json"
            file.write_text(json.dumps(raw))
            self.assertEqual(out,p["fresh"](file))
        for n,x in out["lengths"].items():
            self.assertEqual(x["paired_wins"],4)
            self.assertAlmostEqual(x["estimates"]["60"]["goal_s"],raw["lengths"][n]["target60_s"])
            self.assertEqual(x["assumed_shares"]["combined"],self.out["lengths"][n]["profile"]
                             ["groups"]["combined"]["share"])
            self.assertGreater(x["observed_saving_by_order_pct"]["original_first"],
                               x["observed_saving_by_order_pct"]["current_first"])

    def test_invalid_replay(self):
        for edit in (lambda r:r.update(plan="a"*64),lambda r:r.update(timed_predictions=512),
                     lambda r:r.update(cache_audits=3),lambda r:r.update(max_gpu_start_pct=16),
                     lambda r:r["lengths"].pop("8192"),
                     lambda r:r["lengths"]["32704"]["mean_s"].update(current=42),
                     lambda r:r["lengths"]["8192"]["peak_gib"].update(current=12),
                     lambda r:r["lengths"]["8192"].update(correct_fields_per_panel=16),
                     lambda r:r["lengths"]["8192"].update(target60_s=3.5),
                     lambda r:r["lengths"]["32704"].update(paired_wins=True),
                     lambda r:r["lengths"]["8192"]["per_document_s"]["current"].pop("logbook-8192-2")):
            raw = fixture()
            edit(raw)
            with self.assertRaises(ValueError):
                p["fresh"](raw)
        with self.assertRaises(ValueError):
            p["parse"]('{"x":1,"x":2}')

    def test_changed_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/p["BATTERY"]
            path.parent.mkdir(parents=True)
            path.write_text("{}")
            with self.assertRaisesRegex(ValueError,"Changed"):
                p["evidence"](d)
        data = deepcopy(self.data)
        name = p["EV"]+"tail-8192/records/dictionary-gpu-8192.metal.json"
        data[name]["rows"].append(data[name]["rows"][1])
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            p["profile"](data,8192)


if __name__=="__main__":
    unittest.main()
