"""Published G64 checks and synthetic K32 wiring. Never execute a probe."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

R = runpy.run_path(str(Path(__file__).with_name("review.py")))
S, ROOT, NAMES = (R[k] for k in ("S", "ROOT", "NAMES"))
A, B, T = NAMES


def synthesize():
    """Use public control IDs, invent a compatible service trace only in memory."""
    _, _, refs, q = R["anchors"](ROOT)
    p, get, m, v = S["archive"](ROOT, S["WARM"])
    rows = [get(k) for k in R["FILES"]]
    pp, source, prior, _ = S["archive"](ROOT, R["SHARED"])
    parent = dict(pin=prior["pin"], stamp=prior["evidence"], binary=pp["binary_sha256"],
                  ended_ns=source("13.json")["ended_ns"], stage=pp["stage"])
    end = parent["ended_ns"]
    receiver = dict(pin="1"*64, stamp="2"*64, binary="3"*64, stage=S["STAGES"]["receiver"], ended_ns=end+1)
    control = dict(pin="4"*64, stamp="5"*64, binary="6"*64, stage=R["STAGE"], ended_ns=end+2)
    p["g64"]=dict(pin=m["pin"],stamp=m["evidence"],binary=p["binary"],ended_ns=rows[-1]["ended_ns"])
    p.update(study="warm-keys", parent=parent, receiver=receiver, control=control, binary=control["binary"],
             stage=control["stage"], sources=R["SOURCES"], key_group=32, value_group=64, profile_label=S["PROFILE"],
             row_bytes=48640, kv_bits=4, reserve=2560*48640, prefix_rows=30660, pitch_rows=512,
             controls=[refs["k32"][k] for k in NAMES])
    for name in NAMES:
        p["scores"][name].update(correct=q["k32"][name]["fields"], exact=True)
    v.update(scores=deepcopy(p["scores"]), pin="7"*64)
    v["summary"].update(all_correct=40, delivered_ids=784, screen_pass=True, timing_descriptive_only=True)
    for i, (row, run) in enumerate(zip(rows, v["runs"])):
        row.update(pin=v["pin"], started_ns=end+100+i)
        row["trace"]["binary_sha256"]=p["binary"]
        row["marker"]["preload"].update(**refs["k32"][T], allocated_bytes=48640*512)
        e, = row["events"]
        alone = e["mode"] == "alone"
        for j, (name,key) in enumerate(zip(NAMES, R["SLOTS"])):
            t=e[key]
            if t is None:
                continue
            t.update(deepcopy(refs["k32"][name]))
            t["admission"]["reserve"]=p["reserve"]
            if name == A:
                # Replace the old 21-ID clocks with 28 dummy monotonic samples.
                for k in ("token_times_ns", "callback_times_ns"):
                    t[k] = t[k][:-1] + list(range(t[k][-1]-7,t[k][-1]+1))
                run["task_exact"][name] = True
            e["final"][str(j)] = S["state"](t)
        run.update(retention_bytes=(512 if alone else 36352)*48640,
                   exact=1 if alone else 3, tokens=7 if alone else 63)
    return p, v, rows


class Review(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.synthetic=synthesize()

    def evaluate(self, data):
        # The unmodified historical seal is always read. No mock is exported.
        read=R["read_seal"]
        tag=(object(), 'synthetic', 'synthetic')
        with patch.dict(R["review"].__globals__,read_seal=lambda t:data if t is tag else read(t)):
            return R["review"](screen=tag)

    def test_public_control(self):
        r=R["review"]()
        self.assertIsNone(r["warm_changes"])
        self.assertFalse(r["k32_quality_verified"])
        self.assertEqual(r["g64"]["service_correct"],28)
        self.assertEqual(r["g64"]["correct_requests"],2)
        self.assertEqual(r["g64"]["tasks"][A]["correct_repeats"],0)
        self.assertFalse(r["g64"]["tasks"][A]["last_code_missing"])

    def test_unique_questions_and_changes(self):
        r=self.evaluate(self.synthetic)
        self.assertTrue(r["k32_quality_verified"])
        self.assertFalse(r["release_qualified"])
        self.assertEqual((r["k32"]["correct_requests"],r["k32"]["correct_positions"]),(3,9))
        self.assertEqual(r["k32"]["service_checks"],40)
        a=r["warm_changes"][A]
        self.assertEqual(a["newly_present"],["early","middle"])
        self.assertEqual(a["repositioned"],["late","private"])
        self.assertEqual(a["first_change_through_stop"],4)
        for n in (B,T):
            self.assertIsNone(r["warm_changes"][n]["first_change_through_stop"])

    def test_no_stale_answers_even_if_summary_says_correct(self):
        for mutate in (
            lambda p,v,rs:rs.pop(),
            lambda p,v,rs:rs[0]["marker"]["preload"].update(retained_bytes=1),
            lambda p,v,rs:rs[2]["events"][0][A]["ids"].__setitem__(4,20),
            lambda p,v,rs:rs[3]["events"][0][A]["ids"].__setitem__(-1,151643),
            lambda p,v,rs:rs[4]["events"][0][B].update(reused=0),
            lambda p,v,rs:rs[5]["events"][0][A].update(status="cancelled"),
            lambda p,v,rs:rs[6]["events"][0]["chat"].update(prompt_sha256=p["controls"][0]["prompt_sha256"]),
            lambda p,v,rs:rs[7]["events"][0]["final"].pop("0"),
            lambda p,v,rs:rs[10]["events"][0].update(agent_b=None),
            lambda p,v,rs:rs[8]["events"][0]["chat"]["callback_times_ns"].pop(),
            lambda p,v,rs:rs[9]["events"][0][B].update(active_tokens=32730),
            lambda p,v,rs:p["control"].update(stage="e"*64),
            lambda p,v,rs:p["g64"].update(pin="a"*64),
            lambda p,v,rs:v["summary"].update(all_correct=39),
            lambda p,v,rs:v["runs"][-1].update(task_exact={"chat":False})):
            data=deepcopy(self.synthetic)
            mutate(*data)
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                self.evaluate(data)

    def test_same_answer_does_not_authorize_other_width_or_slot_state(self):
        _, _, refs, _ = R["anchors"](ROOT)
        for i,name in [(1,B),(2,T)]:
            data=deepcopy(self.synthetic)
            e=data[2][3]["events"][0]
            key=R["SLOTS"][i]
            self.assertEqual(e[key]["ids"],refs["g64"][name]["ids"])
            e[key]["cache_sha256"]=refs["g64"][name]["cache_sha256"]
            e["final"][str(i)]=S["state"](e[key])
            with self.assertRaises(ValueError):
                self.evaluate(data)

    def test_late_service_keeps_answers_without_screen_credit(self):
        p,v,rows=deepcopy(self.synthetic)
        rows[5]["events"][0]["route"]=B
        v["runs"][5].update(route=B,on_time_service=False)
        v["summary"].update(ordinary_delivered=False,screen_pass=False)
        r=self.evaluate((p,v,rows))
        self.assertEqual(r["k32"]["missed_service_windows"],[5])
        self.assertTrue(r["k32_quality_verified"])
        self.assertFalse(r["warm_screen_passed"])
        v["summary"]["screen_pass"]=True
        with self.assertRaises(ValueError):
            self.evaluate((p,v,rows))

    def test_a_regression_cannot_be_reported_as_restoration(self):
        _, _, refs, grades = R["anchors"](ROOT)
        reverse = dict(k32=refs["g64"],g64=refs["k32"])
        a = R["compare"](grades["k32"],grades["g64"],reverse)[A]
        self.assertTrue(a["regressed_answer"])
        self.assertFalse(a["restored_answer"])
        self.assertEqual(a["newly_absent"],["early","middle"])
        self.assertEqual(len(a["lost_positions"]),4)

    def test_wrong_registry_stamp(self):
        _, _, m, _ = S["archive"](ROOT,S["WARM"])
        with self.assertRaises(ValueError):
            R["read_seal"]((ROOT/"project-cycle2/evidence"/S["WARM"]/"data",m["pin"],"0"*64))


if __name__ == "__main__":
    unittest.main()
