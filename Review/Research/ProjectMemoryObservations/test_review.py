"""In-memory falsification tests. No physical admission evidence is manufactured on disk."""
from pathlib import Path
import runpy
import unittest

R = runpy.run_path(str(Path(__file__).with_name("review.py")))
P,encode,digest,observe = (R[k] for k in ("P","encode","digest","from_bytes"))
T = runpy.run_path(str(R["pinned"](R["PROBE"]/"test_probe.py",
    "ec0d851b3cb955c54575d9cffeac61aa36fa3d50588e355a5d65607537e5e84f")))
MIB = 1 << 20
MODEL = sum((b+16383)&~16383 for b in T["FAKE"])


def archive(n,change=None):
    # Use the existing fictitious counters, authenticated reference trajectories
    # and unchanged, public warm process samples. Records remain test data.
    p,_,rows = T["panel"](n)
    p.update(binary="f"*64,study="admission",sources=P["Probe"].source,
             purpose=P["Probe"].purpose,additional=dict(P["Probe"].files(),shard_bytes=T["FAKE"]))
    for row in rows:
        row["trace"]["binary_sha256"] = p["binary"]
    if change:
        change(p,rows)
    raw = {"plan.json":encode(p)}
    pin = digest(raw["plan.json"])
    files = {}
    for key,row in zip(R["NAMES"],rows,strict=True):
        row["pin"] = pin
        raw[key] = encode(row)
        files[key] = digest(raw[key])
    report = P["Study"](T["CTX"]).summarize(p,pin,rows)
    raw["verified.json"] = encode(report)
    reg = dict(schema=1,pin=pin,files=files,report_sha256=digest(raw["verified.json"]))
    raw["registry.json"] = encode(reg)
    return raw,pin,digest(raw["registry.json"])


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = {n:archive(n) for n in (8192,32704)}

    def test_charge_reconciliation(self):
        for n,base in ((8192,270),(32704,1350)):
            result = observe(*self.data[n])
            self.assertEqual(result["mapped_model_charge_bytes"],MODEL)
            self.assertNotEqual(MODEL,sum(T["FAKE"]))
            self.assertEqual(result["charge_floor_bytes"],MODEL+(base+360)*MIB)
            self.assertEqual(result["tightest_job"],"agent_b")
            self.assertEqual(result["prior_agent_a_incorrect"],n==32704)
            idle,read,decode = result["runs"]
            self.assertEqual(idle["charges"][0]["required_kv_bytes"],512*46080)
            for run in (read,decode):
                a,t,b = run["charges"]
                self.assertEqual(a["required_kv_bytes"],(base+225)*MIB)
                self.assertEqual(a["extra_kv_bytes"],t["held_kv_bytes"])
                self.assertEqual(t["required_kv_bytes"],(base+135)*MIB)
                self.assertEqual(b["held_kv_bytes"],t["required_kv_bytes"])
                self.assertEqual(b["required_kv_bytes"],(base+360)*MIB)
                self.assertEqual(run["exchange"]["b_over_chat_bytes"],225*MIB)
                self.assertEqual(run["exchange"]["released_reserve_less_ticket_bytes"],90*MIB)
                self.assertEqual(run["exchange"]["overcount_if_reserve_kept_on_claim_bytes"],2560*46080)
                self.assertEqual(t["required_positive_classes"],["fixed","route","paused"])
                self.assertEqual(b["required_positive_classes"],["fixed","route","foreground"])

    def test_tight_limits_are_one_sided(self):
        for n,mb in ((8192,630),(32704,1710)):
            floor = MODEL+mb*MIB
            for diff,status in ((-1,"below_known_charges"),(0,"no_room_for_required_classes"),
                                (2,"no_room_for_required_classes"),(3,"unknown"),(MIB,"unknown")):
                result = observe(*self.data[n],floor+diff)
                b = result["runs"][2]["charges"][2]
                self.assertEqual(b["status"],status)
                self.assertEqual(b["remaining_for_all_unknowns_bytes"],max(0,diff))
                self.assertEqual(b["known_shortfall_bytes"],max(0,-diff))
                self.assertEqual(result["first_blocked_job"],"agent_b" if diff<3 else None)
                self.assertEqual(result["accounting_status"],"insufficient" if diff<3 else "unresolved")
                self.assertFalse(result["authorized"] or result["eligible"])
                self.assertEqual(result["adapter_status"],"OSC_METRIC_MISSING")
                for category in ("route_scratch","resident_non_kv","other_reserved"):
                    self.assertIsNone(result[category+"_bound_bytes"])
            tiny = observe(*self.data[n],1)
            self.assertEqual(tiny["first_blocked_job"],"chat")
            self.assertGreater(tiny["runs"][0]["footprint_peak_over_limit_bytes"],0)
        for v in (False,0,-1,2.0,"8192",12<<30,1<<64):
            with self.assertRaises(ValueError):
                observe(*self.data[8192],v)

    def test_peak_bracket_and_plateau(self):
        # A flat running high conceals the maximum inside this interval.
        r = observe(*self.data[8192])["runs"][1]["mlx"]
        self.assertEqual((r["chat_window_min_peak_bytes"],r["chat_window_max_peak_bytes"]),(120,130))
        def rise(p,rows):
            for s in rows[1]["marker"]["metrics"]["samples"][2:]:
                s.update(peak_bytes=160, cache_bytes=5000)
        r = observe(*archive(8192,rise))["runs"][1]["mlx"]
        self.assertEqual((r["chat_window_min_peak_bytes"],r["chat_window_max_peak_bytes"]),(160,160))
        self.assertIn(dict(between=["chat.admit","chat.return"],peak_bytes=160),r["new_highs"])

    def test_nine_gib_is_not_a_green_light(self):
        small,large = (observe(*self.data[n],9<<30) for n in (8192,32704))
        self.assertEqual(small["accounting_status"],"unresolved")
        self.assertEqual(large["accounting_status"],"insufficient")
        self.assertEqual(small["runs"][1]["charges"][2]["remaining_for_all_unknowns_bytes"],703053824)
        self.assertEqual(large["runs"][1]["charges"][2]["known_shortfall_bytes"],429408256)
        self.assertGreater(small["runs"][1]["sampled_estimate_over_limit_bytes"],0)
        self.assertFalse(small["authorized"] or large["authorized"])

    def test_refuse_invalid_pins_and_mutated_rows(self):
        raw,pin,stamp = self.data[32704]
        for k in raw:
            with self.subTest(k=k), self.assertRaises(ValueError):
                observe({**raw,k:raw[k]+b" "},pin,stamp)
        for omitted in R["FILES"]:
            with self.assertRaises(ValueError):
                observe({k:v for k,v in raw.items() if k!=omitted},pin,stamp)
        for p,s in ((None,stamp),(pin,pin),("0"*64,stamp),(stamp,pin)):
            with self.assertRaises(ValueError):
                observe(raw,p,s)

    def test_refuse_self_consistent_wrong_profiles(self):
        for mutation in (lambda p,r:p["host"].update(ram=1),
                         lambda p,r:p["additional"].update(stage="f"*64),
                         lambda p,r:p.update(cap_bytes=4<<30),
                         lambda p,r:p.update(checkpoint="0"*64),
                         lambda p,r:p.update(purpose="alternative"),
                         lambda p,r:r[1]["marker"]["after"].update(active_mlx_bytes=70)):
            raw,pin,stamp = archive(8192,mutation)
            with self.assertRaises(ValueError):
                observe(raw,pin,stamp)

    def test_wrong_report_even_with_new_seal(self):
        raw,pin,_ = self.data[8192]
        reg = R["REG"]["parse"](raw["registry.json"])
        report = R["REG"]["parse"](raw["verified.json"])
        report["summary"]["eligible"] = True
        reg["report_sha256"] = digest(encode(report))
        bad = {**raw,"verified.json":encode(report),"registry.json":encode(reg)}
        with self.assertRaises(ValueError):
            observe(bad,pin,digest(encode(reg)))


if __name__=="__main__":
    unittest.main()
