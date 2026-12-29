"""Exercise the blind ranking and veto boundaries without the C++ compiler."""
from copy import deepcopy
import json
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
R = runpy.run_path(str(HERE/"regret.py"))
pick, alarms = R["shortlist"], R["alarms"]


class Regret(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = R["replay"]()
        g = runpy.run_path(str(HERE.parent/"ProjectRouteEvidence/generate.py"))
        state = g["L"]["inputs"]()
        cold = runpy.run_path(str(HERE.parent/"ProjectColdAdmission/replay.py"))["review"]()
        cls.sources = g["profiles"](*state)[0], state[2], cold["observations"][:8], g["ns"], g["L"]["completion"]
        cls.key, cls.panel = R["pairs"](*cls.sources)
        cls.history = [p.prior for p in cls.panel[:2]]

    def test_profile_only(self):
        k = self.key
        self.assertEqual(set(self.history[0]._fields), {"ns","key","floor"})
        self.assertTrue({"order","prompt","score","label","answer","slots"}.isdisjoint(k._fields))
        for field, changed in dict(host="M4",power="Battery Power",n=8191,width=2047,limit=63,
                                   ram_bytes=0,execution="other",checkpoint="",tokenizer="different",
                                   builds=k.builds[::-1],allocated=k.allocated-1,reused=1,bits=16,
                                   page=4096,group=32).items():
            with self.subTest(field):
                self.assertEqual(pick(k,k._replace(**{field:changed}),self.history),"existing_policy")
        with self.assertRaisesRegex(ValueError,"bad prior"):
            pick(k,k,[*self.history,self.history[0]._replace(key=k._replace(width=11))])

    def test_single_loss_or_tie(self):
        k = self.key
        self.assertEqual(pick(k,k,[]),"original")
        self.assertEqual(pick(k,k,self.history[:1]),"original")
        self.assertEqual(pick(k,k,self.history),"current")
        for ns in [(6,7),(7,7)]:
            self.assertEqual(pick(k,k,[self.history[0],self.history[1]._replace(ns=ns)]),"original")
        with self.assertRaises(ValueError):
            pick(k,k,[self.history[0]._replace(ns=(True,2))])
        high = self.history[0]._replace(floor=(R["PROCESS"],1))
        self.assertEqual(pick(k,k,[high,*self.history]),"defer")

    def test_cannot_see_held_loss(self):
        train = self.panel[:2]
        test = self.panel[2]
        loss = test._replace(prior=test.prior._replace(ns=(100,180)),score=0,outcome="truncated")
        # A slower future candidate must not alter the preceding decision.
        out = R["contrast"](self.key,train,[loss])
        self.assertEqual(out["selected"],"current")
        self.assertEqual(out["delta_vs_original_ns"],80)
        self.assertEqual(out["regret_vs_pair_min_ns"],80)
        self.assertEqual(out["saved_vs_original_pct"],-80)
        with self.assertRaisesRegex(ValueError, "fold leak"):
            R["contrast"](self.key,train,[loss._replace(slots=(3,8))])

    def test_order_is_not_a_training_feature(self):
        d = R["analysis"](self.key,self.panel)
        swapped = [p._replace(first="current" if p.first=="original" else "original",
                              label="logbook" if p.label=="dictionary" else "dictionary",
                              score=0,outcome="wrong") for p in self.panel]
        self.assertEqual(R["analysis"](self.key,swapped)["chronological"],d["chronological"])
        self.assertEqual(d["chronological"]["decisions"],["original","original","current","current"])
        self.assertEqual(d["held_document_and_order"]["current"],0)

    def test_corrupt_join(self):
        for change in ("omit","order","prediction","swap","marker","reuse","allocation","cross"):
            p, raw, c, ns, done = deepcopy(self.sources)
            r = raw[c[1]["name"]]["row"]
            if change=="omit": c.pop()
            if change=="order": c[0],c[1] = c[1],c[0]
            if change=="prediction": r["token_ids"][0] += 1
            if change=="swap": r["swapouts_pages"] += 1
            if change=="marker": r["marker"] = []
            if change=="reuse": r["reused_tokens"] = 1
            if change=="allocation": r["cache_allocated_bytes"] -= 46080
            if change=="cross": c[1]["name"] = c[3]["name"]
            with self.subTest(change), self.assertRaises(ValueError):
                R["pairs"](p,raw,c,ns,done)

    def test_one_byte_vetoes(self):
        kv, chat = self.key.allocated, R["CHAT"]
        floor = kv+R["MAPPING"]
        self.assertEqual(alarms(kv,1,kv=kv+chat,host=floor+chat,process=floor+1),[])
        self.assertEqual(alarms(kv,1,kv=kv+chat-1),["kv"])
        self.assertEqual(alarms(kv,1,chat=chat-1),["chat"])
        self.assertEqual(alarms(kv,1,host=floor+chat-1),["host"])
        self.assertEqual(alarms(kv,1,process=floor),["process"])
        self.assertIn("process",alarms(kv,R["PROCESS"],process=R["PROCESS"]+chat))
        with self.assertRaises(ValueError):
            alarms(kv,1,outside=-1)

    def test_held_peaks(self):
        for n, expected in (("8192",7372824),("32704",18055096)):
            row = self.report["lengths"][n]
            order = row["held_first_arm"]["original"]
            self.assertEqual(order["paired_allowance_excess_bytes"],expected)
            lo, hi = [max(max(p["process_floor_bytes"]) for p in row["observations"]
                          if p["first"]==a) for a in ("current","original")]
            self.assertEqual(hi-lo,expected)
            kv = row["required_kv_with_chat_bytes"]-R["CHAT"]
            self.assertEqual(alarms(kv,lo,host=lo+R["CHAT"]),[])
            self.assertEqual(alarms(kv,hi,host=lo+R["CHAT"]),["host"])
        self.assertEqual(row["safety"]["current"]["existing_example_host_margin_bytes"],-64373792)

    def test_record(self):
        self.assertEqual((HERE/"report.json").read_text().rstrip(),
                         json.dumps(self.report,sort_keys=True,indent=2))
        self.assertEqual(self.report["trials_authorized"],0)
        self.assertFalse(self.report["strict_quality_pass"] or self.report["complete_timed_state"])
        for n, outcomes in (("8192",[2,2,0]), ("32704",[0,2,2])):
            row = self.report["lengths"][n]
            self.assertEqual([row["per_arm"][v] for v in ("correct","wrong","truncated")], outcomes)
            self.assertEqual(row["static_alternative"]["regret_vs_pair_min_ns"],0)
            self.assertEqual(row["per_arm"]["timed_active_hashes"],0)
            self.assertGreater(row["chronological"]["regret_vs_pair_min_ns"],0)
            self.assertFalse(any(row["meets_original_pct_target"].values()))


if __name__=="__main__":
    unittest.main()
