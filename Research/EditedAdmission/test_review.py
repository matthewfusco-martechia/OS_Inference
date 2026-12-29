"""Portable, synthetic comparisons only. No compiled code is used."""
from pathlib import Path
import runpy
import unittest

HERE=Path(__file__).resolve().parent
d=runpy.run_path(str(HERE/"counterexamples.py"))
binding=runpy.run_path(str(HERE/"binding.py"))
m=d["m"]
review=m["review"]
panel=d["panel"]
M=d["M"]
CAP=d["CAP"]
TB=d["CHAT"]
ROOM=d["ROOM"]
HIGH=d["RESUME_ROUTE"]


def charge(row,kind):
    return next(c for c in row["bounds"]["charges"] if c["kind"]==m["BIT"][kind])


class Tests(unittest.TestCase):
    def bad(self,change,**opts):
        spec,rows=panel(**opts)
        change(rows)
        with self.assertRaises(ValueError):
            review(spec,rows)

    def test_real_slice(self):
        files,sha=binding["compose"]()
        self.assertEqual(sha,m["SOURCE"])
        cpp=files["ProjectAdmissionMetrics/AdmissionMetrics.cpp"]
        for check in ("a.edited_pitch == b.edited_pitch","a.other_kv == b.other_kv",
                      "otherKV != q.other_kv","futureKV != q.chat_reserve_bytes",
                      "incoming != live.observed.extra_bytes","!foreground || !futureKV",
                      "e.kv.required_bytes - e.kv.peak_bytes != futureKV",
                      "shadow.admission = Admission::Defer","return {r.status, 0,"):
            self.assertIn(check,cpp)
        self.assertNotIn("OSC_KV_CHAT && q.chat_reserve_bytes",cpp)
        self.assertNotIn("osc_observe_memory(",cpp)

    def test_only_root_can_move(self):
        public=HERE.name=="EditedAdmission"
        path=HERE.parent/("EditedTail" if public else "edited_tail")/"render.py"
        src=binding["parent_text"](path.read_text(),public)
        moved=src.replace(binding["PRIVATE"],binding["PUBLIC"])
        self.assertEqual(binding["parent_text"](moved,True),src)
        for bad in (src,moved+" ",moved.replace("128450560","128450559")):
            with self.assertRaises(ValueError):
                binding["parent_text"](bad,True)

    def test_all_handoffs(self):
        out=review(*panel())
        self.assertFalse(out["live"] or out["run"])
        self.assertEqual(out["releaseCredit"],0)
        self.assertEqual(out["status"],"expected-replacement-refusal")
        self.assertEqual([s["kv"] for s in out["checks"]],
                         [925368320,1731461120,1859911680,1859911680,2666004480,3472097280])
        self.assertEqual([s["phase"] for s in out["checks"]],list(m["PHASES"]))
        self.assertEqual(out["checks"][2]["kv"],out["checks"][1]["kv"]+TB)
        self.assertEqual(out["checks"][4]["nonkv"],d["COMMON"]+32*M)
        self.assertLess(out["checks"][4]["measuredBacking"],out["checks"][4]["kv"]-d["TIGHT"]-TB)
        for arg in ("a","b"):
            doc=review(*panel(**{arg:16896}))
            self.assertEqual((doc["phase"],doc["checks"][-1]["kv"]),("b",CAP+1310720))

    def test_old_comparator_blind_spot(self):
        for name,value in (("edited_pitch",16896),("other_kv",ROOM+1)):
            spec,rows=panel()
            pair=rows[4]
            pair["bounds"]["input"][name]=value
            def old(q):
                return {k:v for k,v in q.items() if k not in ("edited_pitch","other_kv")}
            self.assertEqual(old(pair["live"]["input"]),old(pair["bounds"]["input"]))
            with self.assertRaisesRegex(ValueError,"request mismatch"):
                review(spec,rows)
        self.bad(lambda rows: rows[4]["live"]["input"].update(edited_pitch=16896))
        self.bad(lambda rows: rows[4]["bounds"]["input"].update(other_kv=False))
        self.bad(lambda rows: rows[2]["live"]["input"].pop("other_kv"))
        self.bad(lambda rows: rows[3]["bounds"]["input"].pop("edited_pitch"))

    def test_independent_other_kv_and_boundaries(self):
        self.assertEqual(review(*panel(extra=ROOM))["checks"][4]["kv"],CAP)
        blocked=review(*panel(extra=ROOM+1))
        self.assertEqual((blocked["phase"],blocked["checks"][-1]["kv"]),("b",CAP+1))
        self.bad(lambda rows: charge(rows[1],"other_kv").update(bytes=1),extra=2)
        self.bad(lambda rows: rows[1]["live"]["input"].update(other_kv=1),extra=2)
        self.bad(lambda rows: rows[1]["bounds"]["input"].update(other_kv=1),extra=2)
        self.bad(lambda rows: charge(rows[4],"other_kv").update(id=21),extra=1)
        self.bad(lambda rows: rows[0]["live"]["input"].update(other_kv=1<<64))
        self.bad(lambda rows: charge(rows[4],"route").update(bytes=(1<<64)-1))

    def test_cannot_drop_prior_outstanding_work(self):
        spec,with_extra=panel(extra=1)
        rest=panel()[1]
        with self.assertRaisesRegex(ValueError,"unsupported release"):
            review(spec,with_extra[:4]+rest[4:])
        self.bad(lambda rows:charge(rows[3],"fixed").update(bytes=1))
        self.bad(lambda rows:charge(rows[4],"other").update(id=50000))

    def test_active_foreground_never_consumes_future(self):
        def surrendered(rows):
            old=rows[2]["bounds"]
            old["charges"].remove(charge(rows[2],"foreground"))
            old["verifiedZero"] |= m["BIT"]["foreground"]
        self.bad(surrendered)
        self.bad(lambda rows: charge(rows[2],"future_kv").update(bytes=TB-1))
        self.bad(lambda rows: charge(rows[2],"foreground").update(bytes=d["PROTECTED"]-1))
        self.bad(lambda rows: charge(rows[2],"incoming").update(id=26))
        self.bad(lambda rows: charge(rows[2],"foreground").update(id=8888))
        self.bad(lambda rows: rows[2]["live"]["observed"].update(required_bytes=1859911680-TB))
        self.bad(lambda rows: rows[2]["live"]["input"].update(chat_reserve_bytes=0))
        chat=review(*panel(chat=HIGH-64*M))
        self.assertEqual(chat["phase"],"chat")
        self.assertEqual(chat["checks"][-1]["total"],12<<30)
        self.assertEqual(chat["checks"][-1]["deficit"],"total")

    def test_resume_is_a_separate_need(self):
        spec,rows=panel(a_scratch=HIGH,resume=HIGH)
        checks=review(spec,rows)["checks"]
        self.assertEqual([c["deficit"] for c in checks],[None,None,None,"total"])
        self.assertEqual(checks[3]["total"],(12<<30))
        self.assertEqual(checks[1]["total"]+TB,checks[3]["total"])
        self.assertEqual(checks[1]["nonkv"],checks[3]["nonkv"])
        self.assertEqual(review(*panel(a_scratch=HIGH,resume=HIGH-1))["checks"][3]["total"],(12<<30)-1)
        self.bad(lambda rows: rows.pop(3))
        self.bad(lambda rows: rows[3]["live"]["input"].update(in_flight_bytes=d["TIGHT"]))
        self.bad(lambda rows: charge(rows[3],"incoming").update(id=25))

    def test_actual_ownership(self):
        self.bad(lambda rows: rows[3]["owners"]["a"].update(active=16415))
        self.bad(lambda rows: rows[4]["owners"]["chat"].update(active=2304))
        self.bad(lambda rows: rows[4]["owners"]["a"].update(pitch=16896))
        self.bad(lambda rows: rows[5]["owners"].pop("b"))
        self.bad(lambda rows: rows[2]["owners"]["a"]["planes"].pop())
        self.bad(lambda rows: rows[4].update(ownedBytes=0))
        self.bad(lambda rows: rows[4]["owners"]["map"].update(reservation=22))
        self.bad(lambda rows: rows[4]["owners"]["chat"]["planes"][1].__setitem__(0,22000))
        self.bad(lambda rows: rows[2]["owners"]["a"]["planes"][3].__setitem__(0,41))
        self.bad(lambda rows: rows[3]["owners"]["a"]["planes"][0].__setitem__(0,999999))
        self.bad(lambda rows: rows[2]["owners"]["a"]["planes"][1].__setitem__(2,1052672))
        # Total remains the same. One plane is too large and another validly shrinks.
        def hidden(rows):
            planes=rows[2]["owners"]["a"]["planes"]
            planes[1][3]+=16384
            planes[3][3]-=16384
        self.bad(hidden)

    def test_no_unsourced_or_expired_measurement(self):
        self.bad(lambda rows: rows[3]["bounds"].update(expiresNs=1300))
        self.bad(lambda rows: rows[3]["bounds"].update(issuedNs=1200))
        self.bad(lambda rows: rows[3]["bounds"]["key"].update(generation=4))
        self.bad(lambda rows: rows[1]["live"]["key"].update(ledger=501))
        self.bad(lambda rows: rows[3]["bounds"]["key"].update(request=9))
        self.bad(lambda rows: rows[5]["live"].update(accepted=1))
        self.bad(lambda rows: rows[1]["live"].update(accepted=True))
        self.bad(lambda rows: rows[1]["bounds"].update(verifiedZero=0))
        self.bad(lambda rows: charge(rows[2],"paused").update(kind=3))
        self.bad(lambda rows: charge(rows[4],"private").update(id=21))
        self.bad(lambda rows: rows[0]["bounds"].update(charges=[]))
        self.bad(lambda rows: rows[3]["live"]["observed"].update(held_bytes=0))

    def test_current_and_lifetime_bytes(self):
        spec,rows=panel()
        # A cumulative high can precede the current phase.
        self.assertGreater(rows[0]["highWaterBytes"],review(spec,rows)["checks"][0]["total"])
        self.bad(lambda rows: rows[2].update(highWaterBytes=12<<30))
        self.bad(lambda rows: rows[2].update(highWaterBytes=11699*M))
        self.bad(lambda rows: rows[3].update(footprintBytes=0))
        self.bad(lambda rows: rows[0].update(footprintBytes=9600*M))
        self.bad(lambda rows: rows[1].pop("owners"))

    def test_incomplete_and_illegal_success(self):
        self.bad(lambda rows: rows.pop())
        self.bad(lambda rows: rows.reverse())
        spec,rows=panel(extra=ROOM+1)
        with self.assertRaisesRegex(ValueError,"after insufficient"):
            review(spec,rows+panel()[1][-1:])
        for key,arg in (("source","0"*64),("ceiling",12<<30),("a",16416)):
            with self.assertRaises(ValueError):
                review(dict(spec,**{key:arg}),rows)


if __name__=="__main__":
    unittest.main()
