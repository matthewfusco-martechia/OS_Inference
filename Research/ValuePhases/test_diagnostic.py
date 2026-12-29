"""Synthetic envelopes reuse only published output trajectories. No device access."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

C = runpy.run_path(str(Path(__file__).resolve().with_name("contrast.py")))
M = C["M"]


def h(*parts):
    return sha256(str(parts).encode()).hexdigest()


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank, cls.anchor = M["baseline"]()

    def records(self, a=32, b=64):
        rows = []
        for i,(p,d,on) in enumerate(C["ORDER"]):
            prompt,_ = M["roots"](self.anchor[p])
            before,after = M["roots"](self.anchor[d])
            if p != d:
                before,after = h(p,d,"before"),h(p,d,"after")
            reference = self.anchor[(64,32,a,b)[i//2]]
            ids = reference["token_ids"][:]
            obs = reference["decision"]
            rows.append(dict(index=i,p=p,d=d,observe=on,
                prompt_sha256=self.bank["choice-01"]["cases"][2]["state"]["prompt_sha256"],
                ids=ids, access=M["shape"](p,d), supervised=True, failures=[],
                ledger_peak=M["budget"](d)["required"],process_peak=11<<30,
                state=dict(p_stream=prompt,p_keys=h(p,"keys"),singleton_output=h(p,"single"),
                           projection_source=h(p,"v"),d_layer0=h(d),d_prompt=before,
                           d_unchanged=before,d_final=after),
                witness=dict(counts=C["counts"](p,d),unequal_first_layer_v_words=int(p!=d))
                        if on else None,
                decision=dict(index=43,consumed=ids[42],emitted=ids[43],first=obs["birch"]["score"],
                              second=obs["cedar"]["score"],outside=0.0) if on else None))
        return rows

    def test_public(self):
        x=M["public"]()
        self.assertEqual(x["observed_digit_margins"],{"64":5.25,"32":-4})
        self.assertEqual(x["prior_dictionary"]["value"],8)
        self.assertEqual(x["prior_dictionary"]["joint"],6)
        self.assertIsNone(x["prompt_only_effect"])
        self.assertTrue(x["v32"]["diagnostic_only"])
        self.assertFalse(x["common_history_at_48"])
        self.assertNotIn("token_ids",json.dumps(x))

    def test_mutated_record_rejected_at_file_boundary(self):
        with patch.object(Path,"read_bytes",return_value=b"{}"):
            with self.assertRaisesRegex(ValueError,"report digest"):M["published"]("choice-01")

    def test_do_not_borrow_states(self):
        for name,i in [("lh-01",1),("digit-01",3),("choice-01",3),("hsk-01",0),("hsv-01",1)]:
            bank=deepcopy(self.bank)
            bank[name]["cases"][i]["state"]["prefill_sha256"]=h(i)
            with self.assertRaises(ValueError):M["checked_controls"](bank)
        bank=deepcopy(self.bank)
        bank["digit-01"]["cases"][3]["earlier_active_match"]=True
        with self.assertRaises(ValueError):M["checked_controls"](bank)

    def test_model_bound(self):
        self.assertEqual([M["budget"](w)["required"] for w in (64,32)],[2472034304,2566406144])
        for w in (32,64):
            q=M["budget"](w)
            self.assertTrue(q["slack"] > 0)
            alt=40*M["PITCH"]*(512+4096//(96-w))
            self.assertGreater(q["parts"]["prompt"]+q["parts"]["future_reserve"]+alt+
                               359006208,M["CAP"])

    def test_independent_geometry(self):
        s=M["shape"](32,64)
        self.assertEqual(s["earlier_chunks"],[32,585,9795502080//128])
        self.assertEqual(s["singleton"],[32,40,1339514880//128])
        self.assertEqual(s["native_prompt"],[64,2520,82414080*8])
        self.assertEqual(s["native_prior"],[64,2480,78120*8])
        self.assertEqual(s["native_current"],[64,2520,2520*8])
        self.assertEqual(s["final_rows"],32767)

    def test_both_diagonals_permit_all_patterns(self):
        for pair,label in [((32,64),"prompt"),((64,32),"decoder"),
                           ((32,32),"both_singles"),((64,64),"requires_joint")]:
            r=C["summarize"](self.records(*pair))
            self.assertEqual(r["digit_pattern"],label)
            self.assertEqual(r["margin_effects"]["observed_joint_delta"],-9.25)
            self.assertEqual([t["decision_48"] for t in r["observations"][:2]],["stop","ineligible"])
            self.assertIsNone(r["joint_stop_effect"])
            self.assertFalse(r["release_qualified"] or r["device_authorized"])

    def test_incomplete_or_unverified(self):
        for i in range(8):
            with self.assertRaises(ValueError):C["summarize"](self.records()[:i])
        for k,v in (("supervised",False),("failures",["power"]),("ledger_peak",M["CAP"]+1),
                    ("ledger_peak",0),("process_peak",M["LIMIT"]),("index",True),
                    ("prompt_sha256",h("wrong"))):
            rows=self.records()
            rows[1][k]=v
            with self.assertRaises(ValueError):C["summarize"](rows)
        rows=self.records()
        rows[0],rows[2]=rows[2],rows[0]
        with self.assertRaises(ValueError):C["summarize"](rows)

    def test_exact_suffix_and_both_snapshots(self):
        for key in ("d_prompt","d_unchanged","p_stream","singleton_output",
                    "p_keys","projection_source","d_layer0"):
            rows=self.records()
            for row in rows[4:6]:row["state"][key]=h(key)
            with self.assertRaises(ValueError,msg=key):C["summarize"](rows)
        for i in range(4):
            rows=self.records()
            rows[i]["ids"][63]+=1
            with self.assertRaises(ValueError):C["summarize"](rows)
        for i in range(8):
            rows=self.records()
            rows[i]["state"]["d_final"]=h("different")
            with self.assertRaises(ValueError):C["summarize"](rows)
        rows=self.records()
        for r in rows[4:6]:r["state"]["d_final"]=rows[0]["state"]["d_final"]
        with self.assertRaises(ValueError):C["summarize"](rows)

    def test_cannot_skip_or_move_singleton_and_decode(self):
        for phase in M["shape"](32,64):
            rows=self.records()
            del rows[4]["access"][phase]
            with self.assertRaises(ValueError):C["summarize"](rows)
        for k in C["counts"](32,64):
            rows=self.records()
            rows[5]["witness"]["counts"][k]=1
            with self.assertRaises(ValueError):C["summarize"](rows)
        rows=self.records()
        rows[5]["witness"]["unequal_first_layer_v_words"]=0
        with self.assertRaises(ValueError):C["summarize"](rows)

    def test_prior_drift_or_tie_gives_no_effect(self):
        for change in ("prior","stop","tie"):
            rows=self.records()
            if change=="tie":
                rows[5]["decision"]["first"]=rows[5]["decision"]["second"]
            else:
                for row in rows[4:6]:row["ids"][41]=151645 if change=="stop" else 99
            result=C["summarize"](rows)
            self.assertEqual(result["digit_pattern"],"inconclusive")
            self.assertIsNone(result["margin_effects"])

    def test_bad_decision_or_observer(self):
        for k,v in (("first",float("nan")),("first",48.249),("second",42),
                    ("outside",77),("index",42),("emitted",1),("consumed",1)):
            rows=self.records()
            rows[5]["decision"][k]=v
            with self.assertRaises(ValueError):C["summarize"](rows)
        rows=self.records()
        rows[7]["ids"][63]+=1
        with self.assertRaises(ValueError):C["summarize"](rows)


if __name__ == "__main__":
    unittest.main()
