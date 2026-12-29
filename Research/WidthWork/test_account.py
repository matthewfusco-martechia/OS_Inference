"""Reject stale inputs and keep wrong requests in both clock denominators."""
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

W=runpy.run_path(str(Path(__file__).with_name("account.py")))


class Counts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=W["read"]()
        cls.result=W["accounting"](*cls.raw)

    def test_actual_chain(self):
        a,b=(self.result["profiles"][k] for k in W["ARMS"])
        self.assertEqual([(x["requests"],x["correct"],x["wrong"],x["stopped"],x["exit_polls"])
                          for x in (a,b)],[(8,4,4,7,2),(8,7,1,8,0)])
        self.assertEqual([x["correct_fields"] for x in (a,b)],[28,47])
        self.assertEqual(b["allocation"]-a["allocation"],86507520)
        self.assertLess(max(x["peak_sample"] for x in (a,b)), W["CAP"])
        self.assertFalse(self.result["active_state_comparison"] or self.result["eligible_for_selection"])
        for key in ("independent_document_count","natural_answer_latency","simultaneous_service"):
            self.assertIsNone(self.result[key])

    def test_charges_errors(self):
        for k,elapsed,bad,numerator in (("g64",419.144516,194.737072,240),("k32",414.847318,47.576817,420)):
            p=self.result["profiles"][k]
            self.assertAlmostEqual(p["clocks_s"]["elapsed_s"],elapsed,places=5)
            self.assertAlmostEqual(p["wrong_process_s"],bad,places=5)
            self.assertAlmostEqual(p["correct_per_min"]["elapsed_s"],numerator/elapsed)
            self.assertLess(p["correct_per_min"]["elapsed_s"],numerator/(elapsed-bad))
            forced=sum(r["forced_completion_s"] for r in self.raw[0]["rows"] if r["arm"]==k)
            self.assertAlmostEqual(p["correct_per_min"]["forced_completion_s"],numerator/forced)

    def test_no_field_regression_and_one_unresolved_error(self):
        changes=self.result["paired_changes"]
        self.assertEqual(sum(len(r["gained"]) for r in changes.values()),19)
        self.assertFalse(any(v["lost"] for v in changes.values()))
        self.assertEqual(sum(v["strict_change"] for v in changes.values()),3)
        self.assertEqual(changes["archive_logbook"]["strict_change"],0)
        self.assertEqual(len(changes["archive_logbook"]["gained"]),3)
        self.assertEqual({k for k,r in changes.items() if r["strict_change"]==1},
                         {"agent_a","archive_dictionary","chat"})

    def test_pooled_mean_does_not_pass_both_orders(self):
        groups=self.result["first_arm_and_omissions"]
        self.assertEqual(len(groups),11)
        self.assertFalse(self.result["original_timing_gate"])
        for key in ("ttft_mean_delta_s","forced_mean_delta_s"):
            self.assertLess(groups["all"][key],0)
            self.assertGreater(groups["g64"][key],0)
            self.assertLess(groups["k32"][key],0)
        self.assertGreater(groups["omit_chat"]["ttft_mean_delta_s"],0)
        self.assertTrue(all(v["correct_delta_per_process_minute"]>0 for v in groups.values()))

    def test_missing_pair_or_profile(self):
        rows=self.raw[0]["rows"]
        for subset in ([],rows[:-1],rows[:1]*2,rows[1:3],rows[:1]+rows[4:5]):
            with self.assertRaises(ValueError):
                W["summary"](subset)

    def test_receipt_mismatches(self):
        for key,name,value in (("plan","jobs",[]),("trace","previous_sha256",None),
                ("attempt","index",1),("trace","exit_code",7),("trace","swapouts",1),
                ("trace","power_end",None),("trace","sampled_peak_bytes",W["CAP"]),
                ("result","reused_tokens",10),("result","token_ids",[]),("result","ttft_s",0)):
            with self.subTest(name=name):
                r,h,d=deepcopy(self.raw)
                d["plan.json" if key=="plan" else "00."+key+".json"][name]=value
                with self.assertRaises(ValueError):
                    W["accounting"](r,h,d)

    def test_grades_clock_or_selection_drift(self):
        for key,val in (("complete",False),("no_mean_loss",True),("release_qualified",True),
                        ("matched_ids",1023),("matched_through_stop",15)):
            r,h,d=deepcopy(self.raw)
            r[key]=val
            with self.assertRaises(ValueError):
                W["accounting"](r,h,d)
        for key,val in (("correct",9),("matched_anchor",False),("through_stop_sha256",""),
                        ("elapsed_s",-1),("ttft_s",float("nan")),("forced_completion_s",0)):
            r,h,d=deepcopy(self.raw)
            r["rows"][0][key]=val
            with self.assertRaises(ValueError):
                W["accounting"](r,h,d)

    def test_index_substitution(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            (root/"index.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError,"unverified"):
                W["read"](root)


if __name__=="__main__":
    unittest.main()
