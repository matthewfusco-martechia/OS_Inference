"""Exercise the real observer's seal and replay with CPU fixtures. No engine or wall measurements."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

HERE=Path(__file__).resolve().parent
S=runpy.run_path(str(HERE/"score.py"))
fixtures=S["OBS"]/"test_observer.py"
if sha256(fixtures.read_bytes()).hexdigest()!="dd9fafb9a36ff2ad0f98e3a11483be03dc4f9906b04e1d0834de4e69d00b87ab":
    raise ValueError("changed synthetic generator")
T=runpy.run_path(str(fixtures))
R=S["R"]
PIN=T["PIN"]
NS=10**9


def report(limit=48,mutate=None,torn=False):
    with TemporaryDirectory(dir=HERE) as tmp:
        root=Path(tmp)
        prior=T["archive"](root,limit,mutate)
        if torn:
            mark=R["ticket"](PIN,prior,T["J"][limit])
            T["O"]["put"](root/f"{limit:02}.started",R["encode"](mark))
        _,facts=R["review"](root,PIN,T["render"],allow_torn=True)
        seal={k:facts[k] for k in ("pin","evidence","terminal","observed")}
        T["O"]["put"](root/"seal.json",R["encode"](seal))
        return R["replay"](root,PIN,seal["evidence"],T["render"])


def review(data,*budgets):
    return S["review"](data,PIN,data["evidence"],visible_budgets_ns=budgets)


def replace(index,ids):
    def mutate(i,rec):
        if i==index:
            rec.update(T["sample"](T["J"][i],rec["ticket"],ids))
    return mutate


class Test(unittest.TestCase):
    def test_exit_bounds_engine_work_only(self):
        data=report()
        r=data["rows"][0]
        edge=r["go_ns"]+r["engine_drain_ns"]
        self.assertLess(edge,r["launch_to_host_drain_ns"])
        r["launch_to_exit_seen_ns"]=edge
        review(data)
        r["launch_to_exit_seen_ns"]=edge-1
        with self.assertRaisesRegex(ValueError,"before engine drain"):
            review(data)

    def test_complete_exclusions_and_cost(self):
        data=report()
        r=review(data,NS,2*NS)
        self.assertTrue(r["complete"])
        self.assertIsNone(r["energy_j"])
        self.assertFalse(r["release"])
        self.assertTrue(r["availability"]["8192/forced"]["three_way"])
        self.assertEqual(r["availability"]["32704/natural"]["unmatched"],["mlx"])
        g=r["groups"]["32704/forced/mlx"]
        self.assertEqual((g["excluded"],len(g["archived_exclusions"]),g["attempted"]),(4,4,0))
        self.assertIsNone(g["correct_per_observer_minute"])
        self.assertIsNone(g["observed_elapsed_ns"])
        f,n=[r["groups"][f"8192/{m}/original"] for m in ("forced","natural")]
        self.assertEqual(f["forced_work"]["decode_ids"],252)
        self.assertIsNone(n["forced_work"])
        self.assertEqual(n["stopped_correct"],1)
        self.assertEqual(n["all_attempts_elapsed_ns"],8*NS)
        self.assertEqual(n["correct_per_observer_minute"],7.5)
        self.assertEqual(n["correct_waits"]["dictionary"]["launch_ns"],NS+1000+55*20)
        self.assertEqual(n["correct_waits"]["dictionary"]["prepared_ns"],NS-1000+55*20)
        self.assertEqual(n["correct_waits"]["dictionary"]["engine_stop_ns"],155)
        self.assertIsNone(n["conditional_correct"]["launch_to_correct_ns"]["total"])
        self.assertEqual(n["visible_budgets_ns"][str(NS)]["launch"]["within"],0)
        self.assertEqual(n["visible_budgets_ns"][str(NS)]["prepared"]["within_and_correct"],1)
        self.assertEqual(n["visible_budgets_ns"][str(2*NS)]["launch"]["within_and_correct"],1)
        self.assertNotIn("token_ids",json.dumps(r,allow_nan=False))

    def test_empty_stop_and_unseen_text(self):
        r=review(report(13,replace(12,[151645])),5*NS)
        g=r["groups"]["8192/natural/original"]
        self.assertEqual((g["wrong_stopped"],g["no_visible"],g["unrun"]),(1,1,3))
        self.assertEqual(g["valid_waits"]["launch_to_visible_ns"]["observed"],0)
        self.assertIsNone(g["valid_waits"]["launch_to_visible_ns"]["observed_sum"])
        self.assertEqual(g["correct_waits"],{})
        self.assertEqual(r["prefix"]["0"],"drift")
        self.assertIsNone(g["correct_per_observer_minute"])

    def test_capped_exact_is_not_stopped(self):
        ids=T["S"][0]["token_ids"][:55]+[220]*9
        g=review(report(24,replace(12,ids)))["groups"]["8192/natural/original"]
        self.assertEqual((g["capped_exact"],g["stopped_correct"]),(1,0))
        self.assertEqual(g["correct_per_observer_minute"],0)
        self.assertIsNone(g["conditional_correct"]["launch_to_correct_ns"]["observed_sum"])
        self.assertNotIn("dictionary",g["correct_waits"])

    def test_forced_suffix_has_no_credit(self):
        def extra(i,rec):
            if i==0:
                replace(0,[151643]+T["S"][0]["token_ids"][:63])(i,rec)
        g=review(report(12,extra))["groups"]["8192/forced/original"]
        self.assertEqual(g["task_disposition"]["dictionary"],"wrong_stopped")
        self.assertEqual(g["forced_work"]["decode_ids"],252)
        self.assertEqual(g["correct_waits"],{})

    def test_empty_partial_and_torn(self):
        empty=review(report(0))
        self.assertFalse(empty["complete"])
        self.assertEqual(sum(g["attempted"] for g in empty["groups"].values()),0)
        r=review(report(10,torn=True))
        g=r["groups"]["8192/forced/original"]
        self.assertEqual((r["terminal"],g["attempted"],g["failed"],g["unknown_attempt_costs"]),(10,4,1,1))
        self.assertEqual(g["observed_elapsed_ns"],6*NS)
        self.assertIsNone(g["all_attempts_elapsed_ns"])
        self.assertIsNone(g["correct_per_observer_minute"])

    def test_guard_failure_remains_spent(self):
        def budget(i,item):
            item["monitor"]["samples"][-1][1]=12<<30
        r=review(report(1,budget))
        g=r["groups"]["8192/forced/original"]
        self.assertTrue(g["failures"][0]["uncredited_correct"])
        self.assertEqual(g["failures"][0]["reason"],"budget")
        self.assertEqual((g["stopped_correct"],g["observed_elapsed_ns"]),(0,2*NS))
        self.assertFalse(g["complete"])
        self.assertEqual(g["correct_waits"],{})

    def test_torn_cpu_exclusion_gets_no_sensor_or_elapsed_cost(self):
        r=review(report(26,torn=True))
        g=r["groups"]["32704/forced/mlx"]
        self.assertEqual(r["terminal"],26)
        self.assertEqual(len(g["archived_exclusions"]),4)
        self.assertTrue(g["failures"][0]["archive_exclusion"])
        self.assertIsNone(g["observed_elapsed_ns"])
        self.assertIsNone(g["live_peak_bytes"])

    def test_visible_before_deadline_but_correct_answer_after_it(self):
        ns=NS+1100
        g=review(report(12),ns)["groups"]["8192/forced/original"]
        x=g["visible_budgets_ns"][str(ns)]["launch"]
        self.assertEqual((x["within_and_correct"],x["correct_by_deadline"]),(1,0))

    def test_denominator_charges_timeout(self):
        def timeout(i,item):
            if i==10:
                item["clock"]=T["W"]["failed"](T["S"][13],"forced","timeout",R["TIMEOUT"],-9,19)
                item["monitor"].update(wall_ns=R["TIMEOUT"],exit_seen_ns=R["TIMEOUT"])
        r=review(report(11,timeout))
        g=r["groups"]["8192/forced/original"]
        self.assertEqual(g["all_attempts_elapsed_ns"],1506*NS)
        self.assertAlmostEqual(g["correct_per_observer_minute"],60/1506)
        self.assertEqual(g["failed"],1)
        self.assertFalse(g["complete"])
        self.assertNotIn("original",r["availability"]["8192/forced"]["complete_configurations"])
        self.assertIsNone(g["forced_work"])

    def test_reject_drift(self):
        data=report()
        for key,value in (("arm","llama"),("policy","natural"),("ids",63),("stop_index",5),
                          ("credit",False),("prepared_to_id_ns",12),("engine_stop_ns",300),
                          ("launch_to_correct_ns",1),("guard","power"),("samples",1)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                copy=deepcopy(data)
                copy["rows"][0][key]=value
                review(copy)
        for x in ([0],[True],[NS,NS]):
            with self.assertRaises(ValueError):
                review(data,*x)
        with self.assertRaises(ValueError):
            S["review"](data,PIN,"a"*64)


if __name__=="__main__":
    unittest.main()
