"""Public summaries only. Reject evidence mixing, stale studies and missing reservations."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import runpy
import unittest

HERE=Path(__file__).resolve().parent
D=runpy.run_path(str(HERE/"decision.py"))
ROOT=D["ROOT"]
CAP=D["CAP"]
AC,FIRST,FAST=D["AC"],D["FIRST"],D["FAST"]
DECIDE=D["decide"]
PINS=json.loads((HERE/"pins.json").read_bytes())
PROFILES=D["review"]()["profiles"]


def request(i):
    return dict(D["example"](deepcopy(PROFILES[i]["ticket"])),
                other_reserved_bytes=0,chat_scratch_bytes=0)


class Cases(unittest.TestCase):
    def no_live_winner(self,r):
        self.assertEqual(r["action"],"existing_policy")
        self.assertIsNone(r["live_winner"])
        self.assertFalse(r["grant"] or r["launch"])
        self.assertTrue(r["blockers"])

    def test_same_profile_history_only(self):
        results=D["review"]()
        self.assertEqual([p["strict"] for p in PROFILES],[2,0,3])
        self.assertEqual([p["truncated"] for p in PROFILES],[0,2,0])
        self.assertEqual([p["correct_fields"] for p in PROFILES],[30,8,23])
        self.assertEqual([p["separate_active_pairs"] for p in PROFILES],[1,1,4])
        self.assertEqual([p["timed_active_proof_pairs"] for p in PROFILES],[0]*3)
        for i,alternative in enumerate(("m5extended","m5attnl","K32/V64 native")):
            r=DECIDE(request(i))
            self.assertEqual(r["historical_comparator"],alternative)
            self.assertIn("incorrect_or_capped",r["blockers"])
            self.assertIn("no_same_request_state",r["blockers"])
            self.assertIn("no_verified_peak_bound",r["blockers"])
            self.no_live_winner(r)
        self.assertEqual([r["observed_host_gap_bytes"] for r in results["resources_example"]],
                         [0,64373792,186778584])
        self.assertEqual(results["excluded"][FIRST]["accepted"],7)
        self.assertEqual(results["excluded"]["control8k-01"]["changed_ids"],32)

    def test_registration_does_not_identify_attempt(self):
        old=PINS["studies"][FIRST]
        data=request(2)
        self.assertEqual(old["catalog"]["registration"],data["ticket"]["registration"])
        self.assertNotEqual(old["catalog"]["stamp"],data["ticket"]["stamp"])
        for field,value in (("study",FIRST),("stamp",old["catalog"]["stamp"]),
                            ("summary_sha256",old["summary_sha256"])):
            changed=request(2)
            changed["ticket"][field]=value
            self.assertIsNone(DECIDE(changed)["historical_comparator"])
        data["ticket"]=dict(study=FAST,registration=data["ticket"]["registration"])
        self.assertIsNone(DECIDE(data)["historical_comparator"])

    def test_no_scope_or_resource_grafts(self):
        for key,value in (("host","Apple M4"),("ram_bytes",24<<30),("power","Battery Power"),
                          ("model","different"),("n",8192),("width",2048),("forced_ids",63),
                          ("reused_ids",1),("reused_ids",False),("k_group",64),("v_group",32),
                          ("phase","shared"),("kv_bits",16),("pitch",32768),
                          ("task","dictionary"),("grant",True)):
            candidate=request(2)
            candidate["ticket"][key]=value
            self.assertIsNone(DECIDE(candidate)["historical_comparator"],key)
        for key in request(0):
            incomplete=request(0)
            del incomplete[key]
            self.assertIsNone(DECIDE(incomplete)["historical_comparator"])
        for value in (True,-1,1.0,1<<80):
            self.assertIsNone(DECIDE(dict(request(0),other_reserved_bytes=value))["historical_comparator"])
        self.assertRaises(ValueError,D["parse"],'{"x":1,"x":2}')

    def test_no_credits_from_another_stage(self):
        result=D["review"]()
        for name in result["excluded"]:
            cfg=request(1)
            pin=PINS["studies"][name]
            cfg["ticket"].update(study=name,registration=pin["catalog"]["registration"],
                               stamp=pin["catalog"]["stamp"],summary_sha256=pin["summary_sha256"])
            self.assertIsNone(DECIDE(cfg)["historical_comparator"],name)
        self.assertFalse(result["excluded"]["sharedk32-32704-01"]["timing_eligible"])

    def test_boundaries_and_geometry(self):
        for i,required in enumerate((566231040,1675100160,1768161280)):
            cfg=request(i)
            mem=PROFILES[i]["minimum"]
            self.assertEqual(mem["kv_with_chat_bytes"],required)
            cfg["kv_bytes"]=required
            cfg["process_bytes"]=mem["rounded_up_sample_bytes"]+1
            cfg["host_bytes"]=mem["rounded_up_sample_bytes"]+mem["protected_chat_bytes"]
            self.assertIsNotNone(DECIDE(cfg)["historical_comparator"])
            for field,reason in (("kv_bytes","protected_kv"),("process_bytes","sample_veto_process"),
                                 ("host_bytes","sample_veto_host")):
                smaller=dict(cfg)
                smaller[field]-=1
                r=DECIDE(smaller)
                self.assertIsNone(r["historical_comparator"])
                self.assertIn(reason,r["blockers"])
        self.assertEqual(PROFILES[2]["minimum"]["project_kv_with_chat_bytes"],1718353920)
        for forged in (1718353920,1768161280-(45<<20)):
            self.assertIn("protected_kv",DECIDE(dict(request(2),kv_bytes=forged))["blockers"])


class Mutation(unittest.TestCase):
    def test_catalog_changes_without_any_raw_inputs(self):
        # Mutate only in memory. Verify a newly discovered attempt on the
        # same plan invalidates the register even with untouched summaries.
        original=D["public"]
        def decide_after(change):
            def overlay(path,pin=None):
                raw=original(path,pin)
                if path.name=="catalog.json":
                    catalog=json.loads(raw)
                    change(catalog["studies"])
                    return json.dumps(catalog).encode()
                return raw
            with patch.dict(DECIDE.__globals__,public=overlay):
                return DECIDE(request(2))
        for mutation in (lambda rows:rows.pop(FIRST),
                         lambda rows:rows[FIRST].update(stopped=False),
                         lambda rows:rows[FAST].update(stamp=rows[FIRST]["stamp"]),
                         lambda rows:rows.update(extra=rows[FAST])):
            self.assertIsNone(decide_after(mutation)["historical_comparator"])
        self.assertIsNotNone(decide_after(lambda rows:rows.update(
            extra={"registration":"b"*64}))["historical_comparator"])

    def test_missing_or_corrupt_summary(self):
        with TemporaryDirectory(dir=HERE) as temp:
            path=Path(temp)
            self.assertIsNone(DECIDE(request(0),path)["historical_comparator"])
            target=path/"summary.json"
            target.write_text('{"timing_eligible":true}')
            pin=PINS["studies"]["tight-01"]["summary_sha256"]
            self.assertRaises(ValueError,D["public"],target,pin)
        _,rows,_=D["load"](ROOT)
        rows[FAST]["prior"]["plan"]="b"*64
        self.assertRaises(ValueError,D["lineage"],rows)


if __name__=="__main__":
    unittest.main()
