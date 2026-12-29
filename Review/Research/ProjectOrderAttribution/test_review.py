"""Only sealed records and in-memory mutations of their metadata or outputs."""
import copy
import json
from pathlib import Path
import runpy
import unittest

M=runpy.run_path(str(Path(__file__).with_name("review.py")))
O,S,K="order-01","schema-01","k32-02"


class Attribution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=M["load"](M["BANK"])
        cls.result=M["analyze"](cls.data)

    def reject(self,path,value):
        data=copy.deepcopy(self.data)
        obj=data
        for part in path[:-1]:
            obj=obj[part]
        obj[path[-1]]=value
        with self.assertRaises(ValueError,msg=str(path)):
            M["analyze"](data)

    def test_pinned_review(self):
        self.assertEqual(self.result,json.loads(json.dumps(M["review"](),allow_nan=False)))
        self.assertEqual(self.result["ordered_documents"],1)
        for arm,expected in (("g64",[12,14,0,0,0,0,0]),("k32",[21,22,1,2,1,1,0])):
            counts=self.result["by_arm"][arm]
            self.assertEqual([counts[k] for k in ("correct_slots","present_anywhere","strict","eligible",
                             "observed_recoveries","remaining_slot_opportunities","remaining_strict_opportunities")],
                             expected)
            self.assertEqual(counts["orders"],3)
            self.assertEqual(counts["fields"],24)
            self.assertFalse(self.result["schema_only_controls"][arm]["eligible"])
        with self.assertRaises(ValueError):
            M["read"](M["BANK"]/O/"index.json",M["PINS"][S][0])

    def test_same_stop_different_prefix(self):
        cases=self.result["by_arm"]["k32"]["cases"]
        a,b=cases["original"],cases["sham"]
        self.assertEqual(a["stop_index"],b["stop_index"])
        self.assertTrue(a["eligible"] and b["eligible"])
        self.assertFalse(a["strict"])
        self.assertTrue(a["schema"]["strict"] and a["schema"]["recovered"])
        self.assertEqual(a["schema"]["stop_index"],55)
        self.assertEqual(a["schema"]["last_emitted_source"],"Elm")
        self.assertEqual(a["missing"],["Elm"])
        self.assertEqual(b["first_wrong_prefix_id_index"],42)
        self.assertFalse(b["prefix_allows_strict_completion"])
        self.assertEqual(b["missing"],["Birch"])
        self.assertEqual((b["slots"][6]["requested"],b["slots"][6]["source_index"]),("Birch",5243))
        self.assertEqual((b["slots"][6]["emitted_source"],b["slots"][6]["emitted_source_index"]),("Elm",14050))
        self.assertTrue(b["slots"][7]["anywhere"])
        self.assertEqual(b["slots"][7]["status"],"absent")
        self.assertIsNone(b["schema"])
        self.assertIsNone(cases["exchange"]["schema"])

    def test_partial_number_is_unassigned(self):
        cell=self.result["by_arm"]["g64"]["cases"]["original"]
        self.assertIsNone(cell["stop_id"])
        self.assertEqual(cell["slots"][5]["digits"],5)
        self.assertEqual(cell["slots"][5]["status"],"malformed")
        self.assertIsNone(cell["slots"][5]["emitted_source"])
        self.assertFalse(cell["eligible"])

    def test_identity_and_source_links(self):
        original=self.data[O][0]["jobs"][0]
        self.reject((O,0,"jobs",5,"prompt_file_sha256"),original["prompt_file_sha256"])
        self.reject((O,0,"jobs",2,"order"),original["order"])
        self.reject((O,0,"jobs",2,"changed_ids"),[])
        self.reject((O,0,"parent_evidence"),"0"*64)
        self.reject((S,0,"jobs",4,"prior"),self.data[S][0]["jobs"][6]["prior"])
        self.reject((S,0,"jobs",4,"group"),64)
        self.reject((K,3,12),"0"*64)
        self.reject((S,0,"checkpoint"),"0"*64)
        self.reject((O,2,1,"kv_group_size","key"),64)
        self.reject((K,2,12,"reused_tokens"),30660)

    def test_original_and_shadow_suffix_required(self):
        for name,i in ((K,12),(O,1),(S,4)):
            ids=self.data[name][2][i]["token_ids"]
            changed=ids[:-1]+[ids[-1]^1]
            self.assertEqual(M["score"](changed,"original")["correct_slots"],7)
            self.reject((name,2,i,"token_ids"),changed)
        ids=self.data[O][2][1]["token_ids"]
        self.reject((O,2,5,"token_ids"),ids)

    def test_stop_boundary_and_grammar(self):
        ids=self.data[O][2][1]["token_ids"]
        for i,t in ((0,220),(1,151643),(6,15),(47,220),(48,220)):
            mutated=list(ids)
            mutated[i]=t
            self.assertFalse(M["eligible"](mutated))
        self.assertFalse(M["eligible"](ids[:-1]))
        for stop in M["STOPS"]:
            self.assertTrue(M["eligible"](ids[:48]+[stop]+ids[49:]))

    def test_credit_requires_observed_intervention(self):
        self.reject((S,2,5,"schema_stop","raw_id"),220)
        self.reject((S,2,5,"schema_stop","replaced"),False)
        self.reject((S,2,5,"token_ids",48),151645)
        self.reject((S,2,5,"token_ids",49),21)
        self.reject((S,2,7,"schema_stop","eligible"),True)
        self.reject((S,1,"rows",5,"unassisted","exact"),True)
        self.reject((S,1,"rows",5,"observed","stop_id"),151643)
        self.reject((O,1,"cases",5,"slots","Birch","source"),"Birch")
        self.reject((O,1,"cases",1,"exact"),True)
        self.reject((O,1,"cases",1,"stop"),None)


if __name__=="__main__":
    unittest.main()
