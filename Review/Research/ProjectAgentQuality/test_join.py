"""Mutate validated fields after file verification to test the semantic checks."""
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
M = runpy.run_path(str(HERE/"join.py"))


class Join(unittest.TestCase):
    def test_pinned_bank(self):
        result = M["review"]()
        self.assertEqual(result["distinct_prompts"],2)
        self.assertEqual(result["score_by_prompt"],{
            "g64":dict(exact_of_2=1,positions_of_8=4,anywhere_of_8=6),
            "bf16":dict(exact_of_2=2,positions_of_8=8,anywhere_of_8=8),
            "k32":dict(exact_of_2=2,positions_of_8=8,anywhere_of_8=8)})
        a,b = result["quality"].values()
        self.assertEqual(a["k32_first_change_from_g64"],4)
        self.assertIsNone(a["k32_first_change_from_bf16"])
        self.assertEqual(b["k32_first_change_from_g64"],31)
        self.assertEqual(b["k32_first_change_from_bf16"],32)
        self.assertEqual(sum(d.get("forced_prefix_hit_agent_a",0) for d in result["parity_checks"].values()),11)
        self.assertEqual(sum(d.get("natural_prefix_hit_agent_a",0) for d in result["parity_checks"].values()),0)
        self.assertFalse(result["release_qualified"] or result["scheduled_k32_evaluated"])

    def reject(self,suffix,*edits):
        for path in edits:
            with self.subTest(file=suffix,path=path):
                def changed(p,*args):
                    value = M["read"](p,*args)
                    if str(p).endswith(suffix):
                        z = value
                        for k in path[:-2]:
                            z = z[k]
                        z[path[-2]] = path[-1]
                    return value
                # Isolate each mutation to one private runpy namespace.
                review = runpy.run_path(str(HERE/"join.py"))["review"]
                review.__globals__["read"] = changed
                with self.assertRaises(ValueError):
                    review()

    def test_identity_anchors_and_digest(self):
        with self.assertRaises(ValueError):
            M["read"](M["ROOT"]/"project-verification/manifest.json","0"*64)
        self.reject("k32-02/data/plan.json",("jobs",14,"prompt_file_sha256","0"*64),
                    ("jobs",14,"control","index",13),("groups","key",64))
        self.reject("k32-02/data/14.result.json",("token_ids",5,0),("token_ids",63,0),("reused_tokens",30660))
        self.reject("k32-02/verified.json",("pairs",7,"control","correct_positions",2))
        self.reject("fast-k32-01/data/01.trace.json",("route","active_kv","final","planes",0,"f"*64))

    def test_natural_stop_and_active_state(self):
        self.reject("stop-32704/03.json",("events",0,"ids",-1,151643),
                    ("events",0,"active_tokens",32767),("events",0,"reused",30660))
        self.reject("c-smoke-32704-01/data/09.json",("events",0,"cache_sha256","f"*64),
                    ("events",1,"reused",30660),("events",0,"forced",True))
        self.reject("h-edge-32704-01/data/00.json",("events",0,"agent_a","status","denied"),
                    ("events",0,"final","0","cache_sha256","f"*64))
        self.reject("v7-32704/32704-reverse/results.jsonl",(2,"reused",0),
                    (2,"ids",63,0),(2,"route","shared"),(2,"case","agent_b"))

    def test_field_shift_is_not_positional_credit(self):
        row = M["read"](M["ROOT"]/"project-verification/manifest.json",M["MANIFEST"])["cases"]
        case, = [x for x in row if x["name"]=="agent_a" and x["size"]==32704]
        raw = M["ROOT"]/"project-cycle/evidence/stop-32704/"
        reg = M["read"](raw/"registry.json",M["STOP"])
        ids = M["read"](raw/"00.json",reg["files"]["00.json"])["events"][0]["ids"]
        self.assertEqual(len(M["through"](ids)),21)
        with self.assertRaises(ValueError):
            M["through"](ids[:21])
        score = dict(fields=dict.fromkeys(case["field_names"],False),exact=False,correct_positions=0,
                     predictions_sha256="8cf18ebb74ee51b27f4e562bb7126e8fc8afbcc0e823635365f85d387602cd89",
                     visible_ids=20)
        self.assertEqual(M["grade"](ids,case,score)["anywhere"],["late","private"])
        score["correct_positions"]=2
        score["fields"].update(late=True,private=True)
        with self.assertRaises(ValueError):
            M["grade"](ids,case,score)


if __name__=="__main__":
    unittest.main()
