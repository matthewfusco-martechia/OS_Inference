"""Portable checks. No compiler or device."""
from copy import deepcopy
import json
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
B = runpy.run_path(str(HERE/"budget.py"))


class TestEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proof, cls.data = B["evidence"]()
        cls.ac = cls.data["plan"]["checkpoint"]
        cls.reg = runpy.run_path(str(B["ROOT"]/"scripts/project/registration.py"))
        cls.plan = json.loads((B["SEALED"]/"plan.json").read_bytes())
        cls.rows = [json.loads((B["SEALED"]/f"0{i}.json").read_bytes()) for i in range(3)]

    def test_scope(self):
        self.assertEqual(self.proof["matched_receipts"],3)
        self.assertEqual(self.proof["mapped_bytes"],[5354389504,2953527296])
        self.assertEqual(self.proof["charged_rounding_bytes"],18284)
        self.assertFalse(self.proof["dispatch_allowed"])
        self.assertIsNone(self.proof["whole_device_bound_bytes"])
        slots = self.proof["slots"]
        self.assertEqual(set(map(int,slots)),set(range(20))-{0,1,10,11})
        for t in slots.values():
            self.assertEqual(t["mapping_plus_cli_kv_bytes"],8307916800+t["allocated_kv_bytes"])
            self.assertEqual(t["with_protected_chat_bytes"]-8307916800,
                             566231040 if t["n"]==8192 else 1675100160)

    def test_no_transfer_on_changed_identity(self):
        for mutation in ("shard","order","execution","manifest","binary","registration"):
            ac,plan = deepcopy(self.ac),deepcopy(self.plan)
            if mutation=="shard":
                ac["inputs_sha256"][B["SHARDS"][1]]="0"*64
            if mutation=="order":
                ac["order"].reverse()
            if mutation=="execution":
                ac["execution"]="other"
            if mutation=="manifest":
                ac["manifest_sha256"]="0"*64
            if mutation=="binary":
                ac["binary_sha256"]=plan["binary"]
            if mutation=="registration":
                plan["checkpoint"]="0"*64
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                B["match"](self.reg,ac,plan,self.rows)

    def test_bad_span_and_omitted_receipt(self):
        for mutation in ("missing","wrong_page","same_total","wrong_binary","short_raw"):
            rows=deepcopy(self.rows)
            m=rows[0]["marker"]["metrics"]
            if mutation=="missing":
                rows.pop()
            if mutation=="wrong_page":
                m["page_bytes"]=4096
            if mutation=="same_total":
                m["mapped_bytes"][0]+=16384
                m["mapped_bytes"][1]-=16384
            if mutation=="wrong_binary":
                rows[1]["trace"]["binary_sha256"]="0"*64
            if mutation=="short_raw":
                m["shard_bytes"][0]-=1
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                B["match"](self.reg,self.ac,self.plan,rows)

    def test_patch_pinned(self):
        stored = json.loads((HERE/"result.json").read_bytes())
        self.assertEqual(B["digest"](B["proposed"]().encode()),stored["patch_sha256"])
        copies = B["versions"]()
        self.assertEqual(B["digest"](copies[B["POLICY"]][1].encode()),stored["candidate_policy_sha256"])
        for i in (0,1):
            self.assertEqual(B["versions"]({k:v[i] for k,v in copies.items()}),copies)
        mixed = {k:v[0] for k,v in copies.items()}
        mixed[B["POLICY"]] = copies[B["POLICY"]][1]
        with self.assertRaises(ValueError):
            B["versions"](mixed)
        mixed[B["NATIVE"]] += "\n"
        with self.assertRaises(ValueError):
            B["versions"](mixed)

    def test_host_and_consumers_after_patch(self):
        # Simulate only the seven exact proposed copies. Do not repin test inputs,
        # change the filesystem or modify any of the original verification functions.
        files = {B["RESEARCH"]/k:v[1].encode() for k,v in B["versions"]().items()}
        read,run = Path.read_bytes,runpy.run_path
        def overlay(path):
            return files[path] if path in files else read(path)
        def load(name,*args,**kwargs):
            if Path(name) not in files:
                return run(name,*args,**kwargs)
            ns = dict(__name__="isolated",__file__=str(name))
            exec(compile(files[Path(name)],str(name),"exec"),ns)
            return ns
        with patch.object(Path,"read_bytes",overlay),patch.object(runpy,"run_path",load):
            self.assertEqual(B["evidence"]()[0],self.proof)
            cold=load(B["RESEARCH"]/"ProjectColdAdmission/replay.py")
            self.assertEqual(cold["review"]()["disposition"],"NotBounded")
            bound=load(B["RESEARCH"]/"ProjectBoundedRoute/route.py")
            self.assertFalse(bound["offline"]()["dispatch_allowed"])
            restore=load(B["RESEARCH"]/"ProjectRestoreAdmission/check.py")
            for name,pin in restore["PIN"].items():
                restore["source"](B["RESEARCH"]/name,pin)


if __name__=="__main__":
    unittest.main()
