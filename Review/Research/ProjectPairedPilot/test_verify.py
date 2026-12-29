"""Independent paired-step replay checks. No model, arithmetic or live registration."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

HERE=Path(__file__).resolve().parent
P=runpy.run_path(str(HERE/"verify.py"))
M=runpy.run_path(str(HERE.parent/"ProjectPairedHost/contract.py"))
review,mock=P["review"],M["mock"]


class Verify(unittest.TestCase):
    def setUp(self):
        self.serial=review(0,mock(0))

    def reject(self,i,edit):
        e=deepcopy(mock(i))
        edit(e)
        with self.assertRaises(ValueError):
            review(i,e,self.serial if i else None)

    def test_prefix_and_asymmetry(self):
        a,b=P["anchors"]()
        self.assertEqual(a[-1][:21],b[-1][:21])
        self.assertEqual(self.serial["seeds"],[23,17])
        self.assertEqual(self.serial["final_ids"],[[18],[22]])
        self.assertEqual(P["commands"](),M["commands"]())
        self.assertEqual(P["budget"]()["required_bytes"],1057.5*2**20)
        self.assertEqual(P["budget"]()["scratch_bytes"],23101440)

    def test_all_orders(self):
        rows=[self.serial]+[review(i,mock(i),self.serial) for i in range(1,10)]
        self.assertEqual(sum(x["callbacks"] for x in rows),452)
        self.assertEqual([x["received_mask"] for x in rows],[3,3,3,3,0,0,2,2,1,1])
        self.assertEqual([x["command_count"] for x in rows],[2,2,1,1,0,0,1,1,1,1])
        self.assertTrue(all(x["step_ns"]>0 for x in rows))
        for i in range(1,10):
            with self.assertRaises(ValueError):
                review(i,mock(i))

    def test_branch_bindings(self):
        self.reject(0,lambda r:r["branches"].reverse())
        self.reject(0,lambda r:r["branches"][1]["control_ids"].__setitem__(-1,23))
        for i in (1,2,3,6,7,8,9):
            slot=1 if i in (6,7) else 0
            self.reject(i,lambda r:r["branches"][slot]["ids"].__setitem__(-1,[22,18][slot]))
            self.reject(i,lambda r:r["branches"][slot].update(active_sha256="e"*64))
        for i in range(10):
            self.reject(i,lambda r:r["branches"][0].update(prepared_sha256="e"*64))
            self.reject(i,lambda r:r["branches"][0].update(held_sha256="e"*64))
            self.reject(i,lambda r:r["branches"][0].update(active_tokens=8215))

    def test_denied_delivery_is_never_credited(self):
        for i in range(4,10):
            s=int(i>=8)
            self.reject(i,lambda r:r["branches"][s].update(active_sha256=self.serial["final"][s]))
            self.reject(i,lambda r:r["branches"][s]["ids"].append((18,22)[s]))
            self.reject(i,lambda r:r["counts"].update(accepted_mask=3))
            self.reject(i,lambda r:r["counts"].update(revoked_mask=0))
        self.reject(4,lambda r:r["commit_ns"].append(301))
        self.reject(7,lambda r:r["counts"].update(drained=0))
        self.reject(9,lambda r:r["counts"].update(staged_mask=1))

    def test_chronology(self):
        self.reject(0,lambda r:r["commit_ns"].__setitem__(1,309))
        self.reject(1,lambda r:r["drain_ns"].reverse())
        self.reject(2,lambda r:r["branches"][0]["callback_ns"].__setitem__(-1,305))
        self.reject(3,lambda r:r["branches"][0]["callback_ns"].__setitem__(-1,401))
        self.reject(5,lambda r:r["branches"][1]["control_ns"].__setitem__(0,100))
        self.reject(8,lambda r:r.update(end_ns=400))
        self.reject(9,lambda r:r.update(start_ns=True))

    def test_quota_and_retirement(self):
        for field in P["PEAKS"]:
            self.reject(2,lambda r:r.update({field:12<<30}))
            self.reject(0,lambda r:r.update({field:False}))
        for k in P["budget"]():
            self.reject(1,lambda r:r["memory"].update({k:r["memory"][k]+1}))
        for k in mock(2)["counts"]:
            self.reject(2,lambda r:r["counts"].update({k:r["counts"][k]+1}))

    def test_identity_and_schema(self):
        for k in ("manifest_sha256","checkpoint_sha256","profile","run","order","arm","fault","status"):
            self.reject(3,lambda r:r.update({k:"foreign"}))
        self.reject(1,lambda r:r.update(schema=True))
        self.reject(8,lambda r:r.update(extra="unknown"))
        self.reject(2,lambda r:r["branches"][0].update(foreign=1))
        self.reject(2,lambda r:r["branches"][1].update(slot=True))


if __name__=="__main__":
    unittest.main()
