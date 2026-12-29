from copy import deepcopy
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

with patch("subprocess.Popen",side_effect=AssertionError("no native jobs")):
    G=runpy.run_path(str(Path(__file__).resolve().with_name("check.py")))
    DATA={n:G["load"](n) for n in G["INDEX"]}
    BASE,ENDS,_,_=G["controls"](DATA)


class Checks(unittest.TestCase):
    def test_published(self):
        with patch("subprocess.Popen",side_effect=AssertionError("no native jobs")):
            a=G["audit"]()
        self.assertEqual(a["fields_and_strict_stops"],dict(g64=[12,0],k32=[21,1]))
        self.assertEqual([x["swing"] for x in a["contrasts"]],[17.75,34.125])
        for row,expected in zip(a["contrasts"],[(9,True,10,244,234),(35,False,6,248,240)]):
            x=row["geometry"]
            self.assertEqual((x["same_trailing_ids"],x["same_history_multiset"],x["changed_history_ids"],
                              x["unaffected_layer_zero_min"],x["full_partitions"]),expected)
            self.assertEqual(x["shared_merge_groups"],1)
        self.assertTrue(all(not p["treatment_measured"] for p in a["stopped_controls"].values()))
        self.assertFalse(a["launch_authorized"] or a["hardware_partial_capture"])
        self.assertIsNone(a["causal_result"])

    def test_conditioning(self):
        self.assertEqual(ENDS["sham"][48]["prefix"],"already_wrong")
        self.assertTrue(ENDS["original"][48]["first_error_here"])
        self.assertFalse(ENDS["exchange"][48]["first_error_here"])
        self.assertNotEqual(BASE["sham"][1][:42],BASE["original"][1][:42])

    def test_histories(self):
        x=BASE["original"][1]
        y=BASE["sham"][1]
        for pos in (0,41,42):
            bad=list(y)
            bad[pos]=151645
            if pos==42:
                # Wrong history with the same apparent early stop and unmatched last input.
                bad[41]=18
            with self.assertRaises(ValueError):
                G["partition"](x,bad,G["SWAPS"]["sham"],42)
        for wrong in ([32670,32670],[32670,32704],[32500,32676],[32670]):
            with self.assertRaises(ValueError):
                G["partition"](x,y,wrong,42)

    def test_reject_changed_evidence(self):
        for path,mut in [
            (("order-01",0,"jobs",5,"changed_ids"),[]),
            (("order-01",1,"cases",5,"correct_positions"),7),
            (("choice-01",2,0,"token_ids",63),-1),
            (("choice-01",2,3,"active_kv","prefill","planes",1),"1"*64),
            (("choice-01",2,1,"choice","records",0,"witness",1),32745),
            (("current-01",1,"cases",0,"state","blocks"),128),
            (("order-scale-01",1,"cases",0,"state","final_sha256"),"a"*64),
            (("recall-01",1,"failures",0,"codes"),["quality"]),
        ]:
            bad=deepcopy(DATA)
            target=bad
            for key in path[:-1]:
                target=target[key]
            target[path[-1]]=mut
            with self.subTest(path=path),self.assertRaises(ValueError):
                G["controls"](bad)

    def test_rounding(self):
        b=G["bf"]
        self.assertEqual(b(1+1/256),1)
        self.assertEqual(b(1+3/256),1+2/128)
        self.assertEqual(b(-1-1/256),-1)
        with self.assertRaises(ValueError):
            b(float("nan"))
        for order,k in (("sham",42),("exchange",48)):
            w=G["toy"](G["SWAPS"][order],k)
            self.assertEqual(w["wide"][0],w["wide"][1])
            self.assertEqual(w["rounded"][1],-w["rounded"][0])
            self.assertGreater(w["rounded"][1],0)
        with self.assertRaises(ValueError):
            G["toy"]([32670,32670],42)


if __name__=="__main__":
    unittest.main()
