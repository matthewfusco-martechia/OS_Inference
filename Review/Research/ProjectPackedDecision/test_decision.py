"""Read public records only. Optional second folder must be a sealed 32K repeat."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

D = runpy.run_path(str(Path(__file__).with_name("decision.py")))
SHORT = D["load"](D["SHORT"],8192,D["STAMPS"][8192])
LONG = None


class Decision(unittest.TestCase):
    def test_short(self):
        report = D["analyze"](*SHORT)
        self.assertFalse(report["advance"])
        self.assertEqual({k for k,v in report["gates"].items() if not v},{"mean_3pct","five_wins","both_orders"})
        self.assertEqual(len(report["clean_pairs"]),6)
        self.assertEqual(report["wins_even_if_start_to_poll1_free"],4)
        self.assertAlmostEqual(report["all_clean"]["process_to_first_saved_pct"],0.949273099)
        self.assertEqual(len(report["interrupt_pairs"]),2)
        self.assertAlmostEqual(report["per_packed_cut_ms_for_first_tests_only"],391.410835)
        self.assertAlmostEqual(report["all_clean"]["first_saved_pct"],2.5383751165256614)
        self.assertAlmostEqual(report["all_clean"]["mean_ms"]["within_chunks"]["saved"],321.5035345)
        self.assertAlmostEqual(report["clean_pairs"][2]["gap_s"],677.170333)
        self.assertEqual([x["gap_swap_pages"] for x in report["clean_pairs"]],[0]*6)
        for arm in D["ARMS"]:
            means = report["all_clean"]["mean_ms"]
            self.assertAlmostEqual(sum(means[key][arm] for key in D["SEGMENTS"]),means["first"][arm])
            waits = report["interrupt_mean_ms"]
            self.assertAlmostEqual(sum(waits[k][arm] for k in ("chat_sender","chat_queue","chat_service")),
                                   waits["intended"][arm])

    def test_reject(self):
        self.assertRaises(ValueError,D["review"],D["SHORT"],8192,"0"*64)
        self.assertRaises(ValueError,D["load"],D["SHORT"],32704,D["STAMPS"][8192])
        for change in (lambda items:items.pop(),lambda items:items[2].update(arm="packed"),
                       lambda items:items[5]["marker"].update(fallback="yes"),
                       lambda items:items[7]["events"][0]["agent_a"]["polls"].pop(38),
                       lambda items:items[8]["events"][0]["agent_b"].update(cache_sha256="0"*64),
                       lambda items:items[14]["events"][0].update(mode="decode"),
                       lambda items:items[15]["marker"]["jobs"][2].update(calls=273),
                       lambda items:items[16].update(swap_after=1)):
            plan,records,report = deepcopy(SHORT)
            change(records)
            self.assertRaises(ValueError,D["analyze"],plan,records,report)
        plan,records,report = deepcopy(SHORT)
        report["summary"]["advance"] = True
        self.assertRaises(ValueError,D["analyze"],plan,records,report)

    def test_long_geometry(self):
        polls = [dict(rows=min((c+1)*2044,32703),layer=j+1,at_ns=10+50*c+j)
                 for c in range(16) for j in range(39)]
        job = dict(begin_ns=1,polls=polls,first_ns=805)
        mark = dict(prediction_ns=802)
        self.assertEqual(list(D["spans"](job,mark,32704).values()),[9,38*16,12*15,4,3])
        polls[-1]["rows"] += 1
        self.assertRaises(ValueError,D["spans"],job,mark,32704)

    def test_drift_is_sensitivity(self):
        a = dict(first=100,b_decode=50,chat_service=10)
        b = dict(first=90,b_decode=45,chat_service=11)
        q = [dict(stock=a,packed=b)]*6
        self.assertEqual(D["pct"](q,"first"),10)
        self.assertEqual(D["normalize"](q,"b_decode"),0)
        self.assertGreater(D["normalize"](q,"chat_service"),10)

    def test_long_if_sealed(self):
        if LONG is None:
            self.skipTest("Sealed repeat not supplied")
        report = D["review"](*LONG)
        self.assertFalse(report["task_exact"]["agent_a"])
        self.assertFalse(report["gates"]["mean_3pct"])
        self.assertTrue(report["gates"]["five_wins"])
        self.assertAlmostEqual(report["all_clean"]["first_saved_pct"],2.971,places=3)
        self.assertEqual(report["clean_pairs"][2]["gap_swap_pages"],188)


if __name__=="__main__":
    args = ArgumentParser()
    args.add_argument("--long",type=Path)
    args.add_argument("--stamp")
    a = args.parse_args()
    if a.long or a.stamp or (D["STAMPS"][32704] and D["LONG"].exists()):
        LONG = (a.long or D["LONG"],32704,a.stamp or D["STAMPS"][32704])
    unittest.main(argv=["test_decision.py"])
