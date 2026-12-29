from pathlib import Path
import runpy
import unittest

R=runpy.run_path(str(Path(__file__).resolve().with_name("review.py")))


def synthetic(text,stop=True):
    ids=[15+int(c) if c.isdigit() else 220 for c in text]
    if stop: ids.append(151645)
    return ids+[220]*(64-len(ids))


class Guard(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report=R["review"]()

    def test_controls_are_not_new_questions(self):
        self.assertEqual(self.report["observed_32k_streams"],68)
        self.assertEqual(self.report["distinct_prompt_profile_cells"],43)
        a=synthetic("123456")
        d={}
        add=R["add"]
        add(d,"case","arm","p",dict(ids=a))
        add(d,"case","arm","p",dict(ids=a.copy()))
        self.assertEqual(len(d["case"]),1)
        self.assertRaises(ValueError,add,d,"case","arm","p",dict(ids=a[:-1]+[18]))
        self.assertRaises(ValueError,add,d,"case","other","x",dict(ids=a))

    def test_improper_runs_and_stop(self):
        score=R["score"]
        target={"X":"123456","Y":"654321"}
        a=score(synthetic("1234567 654321"),target)
        self.assertFalse(any(a["fields"].values()))
        self.assertTrue(a["raw"]["Y"])
        self.assertFalse(a["present"]["X"])
        ids=synthetic("123456")
        ids[7:13]=synthetic("654321")[:6]
        b=score(ids,target)
        self.assertFalse(b["present"]["Y"])
        self.assertEqual(b["stop_index"],6)
        c=score(synthetic("123456 654321",False),target)
        self.assertTrue(c["exact"])
        self.assertFalse(R["exact"](c))
        changed=ids.copy()
        changed[-1]=24
        self.assertIsNone(R["divergence"](b,score(changed,target)))
        ids[0]=99999
        self.assertRaises(ValueError,score,ids,target)

    def test_tradeoff_at_digit_two(self):
        table=self.report["policies"]
        self.assertEqual([table[k]["core_right"] for k in ("G32","K32")],[47,47])
        self.assertEqual([table[k]["core_strict_stopped"] for k in ("G32","K32")],[5,7])
        x=self.report["k32_to_g32"]["archive_logbook"]
        self.assertEqual(x["first_difference_through_stop"],43)
        self.assertEqual(x["k32_to_g32_lost"],["Birch"])
        self.assertEqual(x["k32_to_g32_gained"],["Elm"])
        a=self.report["original_logbook"]
        self.assertTrue(a["G32"]["seventh_repeats_prior"])
        self.assertEqual(a["G32"]["seventh_source"],"Cedar")
        self.assertEqual(a["BF16"]["first_difference_from_k32"],48)
        self.assertEqual(a["K32"]["stop_index"],48)
        self.assertIsNone(a["K32"]["eighth_source"])
        self.assertEqual(self.report["complete_seen_no_loss_improvements_vs_g64"],["K32"])

    def test_joint_observation(self):
        x=self.report["four_way_key_value_overlap"]
        self.assertEqual(list(x),["baseline"])
        self.assertTrue(x["baseline"]["same_initial_by_value_width"])
        self.assertEqual(x["baseline"]["first_change_on_value_narrowing"],{"key32":0,"key64":0})
        cells=x["baseline"]["profiles"]
        self.assertTrue(all(r["fields"]==4 for r in cells.values()))
        self.assertEqual({k for k,v in cells.items() if v["strict_stopped"]},{"G64","K32"})
        self.assertEqual(self.report["policies"]["G32"]["lost_stop"],["baseline","agent_b"])
        self.assertEqual(self.report["policies"]["V32"]["core_answers"],1)

    def test_witnesses_exclude_missing_cells(self):
        minimal=R["witnesses"]
        self.assertEqual(minimal({"p":["a"],"q":[]},["a","b"]),[])
        self.assertEqual(minimal({"p":["a"],"q":["a","b"]},["a","b"]),[["a"]])
        core=["archive_logbook","held_out_dictionary"]
        self.assertEqual(self.report["minimum_strict_failure_sets_complete_core"],[core])
        self.assertEqual(self.report["minimum_strict_failure_sets_all_observed"],[core+["baseline"]])
        self.assertEqual(self.report["policies"]["BF16"]["missing"],["exchange","sham"])
        self.assertFalse(any(self.report[k] for k in ("timing_eligible","eligible_for_unseen","release_qualified")))

    def test_no_separate_measurement_at_43(self):
        x=self.report["linked_diagnostics"]
        self.assertEqual(x["choice_k32_observed_indices"]["original"],[42,48])
        self.assertIn("birch_not_recovered",x["early_keys_sham_hold"])
        self.assertEqual(x["new_prompts"],0)

    def test_order_stability(self):
        controls=self.report["order_control"]
        self.assertEqual(controls["K32"]["right_by_order"],{"archive_logbook":7,"exchange":8,"sham":6})
        self.assertEqual(len(controls["K32"]["always_correct"]),6)
        self.assertEqual(set(controls["G64"]["always_correct"]),{"Pine","Oak"})


if __name__=="__main__":
    unittest.main()
