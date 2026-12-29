"""Offline evidence checks and synthetic feedback receipts. No process launcher."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

S = runpy.run_path(str(Path(__file__).resolve().with_name("spec.py")))
M = S["M"]
PIN = "886f55be0dbf5d6f9fb43763e0e75af01957314712cabeaf71a66b2ca633d592"
REFS,FREE = S["anchors"]()
PLAN = S["design"](REFS)
O,Q = FREE["original"], FREE["sham"]


def fixture():
    """Synthetic observations for the two changed histories, including dummy planes."""
    _,_,get = M["sealed"]("choice-01")
    rows = []
    for j in PLAN["jobs"]:
        name,w,i = j["question"],j["width"],j["index"]
        p = FREE[name][:]
        state = get(REFS[name]["choice_index"])["active_kv"]
        if w:
            p[44:48] = O[44:48]
            p[48:56] = [220]+Q[42:49]
        rows.append(dict(index=i,job_sha256=S["stamp"](j),proposals=p,active_kv=state,
                         cursors=list(range(32705,32768))))
        feedback(rows[-1])
    return rows


def feedback(row):
    w = PLAN["jobs"][row["index"]]["width"]
    c = row["proposals"][:63]
    c[42:42+w] = O[42:42+w]
    row["consumed"] = c
    if w:
        kv = row["active_kv"]
        kv["final"] = S["KV"]["mark"]("k32",kv["prompt_sha256"],32704,32767,
                                      [S["stamp"]([c,i]) for i in range(240)])


class Audit(unittest.TestCase):
    def test_sealed(self):
        z = M["review"]()
        self.assertEqual([z[k] for k in ("unique_demands","profile_demands","strict_failures",
                         "cap_failures","stopped_failures","failed_tail_ids","forced_digits_in_failed_tails")],
                         [12,22,10,3,7,194,0])
        self.assertEqual([(v["case"],v["arm"]) for v in z["failures"] if v["stop_only_prefix_viable"]],
                         [("archive_logbook","k32")])
        self.assertEqual(z["history"]["shared_forced_tail_ids"],14)
        self.assertFalse(z["history"]["assisted_sham_observed"])
        self.assertEqual(z["separate_negatives"]["hsk-01"]["absent"],[])
        self.assertEqual(z["separate_negatives"]["lh-01"]["absent"],["Birch"])

    def test_stopped_prefix_and_unseen_tail(self):
        gold = M["controls"]()["sham"]["gold"]
        v = Q[:]
        v[49:55] = O[42:48]  # tempting post-stop field
        r = M["repair_bound"](v,gold)
        self.assertEqual((r["single_field_deleted"],r["positions"],r["forced_digits"]),("Birch",6,6))
        self.assertFalse(r["stop_only_prefix_viable"])
        v[42:48] = O[42:48]
        self.assertTrue(M["repair_bound"](v,gold)["stop_only_prefix_viable"])
        v[47] = 151643
        self.assertTrue(M["repair_bound"](v,gold)["stop_only_prefix_viable"])
        v[46] = Q[46]
        self.assertFalse(M["repair_bound"](v,gold)["stop_only_prefix_viable"])
        self.assertFalse(M["repair_bound"]([220]*63+[151645],gold)["stop_only_prefix_viable"])

    def test_design_and_two_assisted_paths(self):
        self.assertEqual(S["sha"](S["compact"](PLAN)+b"\n"),PIN)
        r = S["assess"](fixture(),PIN)
        self.assertTrue(r["identical_consumed_histories"])
        self.assertFalse(r["quality_credit"])
        self.assertTrue(all(x["free_elm_and_stop"] for x in r["conditional"]))
        self.assertEqual([x["free_remaining_birch_digits"] for x in r["conditional"]],[True,None])

    def test_distinct_wrong_history_and_stop(self):
        rows = fixture()
        rows[2]["proposals"] = Q[:]
        rows[3]["proposals"] = Q[:]
        for row in rows[2:]:
            feedback(row)
        r = S["assess"](rows,PIN)
        self.assertFalse(r["identical_consumed_histories"])
        a,b = r["conditional"]
        self.assertEqual([a["at_48"],b["at_48"]],["stop","stop"])
        self.assertFalse(a["after_intended_history"])
        self.assertIsNone(a["free_elm_and_stop"])
        self.assertTrue(b["after_intended_history"])
        self.assertFalse(b["free_elm_and_stop"])

    def test_intervened_stop_censors_later_decision(self):
        rows = fixture()
        rows[2]["proposals"][44] = rows[3]["proposals"][44] = Q[44]
        rows[3]["proposals"][45] = 151643
        for row in rows[2:]:
            feedback(row)
        a,b = S["assess"](rows,PIN)["conditional"]
        self.assertFalse(a["after_intended_history"])
        self.assertEqual(b["first_stop_proposal"],45)
        self.assertIsNone(b["at_48"])
        self.assertIsNone(b["free_elm_and_stop"])

    def test_no_skips_or_alternate_donor(self):
        rows = fixture()
        with self.assertRaises(ValueError):
            S["assess"](rows,"f"*64)
        for bad in (rows[:3],rows[::-1],rows[:3]+rows[2:3],rows+rows[1:2]):
            with self.assertRaises(ValueError):
                S["assess"](bad,PIN)
        for change in (dict(width=1),dict(start=43),dict(question="original"),dict(donor="sham")):
            rows[2]["job_sha256"] = S["stamp"](dict(PLAN["jobs"][2],**change))
            with self.assertRaises(ValueError):
                S["assess"](rows,PIN)

    def test_refuse_stale_feedback_unearned_repair_or_state(self):
        rows = fixture()
        for idx,key,at,value in ((0,"proposals",63,15),(1,"proposals",48,151643),(2,"proposals",42,O[42]),
                                 (2,"consumed",42,Q[42]),(2,"consumed",48,151645),(3,"consumed",47,Q[47]),
                                 (2,"cursors",62,32768),(3,"proposals",44,Q[44]),(2,"proposals",63,15)):
            case = deepcopy(rows)
            case[idx][key][at] = value
            with self.subTest(idx=idx,key=key,at=at),self.assertRaises(ValueError):
                S["assess"](case,PIN)
        for idx,donor in ((0,1),(1,3),(2,1),(3,0)):
            case = deepcopy(rows)
            case[idx]["active_kv"] = case[donor]["active_kv"]
            with self.assertRaises(ValueError):
                S["assess"](case,PIN)


if __name__=="__main__":
    unittest.main()
