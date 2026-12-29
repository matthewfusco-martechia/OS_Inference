"""CPU fixtures, reconstructed entirely in memory using the observer's public test helpers."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest


HERE = Path(__file__).resolve().parent
L = runpy.run_path(str(HERE/"limit.py"))
S = runpy.run_path(str(HERE.parent/"ProjectClockAccuracy/score.py"))
T = runpy.run_path(str(HERE.parent/"ProjectBackendObserver/test_observer.py"))
R, PIN = S["R"], T["PIN"]
BATCH = dict(kind="set_e_prefix", first=0, last=2, returncode=0)


def slot(i, code=0):
    return dict(kind="slot",sequence=i,returncode=code)


def fixture(limit=48, capped=False, torn=False):
    rows, receipts = [], []
    for i, j in enumerate(T["J"][:limit]):
        mark = R["ticket"](PIN,PIN,j)
        ids = T["S"][0]["token_ids"][:55]+[220]*9 if capped and i==12 else None
        item = T["sample"](j,mark,ids)
        if torn and i == limit-1:
            row = {k:j[k] for k in S["KEYS"]}
            rows.append(dict(row,status="interrupted",attempted=True,success=False))
            break
        receipts.append(item)
        rows.append(R["result"](item,mark,j,T["render"]))
    evidence = L["digest"](receipts)
    report = dict(R["summary"](T["P"],rows,receipts),pin=PIN,evidence=evidence,
                  terminal=limit-1 if torn else None,complete=limit==48 and not torn)
    return report, S["review"](report,PIN,evidence)


def check(data, entries):
    ledger = dict(schema=1,pin=PIN,entries=entries)
    return L["review"](*data,ledger,L["digest"](ledger))


class Gate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fixture()

    def test_unknown_and_batch_return(self):
        raw = fixture(3)
        missing = check(raw,[])
        self.assertEqual(missing["rows"][0]["outer"],"unknown")
        self.assertFalse(missing["rows"][0]["guarded_correct"])
        proof = check(raw,[BATCH])
        self.assertIsNone(proof["rows"][0]["outer_returncode"])
        self.assertEqual(proof["rows"][2]["outer_source"],"set_e_prefix")
        self.assertEqual(proof["rows"][3]["outer"],"unobserved")
        self.assertTrue(proof["rows"][0]["guarded_correct"])
        self.assertEqual(proof["ledger"]["entries"],[BATCH])
        for entries in ([BATCH,slot(3)], [slot(2),BATCH]):
            with self.assertRaises(ValueError):
                check(raw,entries)
        with self.assertRaisesRegex(ValueError, "contradicted"):
            check(fixture(3,torn=True),[BATCH])

    def test_outer_failure_cannot_vanish(self):
        output = check(self.data,[BATCH,slot(12,13),slot(13)])
        row = output["rows"][12]
        self.assertEqual((row["disposition"],row["outer"],row["outer_returncode"]),("correct","failed",13))
        self.assertFalse(row["guarded_correct"])
        group = output["groups"]["8192/natural/original"]
        self.assertEqual(group["guarded_correct"],0)
        self.assertEqual(group["guarded_valid"],0)
        self.assertEqual(group["observation"]["stopped_correct"],1)
        self.assertEqual(group["observation"]["all_attempts_elapsed_ns"],8_000_000_000)
        reasons = output["comparisons"]["8192/natural/original-mlx"]["blockers"]
        self.assertIn("failed_outer",reasons)
        self.assertIn("missing_outer",reasons)

    def test_cap_is_never_a_stop_even_when_exact(self):
        data = fixture(13,capped=True)
        output = check(data,[slot(12)])
        self.assertEqual(output["rows"][12]["disposition"],"capped_exact")
        self.assertFalse(output["rows"][12]["guarded_correct"])
        reasons = output["comparisons"]["8192/natural/original-mlx"]["blockers"]
        self.assertIn("capped",reasons)
        self.assertIn("prefix_unconfirmed",reasons)

    def test_order_and_archived_exclusions(self):
        output = check(self.data,[BATCH]+[slot(i) for i in range(3,48)])
        self.assertEqual(len(output["rows"]),48)
        self.assertEqual(len(output["comparisons"]),12)
        pair = output["comparisons"]["8192/forced/original-llama"]
        self.assertEqual(pair["scheduled"]["left_first"],["dictionary","logbook"])
        self.assertIn("no_within_task_reversal",pair["blockers"])
        self.assertIn("different_weight_quantization",pair["blockers"])
        self.assertIn("wrong",pair["blockers"])
        self.assertIn("correct_subset_order_imbalance",pair["blockers"])
        self.assertTrue(all(not p["favorable_timing_eligible"] for p in output["comparisons"].values()))
        excluded = output["groups"]["32704/natural/mlx"]
        self.assertEqual(excluded["observation"]["excluded"],4)
        self.assertEqual(excluded["observation"]["attempted"],0)
        self.assertIsNone(excluded["observation"]["observed_elapsed_ns"])
        self.assertEqual(excluded["guarded_correct"],0)
        self.assertEqual(excluded["guarded_valid"],0)
        self.assertIn("excluded",output["comparisons"]["32704/natural/original-mlx"]["blockers"])

    def test_unknown_cost_stays_unknown(self):
        output = check(fixture(11,torn=True),[slot(10,1)])
        self.assertEqual(output["terminal"],10)
        obs = output["groups"]["8192/forced/original"]["observation"]
        self.assertEqual((obs["unknown_attempt_costs"],obs["observed_elapsed_ns"]),(1,6_000_000_000))
        self.assertIsNone(obs["all_attempts_elapsed_ns"])

    def test_reject_bad_ledgers_and_joins(self):
        for entries in ([dict(BATCH,last=3)],[dict(BATCH,returncode=2)],[slot(0,False)],
                        [BATCH,slot(2)],[slot(4),slot(3)],[slot(3),slot(3)],[slot(48)]):
            with self.assertRaises(ValueError):
                check(self.data,entries)
        with self.assertRaises(ValueError):
            L["review"](*self.data,dict(schema=1,pin=PIN,entries=[]),"0"*64)
        for mutation in ("evidence","order","cost","status"):
            data = deepcopy(self.data)
            if mutation=="evidence":
                data[1]["evidence"] = "a"*64
            elif mutation=="order":
                data[0]["rows"][1]["index"] = 0
            elif mutation=="cost":
                data[0]["rows"][0]["elapsed_ns"] += 1
            else:
                data[1]["groups"]["8192/forced/original"]["task_disposition"]["dictionary"]="failed"
            with self.assertRaises(ValueError):
                check(data,[])


if __name__ == "__main__":
    unittest.main()
