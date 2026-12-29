"""Only archived, sealed compile-02 observations. Mutations are in memory except a local copy."""
from copy import deepcopy
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

HERE=Path(__file__).resolve().parent
S=runpy.run_path(str(HERE/"bound.py"))
ROOT=S["PUBLISHED"]/"data"
ROWS=list(map(json.loads,S["checked"](ROOT/"rows.jsonl",S["SEAL"]).splitlines()))


class HostOnly(unittest.TestCase):
    def test_exact_archive(self):
        r=S["replay"]()
        self.assertEqual([r["first"]["visible_ns"],r["stock_visible_ns"],r["last"]["visible_ns"]],
                         [439108959,168595292,174406416])
        self.assertIsNone(r["original_threshold_crossed"])
        self.assertIsNone(r["gpu_overlap_ns"])
        self.assertIsNone(r["causal_savings_ns"])
        self.assertFalse(any(r[k] for k in ("priming_eligible","promotion","original_aligned_pass",
                                             "zero_reuse_8192_or_32704_credit")))
        for side,flagged in (("first",10),("last",19)):
            row=r[side]
            self.assertEqual([row[k] for k in ("commands","zero_dispatch_commands",
                              "counted_dispatches","equal_gpu_stamps_incomplete")],[69,29,967,flagged])
            self.assertEqual(row["creation_vs_envelope_intersection_ns"],0)
        d=r["first_minus_last"]
        self.assertEqual(d["direct_before_submit_ns"],263782084)
        self.assertEqual(d["direct_by_family_ns"]["qmm32"],168960667)
        self.assertLess(d["direct_before_submit_ns"],d["creation_before_submit_ns"])

    def test_local_export_and_tamper(self):
        with TemporaryDirectory(dir=HERE) as tmp:
            dest=Path(tmp)
            for name in ("plan.json","rows.jsonl","seal.sha256"):
                (dest/name).write_bytes((ROOT/name).read_bytes())
            self.assertEqual(S["replay"](dest),S["replay"]())
            for name in ("plan.json","rows.jsonl","seal.sha256"):
                p=dest/name
                p.write_bytes(p.read_bytes()+b" ")
                with self.assertRaises(ValueError):
                    S["replay"](dest)
                p.write_bytes((ROOT/name).read_bytes())

    def test_intersections_count_once(self):
        self.assertEqual(S["union"]([(35,65),(0,30),(10,20),(29,47),(80,110)],10,90),65)
        row=deepcopy(ROWS[0])
        self.assertEqual(S["host"](row)["creation_before_submit_ns"],265017791)
        # Sorting is for chronology only. The sealed raw order itself remains hash-bound.
        row["trace"]["commands"].reverse()
        self.assertEqual(S["host"](row),S["host"](ROWS[0]))

    def test_every_command_matters(self):
        def fail(edit):
            row=deepcopy(ROWS[0])
            edit(row["trace"]["commands"])
            with self.assertRaises(ValueError):
                S["host"](row)
        idx=next(i for i,v in enumerate(ROWS[0]["trace"]["commands"]) if v[3]==v[4])
        fail(lambda c:c.pop(idx))
        fail(lambda c:c.__setitem__(idx,[0]*6))
        fail(lambda c:c[idx].__setitem__(0,-1))
        fail(lambda c:c[idx].__setitem__(3,0))
        fail(lambda c:c[idx].__setitem__(2,6000000)) # zero-count stamp inside a creation interval
        fail(lambda c:c[0].__setitem__(3,c[0][4])) # equal stamps with real dispatches
        fail(lambda c:c[0].__setitem__(5,c[0][3])) # callback before GPU end

    def test_ambiguous_driver_and_wrong_family(self):
        r=deepcopy(ROWS[0])
        builders=[v for v in r["trace"]["calls"] if v[0]==2 and v[1]==1]
        builders[0][-1]=builders[1][-1]
        with self.assertRaises(ValueError):
            S["host"](r)
        r=deepcopy(ROWS[0])
        r["trace"]["requests"][1][3]=1
        with self.assertRaises(ValueError):
            S["host"](r)


if __name__=="__main__":
    unittest.main()
