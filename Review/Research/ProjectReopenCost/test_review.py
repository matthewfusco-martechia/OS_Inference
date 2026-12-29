"""Model-free accounting checks. Changes to archived records are simulated in memory."""
import json
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
M = runpy.run_path(str(HERE / "review.py"))


class Cost(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = M["review"]()
        cls.data = cls.report["studies"]

    def test_full_summary_and_limits(self):
        self.assertEqual(M["encode"](self.report), (HERE / "report.json").read_bytes())
        blocks = [b for r in self.data.values() for b in r["blocks"].values()]
        visits = [v for b in blocks for v in b["visits"]]
        self.assertEqual((len(blocks),len(visits)),(15,55))
        self.assertEqual(sum(bool(v["returns"]) for v in visits),29)
        self.assertFalse(self.report["release_qualified"] or self.report["consent_tested"])
        self.assertFalse(self.data["v9-32704"]["study_below_12_gib"])
        self.assertIn("agent_a",self.data["v9-32704"]["study_inexact_cases"])
        for v in visits:
            allowed = bool(v["reused"] and v["exact"] and v["same_build"] and v["same_power"])
            self.assertEqual(v["returns"] is not None,allowed)
            self.assertNotIn(v["case"], ("edit_before","edit_after"))

    def test_ties_and_independent_process_clocks(self):
        self.assertEqual(M["returns"](100,100,50),[2,3])
        self.assertEqual(M["returns"](100,75,0),[None,None])
        self.assertEqual(M["returns"](200,110,5),[20,41])
        self.assertEqual(M["returns"](50,60,-1),[1,None])
        self.assertEqual(M["payback"](-199,60,10,30,30)["stage_floor"],[3,3])
        self.assertEqual(M["payback"](65,60,10,30,30)["rewrite_after_each"],[4,4])

    def test_thin_margin_and_changed_width(self):
        save = self.data["v9-8192"]["blocks"]["restart"]
        r = save["visits"][2]
        self.assertEqual((r["case"],r["fresh"],r["chunks"]),("edit_at","8192-restart-04-0",2))
        self.assertEqual(r["two_return_net_s"], [0.034186,0.029455])
        self.assertLess(max(r["two_return_net_s"]),save["initial"]["write_s"])
        self.assertEqual(r["returns"]["observed_cost"],[2,2])
        self.assertEqual(r["returns"]["rewrite_after_each"],[3,3])
        for name in ["v7-8192","v7-32704"]:
            miss = self.data[name]["blocks"]["miss"]["visits"]
            self.assertEqual([m["read_bytes"] for m in miss],[52,None,None])
            self.assertEqual([m["reused"] for m in miss],[0,0,0])
            self.assertGreater(miss[0]["exit_s"][1],miss[0]["exit_s"][0])
        long = self.data["v7-32704"]["blocks"]["miss"]
        self.assertLess(long["initial"]["premium_s"],0)
        self.assertGreater(long["visits"][0]["signed_net_s"][1],0)
        self.assertIsNone(long["visits"][0]["returns"])

    def test_mixture_sensitivity(self):
        # Three hits at +2 and a miss at -1 offset a charge of 5 only at
        # equality. Require one more hit to win strictly.
        self.assertEqual(M["blend"](5,2,-1)["after_one_width_miss"],4)
        self.assertIsNone(M["blend"](6,2,-1)["hits_in_3"])
        a = self.data["v7-8192"]["width_sensitivity"]
        self.assertEqual([a[k]["hits_in_10"] for k in ("baseline","edit_at")], [4,7])
        self.assertEqual(self.data["v7-32704"]["width_sensitivity"]["edit_at"]["hits_in_10"],2)

    def test_same_writer_fresh_and_reader_only(self):
        for k in ("hash-8192","hash-32704"):
            for b in self.data[k]["blocks"].values():
                self.assertEqual(sorted(v["case"] for v in b["visits"] if v["returns"]),
                                 ["baseline","edit_at"])
                for v in b["visits"]:
                    self.assertEqual(v["same_build"],v["reader_matches_control"] and v["reader_matches_writer"])

    def test_altered_inputs_rejected(self):
        original = Path.read_bytes
        for key,name in [
            ("v7-32704","project.json"), ("v7-32704","32704-miss/results.jsonl"),
            ("v9-8192","8192-restart/8192-restart-00.trace.json"), ("hash-8192","plan.json"),
            ("hash-32704","parallel/results.jsonl"), ("hash-8192","serial/serial-04.trace.json")]:
            path = M["DEFAULT"] / key / name
            def change(p):
                return original(p) + (b" " if p == path else b"")
            with self.subTest(name=name), patch.object(Path,"read_bytes",change):
                with self.assertRaisesRegex(ValueError,"changed evidence"):
                    M["study"](M["DEFAULT"],key)

    def test_semantic_clock_and_parity_rejection(self):
        base = M["DEFAULT"] / "v9-8192/8192-restart"
        rows = list(map(json.loads,(base/"results.jsonl").read_bytes().splitlines()))
        def get(i):
            trace = json.loads((base / f"8192-restart-{i:02}.trace.json").read_bytes())
            return M["process"](rows[i],trace,True)
        rows[3]["spawn_visible_s"] = rows[3]["ttft_s"]
        with self.assertRaisesRegex(ValueError,"clock"):
            get(3)
        rows[3] = json.loads((base/"results.jsonl").read_bytes().splitlines()[3])
        c = get(4)
        for field, change in [("cache_sha256","0"*64), ("prompt_sha256","a"*64),
                              ("ids",rows[3]["ids"][:-1]+[0])]:
            with self.subTest(field=field), patch.dict(rows[3],{field:change}):
                with self.assertRaisesRegex(ValueError,"output"):
                    M["match"](get(3),c)


if __name__ == "__main__":
    unittest.main()
