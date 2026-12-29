"""CPU-only tests of archived and deliberately broken observations."""
from copy import deepcopy
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
R = runpy.run_path(str(HERE/"review.py"))


class Quality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = R["read"](R["BANK"])
        cls.report = R["analyze"](cls.data)

    def test_all_attempts(self):
        self.assertEqual((self.report["documents"],self.report["attempts"]),(8,32))
        self.assertEqual([r["index"] for r in self.report["changes"]],[5,6,14])
        self.assertEqual([r["index"] for r in self.report["cases"] if r["success"]],[0,1,2,7,16,17,18,23])
        self.assertEqual([r["index"] for r in self.report["cases"] if r["stop_index"] is None],[24,25,26,27])
        for n,t in self.report["lengths"].items():
            self.assertEqual([t[k]["correct_stopped"] for k in R["ARMS"]],[1,1,0,2])
            self.assertEqual([t[k]["no_stop"] for k in R["ARMS"]],[int(n=="32704")]*4)
            for row in t.values():
                self.assertEqual(row["attempts"],row["correct_stopped"]+row["wrong_stopped"]+row["no_stop"])
                self.assertEqual(row["wrong_stopped"],row["stopped_format_ok_wrong"]+row["stopped_bad_format"])
        self.assertEqual(self.report["lengths"]["32704"]["mlx"]["attempts_at_or_above_12_gib"],4)
        self.assertIsNone(self.report["lengths"]["32704"]["mlx"]["under_12_observed_correct_per_forced_engine_min"])
        self.assertTrue(all(x is None for x in self.report["unavailable"].values()))

    def test_slot_omissions_format_and_extra(self):
        rows = self.report["cases"]
        for i in (5,6):
            self.assertEqual([rows[i][m] for m in ("malformed_codes","omitted_code_slots","legacy","positional")],
                             [1,0,1,6])
        self.assertEqual((rows[14]["legacy"],rows[14]["positional"]),(2,0))
        self.assertFalse(rows[14]["format_ok"])
        self.assertEqual([i for i,r in enumerate(rows) if r["omitted_code_slots"]],[13,15,20,21,22])
        self.assertEqual((rows[19]["positional"],rows[19]["extra_codes"],rows[19]["exact"]),(8,1,False))
        self.assertTrue(all(rows[i]["no_standalone_program_answer"] for i in (8,24,25,26,27)))

    def test_no_stop_excluded_even_when_whitespace_exact(self):
        row = deepcopy(self.data["backends/00.json"])
        row["token_ids"][55:] = [220]*9
        row["tokens_sha256"] = R["fingerprint"](row["token_ids"])
        score = R["score"](row)
        self.assertTrue(score["exact"])
        self.assertIsNone(score["stop_index"])
        self.assertFalse(score["success"])
        timing = R["measure"](row,score)
        self.assertIsNone(timing["correct_stop_interval_s"])
        self.assertEqual(timing["stop_or_cap_interval_s"],[timing["forced_engine_s"]]*2)

    def test_bounds_and_logbook_sensitivity(self):
        for r in self.report["cases"]:
            if r["success"]:
                self.assertEqual(r["stop_index"],55)
                self.assertEqual(r["correct_stop_interval_s"],[r["ttft_s"],r["forced_engine_s"]])
        for group in self.report["lengths"].values():
            a,b = group["original"],group["llama"]
            self.assertGreater(b["same_trace_correct_per_stop_or_cap_engine_min_bounds"][0],
                               a["same_trace_correct_per_stop_or_cap_engine_min_bounds"][1])
            self.assertGreater(a["leave_one_out"]["logbook"]["correct_per_forced_engine_min"],
                               b["leave_one_out"]["logbook"]["correct_per_forced_engine_min"])

    def test_mismatches(self):
        for i,key,value in [(1,"arm","original"),(1,"prompt_sha256","b"*64),(2,"expected",["55"]),
                            (14,"correct_positions",0),(19,"exact_answer",True),(25,"answer","98"),
                            (12,"resident_samples",[]),(20,"decode_tps",float("nan")),(31,"swapouts_pages",1)]:
            data = deepcopy(self.data)
            data[f"backends/{i:02}.json"][key] = value
            with self.subTest(i=i,key=key),self.assertRaises(ValueError):
                R["analyze"](data)
        for i,key,value in [(3,"answer_tokens",54),(7,"first_eog_index",50),(8,"generation_s",4.1)]:
            data = deepcopy(self.data)
            data[f"backends/{i:02}.json"]["details"][key] = value
            with self.assertRaises(ValueError):
                R["analyze"](data)

    def test_post_stop_and_untrusted_summary(self):
        data = deepcopy(self.data)
        data["backends/00.json"]["token_ids"][63] += 1
        with self.assertRaisesRegex(ValueError,"prediction stream"):
            R["analyze"](data)
        data = deepcopy(self.data)
        data["positions.json"]["lengths"]["8192"]["original"]["positional_of_21"] = 9
        with self.assertRaisesRegex(ValueError,"publication mismatch"):
            R["analyze"](data)
        # Even an otherwise inert alteration changes the external receipt.
        with TemporaryDirectory(dir=HERE) as tmp:
            root = Path(tmp)
            (root/"backends").mkdir()
            for name in [*data,"backends/plan.sha256"]:
                (root/name).write_bytes((R["BANK"]/name).read_bytes()+b"\n")
            with self.assertRaisesRegex(ValueError,"archive changed"):
                R["review"](root)


if __name__=="__main__":
    unittest.main()
