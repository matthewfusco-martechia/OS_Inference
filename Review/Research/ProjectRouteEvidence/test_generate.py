"""Only in-memory failures. No file writes, compiler, checkpoint or device."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import runpy
import unittest

G = runpy.run_path(str(Path(__file__).with_name("generate.py")))


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = G["L"]["inputs"]()
        cls.rows = G["profiles"](*cls.inputs)

    def test_reproducible_header(self):
        data = G["generate"]()
        self.assertEqual(sha256(data).hexdigest(),
                         "28520f8f2b04b149c90ed10c53a32b9b552c69bfc36c4483b8e4984db4de11c6")
        self.assertEqual(data, G["HEADER"].read_bytes())
        self.assertEqual(data, G["render"]([dict(reversed(r.items())) for r in self.rows]))
        for key, value in (("hostAttested", True), ("researchOnly", False), ("ramBytes", 0)):
            rows = deepcopy(self.rows)
            rows[0][key] = value
            self.assertRaises(ValueError, G["render"], rows)
        self.assertRaises(ValueError, G["render"], self.rows[::-1])

    def test_observations(self):
        keys = ("n","width","outputLimit","originalNs","currentNs","peakBytes","points","pairs",
                "wins","originalSamples","currentSamples","correctFields","totalFields",
                "correctAnswers","truncated")
        self.assertEqual([tuple(r[k] for k in keys) for r in self.rows], [
            (8192,2048,64,41281894083,33018388333,10229449760,2,4,4,40,33,15,16,2,0),
            (32704,2044,64,217022025876,180365049249,11757569056,2,4,4,177,151,4,16,0,2)])
        a, b = self.rows
        self.assertEqual(a["original"], b["original"])
        self.assertEqual(a["original"][0], "ref")
        self.assertEqual((a["current"][0], b["current"][0]), ("m5extended", "m5attnl"))
        for bad in (-1, 0, .0000000001, float("inf")):
            self.assertRaises(ValueError, G["ns"], bad)

    def test_execution_receipts(self):
        for i, n in enumerate((8192,32704)):
            row = self.rows[i]
            records = self.inputs[2]
            for task in ("dictionary","logbook"):
                r = records[f"{task}-current-{n}-1"]["row"]
                self.assertEqual(row[task],(r["prompt_sha256"],r["tokens_sha256"]))
                self.assertEqual(row["marker"],sha256(G["json"].dumps(
                    r["marker"],separators=(",",":")).encode()).hexdigest())
        self.assertNotEqual(self.rows[0]["marker"],self.rows[1]["marker"])

    def test_cache_and_sampled_memory(self):
        for i, (n, alloc, orig_peak) in enumerate(((8192,448266240,10236822584),
                                                   (32704,1557135360,11488494624))):
            row = self.rows[i]
            self.assertEqual((row["n"],row["allocatedKV"],row["originalPeakBytes"]),(n,alloc,orig_peak))
            stock = (n + 64 + 511)//512*512*46080
            self.assertEqual(alloc-stock,45 << 20)

    def test_config_and_plan_binding(self):
        plan, ref, records, v, score = self.inputs
        spec = plan["variants"]["32704"]["current"]
        self.assertEqual(G["route"](dict(reversed(spec.items()))), self.rows[1]["current"])
        for key, value in (("build","other"), ("settings",{}), ("binary","0"*64), ("headers",{"x":"y"})):
            other = deepcopy(plan)
            variant = other["variants"]["32704"]["current"]
            variant[key] = value
            self.assertNotEqual(G["route"](variant)[2], self.rows[1]["current"][2])
            self.assertRaises(ValueError, G["profiles"], other, ref, records, v, score)

    def test_reject_changed_observations(self):
        plan, ref, src, v, score = self.inputs
        for key in ("power","samples","audit","missing","ram_bytes","cache_allocated_bytes","ttft_s","marker",
                    "exact_answer","token_ids","reused_tokens","swapouts_pages","binary_sha256"):
            records = deepcopy(src)
            entry = records["dictionary-current-32704-2"]
            r = entry["row"]
            if key == "power": entry["clock"]["end_power"] = "Battery Power"
            elif key == "samples": entry["samples"] = []
            elif key == "audit": records["audit-original-8192-0"]["row"]["cache_sha256"] = "0"*64
            elif key == "missing": del records["logbook-original-8192-2"]
            elif key == "token_ids": r[key][-1] += 1
            elif key == "exact_answer": r[key] = True
            elif key == "marker": r[key] = []
            else: r[key] = 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                G["profiles"](plan, ref, records, v, score)


if __name__ == "__main__":
    unittest.main()
