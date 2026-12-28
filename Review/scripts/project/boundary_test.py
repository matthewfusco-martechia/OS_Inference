"""CPU-only fixture checks. Run with --tokenizer PATH to the pinned tokenizer."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
from tempfile import TemporaryDirectory
import unittest


b = runpy.run_path(str(Path(__file__).with_name("boundary.py")))


class Boundary(unittest.TestCase):
    def test_public_inputs(self):
        manifest, files = b["generate"](tok)
        raw = b["manifest_bytes"](manifest)
        self.assertEqual(raw, b["FROZEN"].read_bytes())
        self.assertEqual(sha256(raw).hexdigest(), b["PIN"])
        self.assertEqual(len(files), 9)
        cases = {(c["size"], c["name"]): c for c in manifest["cases"]}
        self.assertEqual(len(cases), 9)
        for n in (8192, 16384, 32768):
            rows = {}
            for name in ("baseline", "changed_last", "changed_width"):
                case = cases[n, name]
                blob = files[f"{n}/{name}.json"]
                self.assertEqual(sha256(blob).hexdigest(), case["sha256"])
                row = rows[name] = json.loads(blob)
                self.assertEqual(len(row), n + (2 if name == "changed_width" else 1))
                self.assertEqual(case["project_tokens"], n)
                self.assertEqual(case["project"], f"boundary-{n}")
                self.assertEqual(case["session"], "owner")
                self.assertEqual(row[:n], rows["baseline"][:n])
                public = tok.decode(row[:n], skip_special_tokens=False)
                self.assertNotRegex(public.lower(), r"ticket|private|agent_[ab]")
                self.assertTrue(public.endswith("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>"))
                self.assertEqual(re.findall(r"\d{6,}", public), case["expected"])
                for position, code in zip(case["fact_offsets"], case["expected"], strict=True):
                    self.assertEqual(tok.decode(row[position:position + 6]), code)
                    self.assertLess(position + 6, n)
            self.assertEqual(rows["baseline"][n:], [271])
            self.assertEqual(rows["changed_last"][n:], [198])
            self.assertEqual(rows["changed_width"][n:], [198, 198])
            self.assertEqual(tok.decode(rows["baseline"]), tok.decode(rows["changed_width"]))
            self.assertEqual(cases[n, "changed_last"]["expected_reuse"], n)
            self.assertEqual(cases[n, "changed_width"]["expected_reuse"], 0)
            self.assertEqual(cases[n, "changed_width"]["width"], {8192: 1639, 16384: 1821, 32768: 1928}[n])

    def test_changed_public_id_and_rewritten_manifest(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp) / "inputs"
            self.assertEqual(b["materialize"](tok, folder), b["verify_inputs"](tok, folder))
            with self.assertRaises(FileExistsError):
                b["materialize"](tok, folder)
            path = folder / "8192/baseline.json"
            ids = json.loads(path.read_bytes())
            ids[8191] = 198
            path.write_bytes(b["work"]["encoded"](ids))
            with self.assertRaisesRegex(ValueError, "changed boundary case"):
                b["verify_inputs"](tok, folder)
            plan = folder / "manifest.json"
            manifest = json.loads(plan.read_bytes())
            manifest["cases"][0]["sha256"] = sha256(path.read_bytes()).hexdigest()
            manifest["cases"][0]["project_tokens"] += 1
            plan.write_bytes(b["manifest_bytes"](manifest))
            with self.assertRaisesRegex(ValueError, "unregistered boundary manifest"):
                b["verify_inputs"](tok, folder)

    def test_changed_tokenizer(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "tokenizer.json"
            path.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "wrong Qwen3 tokenizer"):
                b["tokenizer"](path)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    tok = b["tokenizer"](parser.parse_args().tokenizer)
    unittest.main(argv=[__file__])
