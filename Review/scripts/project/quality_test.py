"""CPU-only tests of the registered 32K quality experiment."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import runpy
import tempfile
import unittest


api = runpy.run_path(str(Path(__file__).with_name("quality.py")))
PIN = "13e1e401a9520c23b1ce6e5e7dad0d0c294b5fcd7fd323ed1739f17c853ddf15"
SOURCE = "977add8f4d11d9cbc11ccb34765c459913faecdb96752fd18adbcf690ee0f87e"


def setUpModule():
    global tok, plan, prompts
    tok = api["WORK"]["tokenizer"](TOKENIZER)
    plan, prompts, _ = api["registered"](tok)


def wanted(job):
    codes, order = api["prior"]["records_for_seed"](job["seed"])
    return [codes[i] for i in order]


def predicted(text):
    ids = tok.encode(text, add_special_tokens=False).ids
    return (ids + [151645]*64)[:64]


def complete(folder):
    api["prepare"](folder, tok)
    for job in plan["jobs"]:
        n = f"{job['index']:02}"
        if job["split"] == "archive" and job["arm"] == "original":
            ids = api["anchor"](job["document"])["token_ids"]
        else:
            ids = predicted(" ".join(wanted(job)))
        data = dict(prompt_ids=json.loads(prompts[n+".ids.json"]), token_ids=ids,
                    engine="oscilla-cpp-metal", prefill="mlx", kv_bits=4, prefill_step=2048,
                    dense_prefill=False, split_prefill=False, grouped_prefill=False,
                    reused_tokens=0, split_projections=0, overlapped_attention=0)
        (folder/(n+".result.json")).write_bytes(api["WORK"]["encoded"](data))


class Quality(unittest.TestCase):
    def test_external_pins_and_input_parity(self):
        self.assertEqual(sha256(api["REGISTERED"].read_bytes()).hexdigest(), PIN)
        self.assertEqual(sha256(Path(api["__file__"]).read_bytes()).hexdigest(), SOURCE)
        start = plan["instruction_start"]
        self.assertEqual(start, 32684)
        facts, hashes = set(), set()
        for i in range(0, 8, 2):
            a, b = plan["jobs"][i:i+2]
            left, right = [json.loads(prompts[f"{j:02}.ids.json"]) for j in (i, i+1)]
            self.assertEqual(len(left), 32704)
            self.assertEqual((left[:start], left[start+11:]), (right[:start], right[start+11:]))
            self.assertNotEqual(left[start:start+11], right[start:start+11])
            self.assertEqual(wanted(a), wanted(b))
            self.assertFalse(facts.intersection(wanted(a)))
            facts.update(wanted(a))
            hashes.update((a["prompt_sha256"], b["prompt_sha256"]))
            self.assertEqual({3*p//32704 for p in a["record_starts"]}, {0, 1, 2})
        self.assertEqual((len(facts), len(hashes)), (32, 8))

    def test_archive_keeps_original_scorer(self):
        def result(i):
            job = plan["jobs"][i]
            return api["diagnose"](tok, api["anchor"](job["document"])["token_ids"], job)
        dictionary, log = result(0), result(3)
        self.assertEqual([d["correct_positions"] for d in (dictionary, log)], [0, 4])
        self.assertEqual([s["kind"] for s in dictionary["slots"]], ["malformed"]+["correct"]*6+["other_station"])
        self.assertFalse(dictionary["reached_limit"])
        self.assertTrue(log["includes_labels"] and log["reached_limit"])
        self.assertEqual([s["kind"] for s in log["slots"][5:]], ["unfinished_prefix", "absent", "absent"])
        self.assertEqual(api["summary"]([dictionary, log])["exact_documents"], 0)

    def test_completion_and_assignment_are_distinct(self):
        job = plan["jobs"][4]
        codes = wanted(job)
        def inspect(answer):
            return api["diagnose"](tok, predicted(answer), job)
        labeled = inspect("Elm: "+" ".join(codes))
        self.assertEqual(labeled["correct_positions"], 8)
        self.assertFalse(labeled["well_formed"] or labeled["exact_answer"])
        swapped = inspect(" ".join([codes[1], codes[0], *codes[2:]]))
        self.assertTrue(swapped["well_formed"])
        self.assertEqual([s["kind"] for s in swapped["slots"][:2]], ["other_station"]*2)
        early_stop = inspect(codes[0][:-1])
        self.assertEqual(early_stop["slots"][0]["kind"], "malformed")
        self.assertFalse(early_stop["reached_limit"])
        wrong = inspect("000001 "+" ".join(codes[1:]))
        self.assertEqual(wrong["slots"][0]["kind"], "unknown_code")
        self.assertFalse(wrong["exact_answer"])
        # No stop token alone does not imply that an answer was cut short.
        full = tok.encode(" ".join(codes), add_special_tokens=False).ids + [220]*9
        delivered = api["diagnose"](tok, full, job)
        self.assertTrue(delivered["reached_limit"] and delivered["exact_answer"])
        for bad in ([0]*63, [True]*64, [151936]*64):
            with self.assertRaises(ValueError):
                api["diagnose"](tok, bad, job)

    def test_decision_excludes_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"sample"
            complete(folder)
            held = api["score"](folder, tok)
            self.assertEqual(held["decision"], "retain_original")
            self.assertEqual(held["groups"]["archive"]["revised"]["exact_documents"], 2)
            result = folder/"05.result.json"
            row = json.loads(result.read_bytes())
            row["token_ids"] = predicted("000001")
            result.write_bytes(api["WORK"]["encoded"](row))
            gain = api["score"](folder, tok)
            self.assertEqual(gain["held_out_delta"], dict(exact_documents=1, correct_positions=8))
            self.assertEqual(gain["decision"], "confirm_on_more_documents")

    def test_malformed_measurement_or_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/"sample"
            complete(folder)
            with self.assertRaises(FileExistsError):
                api["prepare"](folder, tok)
            path = folder/"00.result.json"
            initial = json.loads(path.read_bytes())
            for key, value in (("token_ids", initial["token_ids"][:-1]+[220]),
                               ("prompt_ids", json.loads(prompts["01.ids.json"])), ("reused_tokens", 2044),
                               ("split_prefill", True), ("kv_bits", 16)):
                path.write_bytes(api["WORK"]["encoded"](dict(initial, **{key:value})))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    api["score"](folder, tok)
            path.unlink()
            with self.assertRaises(ValueError):
                api["score"](folder, tok)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    TOKENIZER = parser.parse_args().tokenizer
    unittest.main(argv=[__file__])
