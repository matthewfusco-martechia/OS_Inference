"""Synthetic held-out quality tests. No model load or CLI execution."""
from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
api = runpy.run_path(str(HERE/"heldout.py"))
runner = runpy.run_path(str(HERE/"heldout_run.py"))
plan = api["manifest"]()
jobs = {job["name"]: job for job in plan["cases"]}
compact = api["compact"]
candidate = sha256(b"synthetic executable").hexdigest()


def encode(text):
    return tok.encode(text, add_special_tokens=False).ids


def fixed(ids):
    assert len(ids) <= 96
    return ids + [0]*(96-len(ids))


def good(job):
    expected = job["expected"]
    text = expected if type(expected) is str else compact(expected)
    if job["thinking"]:
        text = "synthetic</think>\n\n" + text
    return fixed(encode(text) + [151645])


def native(job):
    return dict(prompt_ids=job["prompt_ids"], token_ids=good(job), kv_bits=4, kv_allocated_bytes=70778880,
                prefill="mlx", engine="oscilla-cpp-metal", prefill_step=2048, dense_prefill=False,
                grouped_prefill=False, split_prefill=False, overlapped_attention=0, split_projections=0,
                reused_tokens=0)


def records(pin=None):
    return [api["header"](plan, pin)] + [dict(case=k, **native(j)) for k, j in jobs.items()]


def save(path, rows):
    raw = "".join(compact(r)+"\n" for r in rows).encode()
    path.write_bytes(raw)
    return sha256(raw).hexdigest()


class ShortTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.stock = Path(tmp.name)/"stock.jsonl"
        self.trial = Path(tmp.name)/"candidate.jsonl"

    def test_registered_prompts(self):
        self.assertEqual([len(j["prompt_ids"]) for j in jobs.values()], [50, 102, 75, 50, 51, 48])
        self.assertEqual(jobs["reasoning"]["prompt"].split("<think>")[0],
                         jobs["reasoning_think"]["prompt"].split("<think>")[0])
        self.assertEqual(jobs["correction"]["prompt"].count("<|im_start|>user\n"), 2)
        for job in jobs.values():
            self.assertTrue(api["score"](tok, job, good(job))["exact"])
        old = fixed(encode("Lime|A7|08:10") + [151643])
        self.assertFalse(api["score"](tok, jobs["correction"], old)["exact"])
        code = fixed(encode("print('not an answer')") + [151645])
        self.assertFalse(api["score"](tok, jobs["code"], code)["exact"])

    def test_hidden_and_empty(self):
        def outcome(name, ids):
            return api["score"](tok, jobs[name], fixed(ids))["outcome"]
        self.assertEqual(outcome("reasoning_think", encode("13")), "truncated_without_visible")
        self.assertEqual(outcome("reasoning_think", encode("13") + [151643,151668]), "stopped_without_visible")
        self.assertEqual(outcome("reasoning_think", [151668]+encode("13")+[151643]), "exact")
        self.assertEqual(outcome("reasoning", [151667,151668]+encode("13")+[151645]), "unexpected_control")
        self.assertEqual(outcome("reasoning", encode("13")+[198]*94), "truncated_with_visible")
        self.assertEqual(outcome("empty_guard", [151645]+encode("NOT_RECORDED")), "stopped_without_visible")
        self.assertEqual(outcome("empty_guard", [198]*96), "truncated_without_visible")
        self.assertEqual(outcome("empty_guard", [198,151643]), "stopped_without_visible")

    def test_arguments(self):
        valid = '{"tags":["optics","test"],"priority":3,"notify":false,"title":"Calibrate beacon"}'
        def evaluate(text):
            return api["score"](tok, jobs["tool"], fixed(encode(text)+[151645]))["exact"]
        self.assertTrue(evaluate(valid))
        for wrong in (valid.replace("3","3.0"), valid.replace("false","0"), valid.replace("3",'"3"'),
                      valid.replace('"optics","test"', '"test","optics"'),
                      valid.replace("3",'3,"priority":3'), valid.replace("3",'3,"extra":null'),
                      valid.replace("3","NaN"), "json\n"+valid):
            self.assertFalse(evaluate(wrong))

    def test_strict_evidence(self):
        stock = records()
        pin = save(self.stock, stock)
        with self.assertRaises(ValueError):
            api["replay"](self.stock, "0"*64, tokenizer)
        with self.assertRaises(ValueError):
            api["replay"](self.stock, pin, tokenizer, self.trial)
        for change in (dict(prompt_ids=[10]), dict(reused_tokens=True), dict(kv_bits=16),
                       dict(token_ids=[1]*95), dict(token_ids=[True]*96), dict(token_ids=[151936]*96)):
            rows = records()
            rows[-1].update(change)
            with self.assertRaises(ValueError):
                api["replay"](self.stock, save(self.stock, rows), tokenizer)
        for rows in [stock[:-1], stock+[stock[-1]], [stock[0], *reversed(stock[1:])]]:
            with self.assertRaises(ValueError):
                api["replay"](self.stock, save(self.stock, rows), tokenizer)

    def test_compare_after_stop(self):
        pin = save(self.stock, records())
        rows = records(candidate)
        rows[1]["token_ids"][-1] = 2
        trial_pin = save(self.trial, rows)
        result = api["replay"](self.stock, pin, tokenizer, self.trial, trial_pin, candidate)
        self.assertEqual(result["stock"]["exact"], 6)
        self.assertEqual(result["candidate"]["exact"], 6)
        self.assertEqual(result["comparison"]["matching_ids"], 575)
        self.assertEqual(result["comparison"]["cases"]["code"]["first_difference"], 95)
        with self.assertRaises(ValueError):
            api["replay"](self.stock, pin, tokenizer, self.trial, trial_pin, "a"*64)

    def test_runner_without_execution(self):
        binary = self.stock.parent/"mock"
        binary.write_bytes(b"synthetic executable")
        binary.chmod(0o700)
        expected = iter(jobs.values())
        def pretend(command, **kwargs):
            job = next(expected)
            self.assertEqual(command[:2], [binary, "probe"])
            self.assertEqual(command[2].read_bytes(), compact(job["prompt_ids"]).encode())
            self.assertEqual(command[3:], ["--max-tokens", "96", "--kv-bits", "4"])
            self.assertIs(kwargs["stdin"], subprocess.DEVNULL)
            raw = {**native(job), **{k: 1 for k in runner["OMIT"]}, "text":"untrusted display"}
            return subprocess.CompletedProcess(command, 0, stdout=compact(raw).encode())
        with patch.dict(os.environ, OSCILLA_MODEL_DIR="synthetic", OS_CORE_QUEUE="1"), \
                patch.dict(runner["registration"], inspect=lambda m,b: api["header"](plan,candidate)), \
                patch.object(subprocess, "run", side_effect=pretend) as mocked:
            pin = runner["run"](self.trial, binary, candidate)
        self.assertEqual(mocked.call_count, 6)
        self.assertNotIn(b"untrusted display", self.trial.read_bytes())
        self.assertEqual(api["arm"](plan, tok, self.trial, pin, candidate)[0]["exact"], 6)


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--tokenizer", type=Path, required=True)
    tokenizer = ap.parse_args().tokenizer
    tok = api["tokenizer"](plan, tokenizer)
    unittest.main(argv=["heldout_test"])
