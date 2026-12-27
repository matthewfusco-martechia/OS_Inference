"""Ephemeral test doubles for the Mac measurement. Never launches either engine."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from copy import deepcopy
import importlib.util
import io
import json
import os
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
api = runpy.run_path(str(HERE/"milestone.py"))
capture = api["wrapper"]
CARGO = [85556,3145,67605,85015]
TOKENIZER = None


def stub(args, fail, **ignored):
    mlx = args[0].name == "BaselineBench"
    path = Path(args[args.index("--prompt-ids-file")+1] if mlx else args[2])
    prompt = json.loads(path.read_bytes())
    n = len(prompt)
    limit = int(args[args.index("--gen-len" if mlx else "--max-tokens")+1])
    ids = [1]*450 if n == 42 else CARGO+[151645]*(64-len(CARGO))
    output = dict(token_ids=ids, ttft_s=.25, decode_tps=100.,
                  phys_footprint_peak_bytes=2000, peak_rss_bytes=888)
    if mlx:
        return dict(output, prefill_step=2048, prompt_source=str(path), runtime="mlx-swift-lm", api="iterator", loop="upstream",
                    stream="default", cache_eval="on", prefill_chunking="balanced", prompt_len=n, gen_len=limit,
                    eos_ignored=True, warm_requests=0, sampler="ArgMaxSampler", wired_limit_bytes=None,
                    mlx_swift_lm_commit=api["REVISION"], mlx_swift_version="0.33.0",
                    mlx_swift_revision="7ede4fd6d05f63305c1c0ebf4f8c1909a637c574",
                    token_times_ms=[250.+10*i for i in range(limit)], model_dir="DO_NOT_RETAIN")
    output.update(engine="oscilla-cpp-metal", prefill="mlx", kv_bits=16,
                  kv_allocated_bytes=888, first_text_s=.255, prompt_ids=prompt, reused_tokens=0,
                  text="coding test" if n == 42 else "cobalt amber jade",
                  decode_tps=77. if n == 32768 else 97.,
                  phys_footprint_peak_bytes=1000 if n == 16384 else 2000)
    if fail == "gates" and n == 16384:
        output.update(decode_tps=96., phys_footprint_peak_bytes=1001)
    if fail == "mismatch" and n == 42:
        output["token_ids"][-1] = 2
    if "--follow-up" in args:
        output["token_ids"] = CARGO
        full = prompt + CARGO + [151645,198] + api["FOLLOW"]
        output["follow_up"] = dict(output, token_ids=[15221], text="amber", prompt_ids=full,
                                   reused_tokens=n+4, first_text_s=.3 if fail == "gates" else .25, decode_tps=0.)
    elif "--stop-at-eos" in args:
        output.update(token_ids=[15221], text="amber", decode_tps=0.)
    return output


def mocked_measurement(temp, fail=None):
    # Exercise the real stock aggregation and optional observer together.
    # Substitute stdout objects and system readings before invoking main().
    path = capture["DRIVER"]
    spec = importlib.util.spec_from_file_location("test_stock", path)
    stock = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stock)
    stock.run = lambda args, **kwargs: stub(args, fail, **kwargs)
    stock.check_stream = lambda: None
    stock.pre_run_load = lambda: dict(cpu_idle_pct=[98,97], gpu_busy_pct=2)
    (temp/"config.json").write_text('{"model_type":"qwen3","hidden_size":5120,"num_hidden_layers":40}')
    output = temp/"stock.json"
    records = [dict(type="capture", schema=1, compare_sha256=capture["DRIVER_PIN"],
                    wrapper_sha256=capture["digest"](api["CAPTURE"]), profile=capture["MODEL"],
                    fixtures={k:v[2] for k,v in api["FIXTURES"].items()},
                    executables=dict(mlx="e"*64, oscilla="d"*64, launcher=capture["digest"](stock.CLI)),
                    cpu="test", macos="test", ram_bytes=48 << 30)]
    stamps = iter(range(100,1000))
    def boundary():
        t = next(stamps)*10**10
        return dict(monotonic_ns=t, unix_ns=t+100, swapouts_pages=1, power="AC Power")
    normal = False
    observer = capture["observed_main"]
    with patch.dict(observer.__globals__, {"boundary":boundary}), patch.dict(os.environ, OSCILLA_MODEL_DIR=str(temp)), \
            redirect_stdout(io.StringIO()):
        try:
            observer(stock, output, records.append)
            normal = True
        except RuntimeError:
            if fail is None:
                raise
    records.append(dict(type="end", normal_return=normal, assets_stable=True, report_sha256=capture["digest"](output)))
    return output, records


def raw_file(folder, rows):
    path = folder/"raw.jsonl"
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))
    return path


class MacReplay(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_experimental_command_is_not_a_stock_measurement(self):
        for key in capture["EXPERIMENTAL"]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "standard native"):
                capture["select"]({key: 0}, False)

    def test_stock_and_streams(self):
        path, events = mocked_measurement(self.folder)
        basic = api["replay"](path)
        self.assertEqual(basic["parity_evidence"], "runner_claim_only")
        self.assertIsNone(basic["streams"])
        raw = raw_file(self.folder, events)
        self.assertNotIn("DO_NOT_RETAIN", raw.read_text())
        self.assertNotIn(str(self.folder), raw.read_text())
        full = api["replay"](path, raw, TOKENIZER)
        self.assertEqual(full["status"], "stock_gates_met")
        self.assertEqual(full["claimed_pair_ids"], 2890)
        self.assertEqual(full["streams"]["compared_pair_ids"], 2890)
        self.assertEqual(full["streams"]["follow_up"]["matching_positions"], 1)
        self.assertTrue(full["streams"]["constant_power"])
        self.assertEqual(full["streams"]["system_swapouts_pages"], 0)
        self.assertEqual(full["workloads"]["context_16k"]["speed_ratio"], .97)
        self.assertEqual(full["workloads"]["context_16k"]["footprint_ratio"], .5)
        self.assertIsNone(full["workloads"]["context_32k"]["speed_pass"])
        self.assertIsNone(full["workloads"]["context_32k"]["footprint_pass"])
        if TOKENIZER:
            self.assertTrue(full["streams"]["follow_up"]["recall"]["before_stop"])
            for r in full["workloads"]["context_32k"]["raw_comparisons"]:
                self.assertEqual(r["recall"]["positions_before_stop"], [True]*3)

    def test_negative_stock_gates(self):
        path, events = mocked_measurement(self.folder, "gates")
        result = api["replay"](path, raw_file(self.folder, events))
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["failures"], ["context_16k speed", "context_16k footprint", "follow-up latency"])
        self.assertIn("follow-up latency", result["error"])

    def test_32k_retrieval_fails_without_a_speed_threshold(self):
        path, _ = mocked_measurement(self.folder)
        original = json.loads(path.read_bytes())
        probe = original["cases"]["context_32k"]
        self.assertLess(probe["summary"]["speed_ratio"], .97)
        self.assertGreater(probe["summary"]["footprint_ratio"], .5)
        probe["pairs"][2]["recall"] = False
        original.update(passed=False, error="Failed: context_32k retrieval")
        result = api["stock"](original)
        self.assertEqual(result["failures"], ["context_32k retrieval"])
        self.assertEqual(result["workloads"]["context_32k"]["claimed_recall"], [True, True, False, True, True])

    def test_decoding_separates_stop_boundary_and_stock_rule(self):
        if not TOKENIZER:
            self.skipTest("requires the optional frozen tokenizer")
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(TOKENIZER))
        data = dict(token_ids=CARGO[:2]+[151645]+CARGO[2:], text_sha256=capture["sha256"](b"cobalt amber jade").hexdigest())
        result = api["recall"](tok, data)
        self.assertTrue(result["original_rule"])
        self.assertFalse(result["before_stop"])
        self.assertEqual(result["positions_before_stop"], [True, False, False])

    def test_early_stop_retains_mismatch(self):
        path, events = mocked_measurement(self.folder, "mismatch")
        result = api["replay"](path, raw_file(self.folder, events))
        self.assertEqual(result["status"], "incomplete")
        self.assertIn("mismatch at 449", result["error"])
        self.assertEqual(result["workloads"]["coding_prompt"]["raw_comparisons"][0]["first_difference"], 449)
        self.assertEqual(result["claimed_pair_ids"], 0)

    def test_wrong_hash_count_medians_followup(self):
        path, _ = mocked_measurement(self.folder)
        data = json.loads(path.read_bytes())
        for field, value in (("prompt_tokens", 32704), ("prompt_sha256", "0"*64), ("pairs", [])):
            other = deepcopy(data)
            other["cases"]["context_32k"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                api["stock"](other)
        for nested, value in (("speed_ratio", .98), ("footprint_ratio", .1)):
            other = deepcopy(data)
            other["cases"]["context_16k"]["summary"][nested] = value
            with self.assertRaises(ValueError):
                api["stock"](other)
        data["follow_up"]["first_text_s"] = .3
        with self.assertRaises(ValueError):
            api["stock"](data)

    def test_raw_tampering(self):
        path, records = mocked_measurement(self.folder)
        for i, field, value in ((0,"profile",{}), (2,"arm","oscilla"), (2,"requested_source",False),
                                (3,"pair",5), (3,"input_sha256","0"*64), (4,"before",{}),
                                (-1,"assets_stable",False), (-1,"report_sha256","0"*64)):
            rows = deepcopy(records)
            rows[i][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                api["replay"](path, raw_file(self.folder, rows))
        for i, field, value in ((2,"token_times_ms",[]), (3,"token_ids",[1]*449+[2]),
                                (-2,"continuation_ids",[]), (18,"ttft_s",.2)):
            rows = deepcopy(records)
            rows[i]["result"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                api["replay"](path, raw_file(self.folder, rows))
        changed = deepcopy(records)
        changed[10]["end"]["power"] = "Battery Power"
        warning = api["replay"](path, raw_file(self.folder, changed))
        self.assertFalse(warning["streams"]["constant_power"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path)
    TOKENIZER = parser.parse_args().tokenizer
    unittest.main(argv=[__file__])
