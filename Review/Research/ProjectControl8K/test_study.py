"""Synthetic CPU tests. Optional --tokenizer and --g64/--k32/--pbench are read-only."""
from argparse import ArgumentParser
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
s = runpy.run_path(str(HERE/"study.py"))
stage, lib, g, Study = (s[k] for k in ("stage", "lib", "g", "Study"))
encode, parse, digest, write = (s[k] for k in ("encode", "parse", "digest", "write"))
BINARY = {"g64":"a"*64, "k32":"b"*64}
FAKE = ["111111", "222222", "333333", "444444"]
HOST = lib["classic"]["HOST"]
ARGS = None


class Stub:
    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(v) if v != 151645 else "" if skip_special_tokens else "<stop>" for v in ids)


def fixture():
    # Synthetic ASCII streams with the same visible answer and different tokens after EOS.
    study = object.__new__(Study)
    study.lib, study.tok, study.after = lib, Stub(), 0
    case = dict(field_names=["early", "middle", "late", "private"], expected=FAKE, session="owner")
    study.data = {(8192, "baseline"): (encode([73]*8192), case, None, None)}
    prefix = list(map(ord, " ".join(FAKE))) + [151645]
    study.anchors = {a:prefix+[32]*(63-len(prefix))+[33+i] for i, a in enumerate(s["ARMS"])}
    study.old = dict(objects=["1"*64]*20, host=HOST, registered_cli={},
                     inputs={}, checkpoint=lib["assets"]["checkpoint_sha256"])
    study.original = {arm:dict(ttft_s=1+i, forced_s=2+i) for i, arm in enumerate(s["ARMS"])}
    return study


def active(arm, altered=""):
    def hashes(key):
        return [digest(f"{arm}:{key}:{i}:{key == altered and i == 239}".encode()) for i in range(240)]
    return s["active_kv"](arm, hashes("prefill"), hashes("final"))


def observation(study, job, previous, mutate=None):
    i, arm = job["index"], job["group"]
    tokens = list(study.anchors[arm])
    packed = job["mode"] == "packed"
    first = 0.5 if job["audit"] else dict(A=.48, B=.45, C=.52, D=.43)[job["cell"]]
    row = dict(token_ids=tokens, prompt_ids=[73]*8192, engine="oscilla-cpp-metal", prefill="mlx",
               prefill_step=2048, kv_bits=4, kv_group_size=s["WIDTH"][arm], kv_allocated_bytes=job["allocated"],
               split_prefill=False, dense_prefill=False, grouped_prefill=False,
               reused_tokens=0, split_projections=0, overlapped_attention=0,
               ttft_s=first, first_text_s=first+.01, decode_tps=63, resident_bytes=100,
               phys_footprint_peak_bytes=101)
    memory = dict(dirty_bytes=0, swapped_or_compressed_bytes=0, clean_bytes=100,
                  reclaimable_bytes=0, resident_bytes=100, wired_bytes=0)
    sample = {"TOTAL":memory, "mapped file":memory}
    route = dict(schema=1, mode=job["mode"], audit=job["audit"], profile=arm, n=8192,
                 pitch=9728, prompt_sha256=stage["PROMPT"], calls=1092 if packed else 0,
                 tails=273 if packed else 0, active_kv=active(arm) if job["audit"] else None,
                 setup_ns=10000, ready_ns=30000000, turn_ns=80000000, returned_ns=1700000000)
    trace = dict(index=i, previous_sha256=previous, command=job["command"], binary_sha256=BINARY[arm],
                 checkpoint_sha256=s["CHECKPOINT"], preflight_swapouts=0, exit_code=0, host=dict(HOST),
                 spawn_ns=(10*i+1)*10**9, power_start="AC Power", power_end="AC Power",
                 elapsed_s=2, wall_s=2, swapouts=0, attempted=2, sampled_peak_bytes=100,
                 samples=[dict(rows=sample, seconds=t) for t in (.75,1.5)], missed=[], exit_poll=False,
                 route=route)
    if mutate:
        mutate(row, trace)
    row["text"] = study.tok.decode(row["token_ids"])
    raw = g["swift"](row)
    trace["result_sha256"] = digest(raw)
    trace["stderr_sha256"] = digest(s["PREFIX"]+encode(trace["route"]))
    return g["substitute"](raw, row, g["EMPTY"]), trace


class Cases(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir=HERE)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.study = fixture()
        self.plan = self.study.plan(BINARY)
        self.pin = digest(encode(self.plan))
        write(self.root/"plan.json", encode(self.plan))

    def register(self, n, mutate=None):
        prev = self.pin
        for i in range(n):
            job = self.plan["jobs"][i]
            result, trace = observation(self.study, job, prev, mutate if i == n-1 else None)
            attempt = encode(dict(plan=self.pin, index=i, previous=prev))
            for suffix, data in (("attempt",attempt), ("result",result), ("trace",encode(trace))):
                write(self.root/f"{i:02}.{suffix}.json", data)
            prev = digest(encode(trace))

    def test_exact_complete_seal(self):
        self.register(20)
        with TemporaryDirectory(dir=HERE) as tmp:
            out = Path(tmp)/"sealed"
            report = self.study.seal(self.root, self.pin, out)
            self.assertTrue(report["complete"])
            self.assertFalse(report["eligible_for_unseen"] or report["timing_eligible"] or report["release_qualified"])
            self.assertEqual(report["original_first_changed_id"], 63)
            self.assertEqual(report["original_delta_pct"]["ttft_s"], 100)
            diag = report["timing_diagnostic"]
            self.assertTrue(diag["warrants_follow_up_8k_only"])
            self.assertEqual(diag["comparisons"]["CD"]["clocks"]["ttft_s"]["mean"], [.52, .43])
            self.assertEqual(report, self.study.replay(out, self.pin, report["evidence_sha256"]))
            self.assertNotIn(" ".join(FAKE), encode(report).decode())
            with self.assertRaises(ValueError):
                self.study.replay(out, self.pin, "0"*64)
            write(out/"unexpected", b"x")
            with self.assertRaises(ValueError):
                self.study.replay(out, self.pin)

    def test_no_early_timing_or_incomplete_pass(self):
        self.register(19)
        report = self.study.replay(self.root, self.pin, partial=True)
        self.assertIsNone(report["timing_diagnostic"])
        with self.assertRaises(ValueError):
            self.study.replay(self.root, self.pin)

    def test_order_sensitivity(self):
        self.register(20)
        rows = self.study.replay(self.root, self.pin)["cases"]
        for r in rows:
            if r["cell"] == "D" and r["block"] in (3,4):
                r["ttft_s"] = .46
        diagnostic = s["timing"](rows)
        self.assertLess(diagnostic["comparisons"]["BD"]["clocks"]["ttft_s"]["mean_delta_pct"], 0)
        self.assertFalse(diagnostic["warrants_follow_up_8k_only"])

    def test_after_stop_failure(self):
        self.register(3, lambda r,t:r["token_ids"].__setitem__(-1, 33))
        report = self.study.replay(self.root, self.pin)
        self.assertEqual(report["failures"], [dict(index=2,codes=["anchor_drift"])])
        self.assertEqual(report["cases"][-1]["first_changed_id"], 63)
        self.assertTrue(report["cases"][-1]["score"]["exact"])

    def test_prefill_mismatch(self):
        self.register(2, lambda r,t:t["route"].update(active_kv=active("g64", "prefill")))
        report = self.study.replay(self.root, self.pin)
        self.assertEqual(report["failures"], [dict(index=1,codes=["prefill_drift"])])
        write(self.root/"02.attempt.json", b"{}")
        with self.assertRaisesRegex(ValueError, "continued after failure"):
            self.study.collect(self.root, self.pin)

    def test_final_mismatch(self):
        self.register(4, lambda r,t:t["route"].update(active_kv=active("k32", "final")))
        report = self.study.replay(self.root, self.pin)
        self.assertEqual(report["failures"], [dict(index=3,codes=["final_drift"])])
        self.assertIsNone(report["timing_diagnostic"])

    def test_resources_host_route_and_clocks(self):
        def foreign(row, t):
            row["token_ids"][-6:] = map(ord, lib["work"]["SECRETS"]["agent_b"])
        for change in (lambda r,t:t.update(wall_s=10), lambda r,t:t.update(swapouts=1),
                       lambda r,t:t.update(host=dict(HOST,ram=12)), lambda r,t:t.update(exit_code=False),
                       lambda r,t:t.update(power_end="Battery Power"), lambda r,t:t.update(samples=[]),
                       lambda r,t:t.update(preflight_swapouts=1), lambda r,t:t.update(spawn_ns=0),
                       lambda r,t:t["route"].update(returned_ns=1_100_000_000),
                       lambda r,t:t["route"].update(turn_ns=1), lambda r,t:t["route"].update(calls=1),
                       lambda r,t:t["route"].update(active_kv=active("k32")), foreign,
                       lambda r,t:t["route"]["active_kv"].update(prefix_after_decode="a"*64),
                       lambda r,t:r.update(reused_tokens=1), lambda r,t:r.update(kv_group_size=32),
                       lambda r,t:r.update(prompt_ids=[3]*8192), lambda r,t:r.update(decode_tps=0)):
            j = self.plan["jobs"][0]
            raw, trace = observation(self.study, j, self.pin, change)
            with self.assertRaises(ValueError):
                self.study.observation(raw, trace, j, BINARY["g64"], self.pin, 0)

    def test_audit_timing_separation(self):
        for i in (0,4):
            job = self.plan["jobs"][i]
            raw, t = observation(self.study, job, self.pin, lambda r,t:t["route"].update(
                audit=not job["audit"], active_kv=active("g64") if i else None))
            with self.assertRaises(ValueError):
                self.study.observation(raw, t, job, BINARY["g64"], self.pin, 0)

    def test_registration_and_restricted_domain(self):
        jobs = self.plan["jobs"]
        self.assertEqual({(j["name"], j["n"], j["prompt_file_sha256"]) for j in jobs},
                         {("baseline",8192,stage["PROMPT"])})
        self.assertEqual([j["index"] for j in jobs if j["audit"]], [0,1,2,3])
        with self.assertRaises(ValueError):
            self.study.collect(self.root, None)
        with self.assertRaises(ValueError):
            self.study.plan({"g64":"a"*64,"k32":"a"*64})
        for key, value in (("name", "other"), ("n", 32704), ("audit", False), ("cell","D")):
            plan = self.study.plan(BINARY)
            plan["jobs"][0][key] = value
            raw = encode(plan)
            (self.root/"plan.json").write_bytes(raw)
            with self.assertRaises(ValueError):
                self.study.collect(self.root, digest(raw))

    def test_previous_and_index(self):
        self.register(2)
        p = self.root/"01.attempt.json"
        old = parse(p.read_bytes())
        for edit in (dict(index=0), dict(previous=self.pin), dict(plan="a"*64)):
            p.write_bytes(encode(dict(old, **edit)))
            with self.assertRaises(ValueError):
                self.study.collect(self.root, self.pin)

    def test_preflight_before_device(self):
        def forbidden():
            self.fail("invalid registration reached the hardware path")
        with patch.dict(s["os"].environ, OS_CORE_QUEUE="1", OS_LOCAL_M5_QUEUE="1"), \
                patch.dict(lib["driver"], platform=forbidden):
            for pin, index in (("c"*64,0), (self.pin,1)):
                with self.assertRaises(ValueError):
                    s["run"](self.study,self.root,pin,index,{},None)
            self.register(2,lambda r,t:t["route"].update(active_kv=active("g64","final")))
            for index in (0,1,2):
                with self.assertRaises(ValueError):
                    s["run"](self.study,self.root,self.pin,index,{},None)

    def test_cap_is_strict_and_terminal(self):
        def breach(row,trace):
            trace["sampled_peak_bytes"] = 12 << 30
            trace["samples"][0]["rows"]["TOTAL"]["wired_bytes"] = 12 << 30
        self.register(1,breach)
        report = self.study.replay(self.root,self.pin)
        self.assertEqual(report["failures"],[dict(index=0,codes=["memory"])])
        self.assertIsNone(report["timing_diagnostic"])

    def test_unknown_failure_and_fabricated_sample(self):
        write(self.root/"00.attempt.json",encode(dict(index=0,plan=self.pin,previous=self.pin)))
        write(self.root/"00.failure.json",encode(dict(phase="verify",code="unknown")))
        with self.assertRaises(ValueError):
            self.study.replay(self.root,self.pin)
        (self.root/"00.failure.json").write_bytes(encode(dict(phase="verify",code="verify")))
        self.assertFalse(self.study.replay(self.root,self.pin)["complete"])
        write(self.root/"00.result.json",b"{}")
        with self.assertRaises(ValueError):
            self.study.replay(self.root,self.pin)

    def test_interrupted(self):
        write(self.root/"00.attempt.json",encode(dict(index=0,plan=self.pin,previous=self.pin)))
        self.assertEqual(self.study.replay(self.root,self.pin)["failures"][0]["codes"],["interrupted"])

    def test_optional_archive(self):
        if not ARGS or not ARGS.tokenizer:
            self.skipTest("supply --tokenizer to check only the archived baseline pair")
        study = Study(ARGS.tokenizer)
        self.assertEqual(list(study.data), [(8192,"baseline")])
        self.assertEqual([i for i in range(64) if study.anchors["g64"][i] != study.anchors["k32"][i]],
                         list(range(32,64)))
        self.assertEqual([study.original[k]["score"]["visible_ids"] for k in s["ARMS"]], [27,27])

    def test_optional_sources(self):
        if not ARGS or not any((ARGS.g64,ARGS.k32,ARGS.pbench)):
            self.skipTest("supply --g64 --k32 --pbench for a private dry source check")
        for group in s["ARMS"]:
            parent = getattr(ARGS,group).resolve()
            files, receipt = stage["render"](group, parent, ARGS.pbench)
            self.assertEqual(digest(receipt), s["STAGES"][group])
            old = parse((parent/"stage.json").read_bytes())
            self.assertEqual({k:digest(blob) for k,blob in files.items() if k.startswith("Sources/")},
                             {k:h for k,h in old["output"].items() if k.startswith("Sources/")})
            key = stage["READER"]
            old_reader, new = (parent/key).read_text(), files[key].decode()
            for start, end in (("private final class ChunkKVCache", "final class PromptReader"),
                               ("    private func reserve(", "    private func resume("),
                               ("        let rem: LMInput.Text", "        let total = input.text.tokens.size - 1"),
                               ("        let total = input.text.tokens.size - 1", "            rem = tail"),
                               ("        let ok = withExtendedLifetime", "        guard ok else")):
                if start.startswith("        let rem:"):
                    self.assertIn(stage["segment"](old_reader, start, end), new)
                else:
                    self.assertEqual(stage["segment"](old_reader,start,end),stage["segment"](new,start,end))
            self.assertEqual(parse(receipt)["prompts"], {"8192/baseline":stage["PROMPT"]})
            self.assertNotIn("32704",files[stage["CLI"]].decode())
            self.assertEqual(new.count("M5ExtendedProjection.install("),1)
            self.assertLess(new.index("try products.finish("),new.index("model.nextTokenLogits("))


if __name__ == "__main__":
    p = ArgumentParser()
    for k in ("tokenizer","g64","k32","pbench"):
        p.add_argument("--"+k, type=Path)
    ARGS = p.parse_args()
    unittest.main(argv=["test_study"], verbosity=2)
