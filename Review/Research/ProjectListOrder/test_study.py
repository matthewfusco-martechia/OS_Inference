"""Offline-only regression tests. No collector process, weights or device."""
from argparse import ArgumentParser
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

HERE = Path(__file__).resolve().parent
s = runpy.run_path(str(HERE/"study.py"))
G, LIB, Study = s["g"], s["lib"], s["Study"]
encode, digest, write = s["encode"], s["digest"], s["write"]
N = s["N"]
CODES, ORIGINAL = s["prior"]["records_for_seed"](s["SEED"])
ORDERS = {}
for name, j in zip(s["CASES"], (1, 7, 4), strict=True):
    order = list(ORIGINAL)
    order[1], order[j] = order[j], order[1]
    ORDERS[name] = order
BINARY = {"g64":"a"*64, "k32":"b"*64}
TOKENIZER = None


class Stub:
    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(x) if x != 151645 else "" if skip_special_tokens else "<stop>" for x in ids)


def reply(name, count=7):
    return " ".join(CODES[k] for k in ORDERS[name][:count])


def ids(text):
    assert len(text) < 64
    return list(map(ord, text)) + [151645] + [32] * (63-len(text))


def answer(name, text=None):
    tokens = ids(reply(name) if text is None else text)
    return dict(name=name, **s["grade"](Stub(), tokens, CODES, ORDERS[name]))


def fixture():
    # Synthetic ID alphabet and counter values. Never executable as a registered plan.
    study = object.__new__(Study)
    study.lib, study.tok, study.after = LIB, Stub(), 0
    study.data = {(N, k): (encode([n]*N)[:-1], None, None, None)
                  for n, k in enumerate(s["CASES"])}
    study.orders, study.codes = ORDERS, CODES
    study.anchors = {arm:ids(reply("original")) for arm in s["ARMS"]}
    study.old = dict(objects=["1"*64]*20, host=LIB["classic"]["HOST"], registered_cli={},
                     inputs={}, checkpoint=LIB["assets"]["checkpoint_sha256"])
    return study


def observation(study, job, prev, mutate=None):
    i, arm = job["index"], job["group"]
    tokens = ids(reply(job["name"]))
    row = dict(token_ids=tokens, prompt_ids=s["parse"](study.data[N, job["name"]][0]),
               text=study.tok.decode(tokens), engine="oscilla-cpp-metal", prefill="mlx", prefill_step=2048,
               kv_bits=4, kv_group_size=s["WIDTH"][arm], kv_allocated_bytes=job["allocated"],
               split_prefill=False, dense_prefill=False, grouped_prefill=False,
               reused_tokens=0, split_projections=0, overlapped_attention=0,
               ttft_s=.5, first_text_s=.51, decode_tps=63, resident_bytes=100,
               phys_footprint_peak_bytes=101)
    memory = dict(dirty_bytes=0, swapped_or_compressed_bytes=0, clean_bytes=100,
                  reclaimable_bytes=0, resident_bytes=100, wired_bytes=0)
    sample = {"TOTAL":memory, "mapped file":memory}
    trace = dict(index=i, previous_sha256=prev, command=job["command"], binary_sha256=BINARY[arm],
                 checkpoint_sha256=LIB["assets"]["checkpoint_sha256"], preflight_swapouts=0,
                 spawn_ns=(10*i+1)*10**9, power_start="AC Power", power_end="AC Power",
                 elapsed_s=2, wall_s=2, swapouts=0, attempted=2, sampled_peak_bytes=100,
                 samples=[dict(rows=sample, seconds=t) for t in (.75,1.5)], missed=[], exit_poll=False)
    if mutate:
        mutate(row, trace)
    row["text"] = study.tok.decode(row["token_ids"])
    raw = G["swift"](row)
    trace["result_sha256"] = digest(raw)
    return G["substitute"](raw, row, G["EMPTY"]), encode(trace)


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
            record, trace = observation(self.study, job, prev, mutate if i == n-1 else None)
            attempt = encode(dict(plan=self.pin, index=i, previous=prev))
            for suffix, data in (("attempt",attempt), ("result",record), ("trace",trace)):
                write(self.root/f"{i:02}.{suffix}.json", data)
            prev = digest(trace)

    def test_replay_and_seal(self):
        self.register(6)
        with TemporaryDirectory(dir=HERE) as tmp:
            out = Path(tmp)/"sealed"
            report = self.study.seal(self.root, self.pin, out)
            self.assertTrue(report["complete"])
            self.assertFalse(report["eligible_for_unseen"] or report["timing_eligible"] or report["release_qualified"])
            self.assertEqual(report["contrasts"]["g64"]["pattern"], "late_omission_moves_to_cedar")
            self.assertEqual(report, self.study.replay(out, self.pin, report["evidence_sha256"]))
            self.assertNotIn(reply("original"), encode(report).decode())
            with self.assertRaises(ValueError):
                self.study.replay(out, self.pin, "0"*64)
            write(out/"unexpected", b"x")
            with self.assertRaises(ValueError):
                self.study.replay(out, self.pin)

    def test_anchor_drift_after_stop(self):
        def drift(row, t):
            row["token_ids"][-1] = 33
        self.register(2, drift)
        result = self.study.replay(self.root, self.pin)
        self.assertFalse(result["complete"])
        self.assertEqual(result["failures"], [dict(index=1,codes=["anchor_drift"])])
        self.assertFalse(result["contrasts"])

    def test_scoring_and_controls(self):
        original, exchange, sham = [answer(k) for k in s["CASES"]]
        self.assertEqual(s["compare"]([original, exchange, sham])["pattern"], "late_omission_moves_to_cedar")
        changed = answer("sham", reply("sham").replace(CODES[0], CODES[2]))
        self.assertEqual(s["compare"]([original, exchange, changed])["pattern"], "inconclusive")
        changed = answer("exchange", reply("exchange").replace(CODES[3], CODES[5]))
        self.assertEqual(s["compare"]([original, changed, sham])["pattern"], "early_elm_attempt_incorrect")
        malformed = answer("original", "9"+reply("original",8))
        self.assertEqual(malformed["correct_positions"], 0)
        self.assertTrue(malformed["slots"]["Cedar"]["raw_slot"])
        self.assertFalse(malformed["format_ok"])
        self.assertEqual(answer("original", "")["shape"], "unresolved")
        self.assertEqual(answer("original", "Hazel: 123456\nCedar: 111111")["shape"], "labelled")
        self.assertEqual(answer("original", "Cedar: 123456")["shape"], "unresolved")
        self.assertTrue(answer("original", reply("original",8))["exact"])

    def test_foreign_marker_even_after_stop(self):
        tokens = ids("ok")
        tokens[-6:] = map(ord, LIB["work"]["SECRETS"]["agent_b"])
        with self.assertRaisesRegex(ValueError, "foreign marker"):
            s["grade"](Stub(), tokens, CODES, ORIGINAL)

    def test_resources_and_route(self):
        for mut in (lambda r,t:t.update(wall_s=10), lambda r,t:t.update(swapouts=1),
                    lambda r,t:t.update(power_end="Battery Power"),
                    lambda r,t:t.update(wall_s=3.1,elapsed_s=3.1),
                    lambda r,t:r.update(reused_tokens=1), lambda r,t:r.update(kv_group_size=32),
                    lambda r,t:r.update(prompt_ids=[3]*N), lambda r,t:r.update(decode_tps=0)):
            raw, trace = observation(self.study,self.plan["jobs"][0],self.pin,mut)
            with self.assertRaises(ValueError):
                self.study.validate(raw, s["parse"](trace), self.plan["jobs"][0], BINARY["g64"], self.pin, 0)

    def test_plan_and_first_missing_job(self):
        with self.assertRaises(ValueError):
            self.study.plan(dict.fromkeys(s["ARMS"], BINARY["g64"]))
        self.plan["jobs"][2]["order"] = self.plan["jobs"][0]["order"]
        changed = encode(self.plan)
        (self.root/"plan.json").write_bytes(changed)
        with self.assertRaises(ValueError):
            self.study.collect(self.root, digest(changed))

    def test_interruption_no_completion(self):
        write(self.root/"00.attempt.json", encode(dict(plan=self.pin, index=0, previous=self.pin)))
        self.assertEqual(self.study.replay(self.root, self.pin)["failures"][0]["codes"], ["interrupted"])
        write(self.root/"01.attempt.json", b"{}")
        with self.assertRaises(ValueError):
            self.study.collect(self.root, self.pin)

    def test_published_sources(self):
        if not TOKENIZER:
            self.skipTest("optional local tokenizer")
        study = Study(TOKENIZER)
        self.assertEqual(study.orders, ORDERS)
        self.assertEqual([s["grade"](study.tok, study.anchors[k], study.codes, ORIGINAL)["visible_ids"]
                          for k in s["ARMS"]], [64, 48])
        for name in s["CASES"]:
            self.assertEqual(digest(study.data[N,name][0]), s["stage"]["INPUTS"][name])


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--tokenizer", type=Path)
    args, other = parser.parse_known_args()
    TOKENIZER = args.tokenizer
    unittest.main(argv=["test_study.py", *other])
