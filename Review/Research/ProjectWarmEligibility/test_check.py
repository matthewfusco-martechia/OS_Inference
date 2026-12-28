"""CPU fixtures for the real screen and 200-row replay. No tokenizer or weights."""
from copy import deepcopy
from pathlib import Path
import runpy
import tempfile
import unittest


HERE = Path(__file__).resolve().parent
M = runpy.run_path(str(HERE / "check.py"))
L, Warm = M["L"], M["Warm"]
encode, digest = L["encode"], L["digest"]
V = runpy.run_path(str(HERE.parent / "ProjectPathCheck/test_veto.py"))


class Digits:
    # Only the synthetic numeric response alphabet occurs in controls 03–05.
    @staticmethod
    def decode(ids, skip_special_tokens):
        alphabet = {15+i: str(i) for i in range(10)}
        alphabet.update({220: " ", 151645: ""})
        return "".join(alphabet[x] for x in ids)


def offline():
    root = L["ROOT"]
    reg = runpy.run_path(str(root / "scripts/project/registration.py"))
    manifest = reg["parse"]((root / "docs/prefill/project-verification/manifest.json").read_bytes())
    files = {}
    for c in manifest["cases"]:
        if c["name"] in ("agent_a", "agent_b"):
            # The test adapter supplies an invented matching public prefix and
            # two different suffixes. The actual gate uses the pinned tokenizer.
            suffix = int(c["name"] == "agent_b")
            files[c["path"]] = encode([0] * (c["length"]-1) + [suffix])
    return L["Study"]((reg, Digits(), manifest, files), Warm)


def delay(value, threshold, add, field=""):
    if isinstance(value, dict):
        return {k: delay(v, threshold, add, k) for k, v in value.items()}
    if isinstance(value, list):
        return [delay(v, threshold, add, field) for v in value]
    if field.endswith("_ns") and type(value) is int and value >= threshold:
        return value + add
    return value


def capture(p, i, pin, faster):
    cmd, ring = p["commands"][i], p["arms"][i]
    _, label, mode, v = cmd
    n, value = p["n"], int(v)
    if mode == "decode":
        _, _, event, marker, *_ = V["example"](n, "old", value, "late")
        del marker["arm"]
        if ring == "two":
            event["agent_a"].update(requested_ordinal=value, requested_ns=event["received_ns"]+2)
            if faster:
                event = delay(event, event["chat"]["begin_ns"], 15_000_000)
    else:
        route = ("alone", "alone", "direct") if mode == "alone" else ("agent_a", "prefill", "deadline")
        event, _, marker = V["fixture"](n, *route, ring, p["controls"])
        if mode == "deadline":
            event = delay(event, event["signal_ns"], value*1_000_000)
            event["due_ns"] += value*1_000_000
    if p["profile"] == "prompt":
        # Give both arms an identical private service time for the passing fixture.
        event = delay(event, event["chat"]["first_ns"], 200_000_000)
    event.update(run=label, value=value)
    event["end_ns"] += 2_000_000_000
    event["audited_ns"] += 2_000_000_000
    marker.update(run=label, value=value, ring=ring, decoders=[
        V["control"]["decoder"](event[k], ring) for k in ("agent_a", "agent_b") if event[k]])
    marker["after"]["at_ns"] = event["audited_ns"]+1
    total = dict(dirty_bytes=i+1, swapped_or_compressed_bytes=0, clean_bytes=0,
                 resident_bytes=i+1, wired_bytes=0, reclaimable_bytes=0)
    samples = [dict(seconds=t, rows={"TOTAL": total, "mapped file": total})
               for t in (0.8, 1.6, 2.4, 3.2, 4.0)]
    start = (i + (1 if p["profile"] == "screen" else 20))*5_000_000_000
    elapsed = 4_200_000_000
    trace = dict(command=cmd, binary_sha256=p["binary"], power_start="AC Power", power_end="AC Power",
                 samples=samples, attempted=len(samples), missed=[], elapsed_s=elapsed*1e-9,
                 wall_s=elapsed*1e-9, sampled_peak_bytes=i+1, swapouts=0)
    return dict(events=[event], marker=marker, arm=ring, trace=trace, index=i, pin=pin,
                started_ns=start, ended_ns=start+elapsed, elapsed_ns=elapsed, ack_ns=4_100_000_000,
                swap_before=0, swap_after=0)


def stage(study, root, profile, *, n=8192, binary="b"*64, sealed=True, faster=False):
    root.mkdir()
    plan = study.plan(binary, n, profile)
    raw = encode(plan)
    (root/"plan.json").write_bytes(raw)
    pin = digest(raw)
    if not sealed:
        return pin
    for i in range(len(plan["commands"])):
        (root/f"{i:02}.json").write_bytes(encode(capture(plan, i, pin, faster)))
    report, registry = study.done(root, pin)
    (root/"verified.json").write_bytes(encode(report))
    (root/"registry.json").write_bytes(encode(registry))
    return pin, digest(encode(registry))


class Eligibility(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.study = offline()
        self.screen, self.tail = self.root/"screen", self.root/"tail"
        self.sp, self.ss = stage(self.study, self.screen, "screen")

    def verify(self, tail_pin, mode="preflight", **params):
        settings = dict(screen_pin=self.sp, screen_stamp=self.ss, tail_pin=tail_pin, stage="generation")
        return M["_verify"](self.study, mode, self.screen, self.tail, **dict(settings, **params))

    def test_full_replay_fails_timing_but_measured(self):
        tp, ts = stage(self.study, self.tail, "original-generation")
        result = self.verify(tp, "replay", tail_stamp=ts)
        self.assertTrue(result["complete"])
        self.assertIs(result["target_met"], False)
        self.assertEqual(result["ring"], "two")
        self.assertGreater(result["scheduled_ratio"], 1.10)
        with self.assertRaises(ValueError):
            self.verify(tp)
        with self.assertRaises(ValueError):
            self.verify(tp, "replay", tail_stamp="b"*64)
        (self.tail/"100.json").write_bytes((self.tail/"99.json").read_bytes())
        with self.assertRaises(ValueError):
            self.verify(tp, "replay", tail_stamp=ts)

    def test_full_prompt_pass(self):
        tp, ts = stage(self.study, self.tail, "prompt")
        result = self.verify(tp, "replay", tail_stamp=ts, stage="prompt")
        self.assertIs(result["target_met"], True)
        self.assertIs(result["release_qualified"], False)
        self.assertEqual(result["registered_pairs"], 100)
        self.assertEqual(result["ring"], "two")
        self.assertLessEqual(max(result["submitted_ratio"], result["scheduled_ratio"]), 1.10)

    def test_other_depth_and_prompt(self):
        self.screen = self.root/"faster"
        self.sp, self.ss = stage(self.study, self.screen, "screen", n=32704, faster=True)
        for profile, role, ring in (("generation", "generation", "one"), ("prompt", "prompt", "two")):
            self.tail = self.root/profile
            tp = stage(self.study, self.tail, profile, n=32704, sealed=False)
            result = self.verify(tp, stage=role)
            self.assertTrue(result["prior_32k_a_miss"])
            self.assertIsNone(result["target_met"])
            self.assertEqual(result["ring"], ring)
            with self.assertRaises(ValueError):
                self.verify(tp, stage="generation" if role == "prompt" else "prompt")

    def test_external_receipts_and_inventory(self):
        tp = stage(self.study, self.tail, "original-generation", sealed=False)
        self.assertIsNone(self.verify(tp)["target_met"])
        for key in ("screen_stamp", "screen_pin", "tail_pin"):
            with self.assertRaises(ValueError):
                self.verify(**{**dict(tail_pin=tp), key: "f"*64})
        for name in ("verified.json", "05.json", "registry.json"):
            path = self.screen/name
            saved = path.read_bytes()
            path.write_bytes(saved+b" ")
            with self.assertRaises(ValueError):
                self.verify(tp)
            path.write_bytes(saved)
        (self.tail/"00.started").write_bytes(b"started")
        with self.assertRaises(ValueError):
            self.verify(tp)

    def test_wrong_depth_length_and_binary(self):
        for i, changes in enumerate((dict(profile="generation"), dict(n=32704), dict(binary="a"*64))):
            self.tail = self.root/str(i)
            tp = stage(self.study, self.tail, **dict({"profile": "original-generation"}, **changes), sealed=False)
            with self.assertRaises(ValueError):
                self.verify(tp)

    def test_shared_config_and_failed_screen(self):
        p = self.study.load(self.screen, self.sp)
        result = self.study.replay(self.screen, self.ss)["summary"]
        plan = self.study.plan(p["binary"], 8192, "prompt")
        match = M["_match"]
        for key in ("eligible", "ordinary_delivered", "advance_prompt", "complete"):
            with self.assertRaises(ValueError):
                match(p, dict(result, **{key: False}), plan, "prompt")
        for key in ("host", "inputs", "checkpoint", "sources", "controls", "scores", "cap_bytes",
                    "paired_p95_ceiling", "max_predictions", "memory_limit_exclusive", "additional"):
            with self.assertRaises(ValueError):
                match(p, result, dict(plan, **{key: None}), "prompt")
        for key in ("commands", "arms"):
            changed = deepcopy(plan)
            if key == "arms":
                changed[key][100] = "one"
            else:
                changed[key][99], changed[key][100] = changed[key][100], changed[key][99]
            with self.assertRaises(ValueError):
                match(p, result, changed, "prompt")


if __name__ == "__main__":
    unittest.main()
