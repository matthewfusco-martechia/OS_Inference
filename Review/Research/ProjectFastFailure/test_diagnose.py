"""In-memory adverse witnesses. Never create a device trial or infer missing values."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

d = runpy.run_path(str(Path(__file__).with_name("diagnose.py")))
api = d["helpers"]()
meta, records, report = d["package"](d["DEFAULT"])
encode, sha = d["encode"], d["sha"]
plan = records["plan.json"]


class Toy:
    def decode(self, ids, skip_special_tokens=True):
        return "".join(str(v-15) if 15 <= v <= 24 else " " if v == 220 else
                       "" if v in (151643,151645) and skip_special_tokens else "x" for v in ids)


def simulate(index=7, defect=None):
    """Retain row 06's sampling pattern. All model inputs and the 07 route here are synthetic."""
    job = plan["jobs"][index]
    trace = deepcopy(records["06.trace.json"])
    previous = records[f"{index:02}.attempt.json"]["previous"]
    trace.update(index=index, previous_sha256=previous)
    if index == 7:
        trace["route"].update(arm="reference", projections=0, tails=0, histories=0, history_tails=0, fused=0)
    row = deepcopy(records["06.result.json"])
    anchor = row["token_ids"][:]
    tok = Toy()
    # A constant dummy input exercises byte round trips. No real prompt or tokenizer is used.
    prompt = [15]*job["n"]
    prior = api["lib"]["quality"]["prior"]
    seed = 523649717
    _, order = prior["records_for_seed"](seed)
    case = dict(seed=seed, request_order=[prior["NAMES"][i] for i in order],
                record_starts=[3000*i for i in range(1,9)])
    study = object.__new__(api["Study"])
    study.lib, study.tok, study.profile = api["lib"], tok, "k32"
    study.data = {(job["n"],job["name"]): (encode(prompt),case,anchor,job["prior"])}
    if defect == "ids":
        row["token_ids"][-1] = 198
    if defect == "cache":
        state = trace["route"]["active_kv"]
        changed = state["final"]["planes"][:]
        changed[0] = "d"*64
        state["final"] = api["kv"]["mark"]("k32", job["prompt_file_sha256"], job["n"], job["n"]+63, changed)
    if defect == "late":
        trace["samples"][49]["seconds"] += .050
    if defect == "near":
        trace["samples"][49]["seconds"] += .049
    if defect == "clock":
        trace["wall_s"] += .25
    if defect == "peak":
        values = trace["samples"][1]["rows"]["TOTAL"]
        for k in ("resident_bytes", "dirty_bytes"):
            values[k] += 12 << 30
        trace["sampled_peak_bytes"] = max(map(api["lib"]["classic"]["estimate"], trace["samples"]))
    trace["stderr_sha256"] = sha(b"M5_K32 "+encode(trace["route"]))
    api["c"]["stderr"](b"M5_K32 "+encode(trace["route"]),job)
    raw = dict(row, prompt_ids=prompt, text=tok.decode(row["token_ids"]))
    study.response(raw,job)
    g = api["g"]
    data = g["swift"](raw)+b"\n"
    trace["result_sha256"] = "0"*64 if defect == "digest" else sha(data)
    kept = g["substitute"](data,raw,g["EMPTY"])
    return study.observation(kept, trace, job, plan["binary"], previous, 0)


class Tests(unittest.TestCase):
    def test_original_stop(self):
        result = d["diagnose"]()
        self.assertIsNone(result["failed_audit"]["reason"])
        self.assertFalse(result["timing_eligible"])
        self.assertEqual(result["retained_poll_intervals"][-1]["margin_s"], .049484)
        self.assertNotIn("07.result.json", records)

    def test_both_synthetic_routes_accept_the_earlier_pattern(self):
        for index in (6,7):
            with self.subTest(index=index):
                item, _, _ = simulate(index)
                self.assertEqual(item["failures"], [])

    def test_bounded_poll_gap(self):
        self.assertFalse(simulate(defect="near")[0]["failures"])
        with self.assertRaisesRegex(ValueError, "unobserved memory interval"):
            simulate(defect="late")

    def test_clock_disagreement(self):
        with self.assertRaisesRegex(ValueError, "invalid process clocks"):
            simulate(defect="clock")

    def test_stdout_round_trip_check(self):
        with self.assertRaisesRegex(ValueError, "reconstructed CLI bytes"):
            simulate(defect="digest")

    def test_normal_losses_return_flags(self):
        self.assertIn("anchor_predictions", simulate(defect="ids")[0]["failures"])
        self.assertIn("sampled_peak_at_or_above_12_gib", simulate(defect="peak")[0]["failures"])

    def test_comparison_is_later(self):
        item, state, _ = simulate(defect="cache")
        self.assertFalse(item["failures"])
        with self.assertRaisesRegex(ValueError, "final changed"):
            api["kv"]["compare"](records["06.trace.json"]["route"]["active_kv"], state)


if __name__ == "__main__":
    unittest.main()
