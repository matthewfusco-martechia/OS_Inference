"""All optional studies are synthetic in memory. Only K32-02 is read from disk."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

R = runpy.run_path(str(Path(__file__).with_name("review.py")))
digest, encode = R["digest"], R["encode"]
base = R["load"]("screen", R["ROOT"], R["INDEX"])


def proof(n, prompt, altered=False):
    checkpoint = base[0]["checkpoint"]
    out = dict(schema=1, profile="k32", key=32, value=64, pitch=R["PITCH"][n],
               checkpoint=checkpoint, prompt_sha256=prompt)
    for label, count in [("prefill", n), ("final", n+63)]:
        domain = f"oscilla-kv-v1|{checkpoint}|{prompt}|{n}|{count}|40|8|4|32|64"
        planes = [digest(f"{domain}|{i}".encode()) for i in range(240)]
        if altered and label == "final":
            planes[17] = digest(b"different final plane")
        root = digest(("\n".join([domain, "root", *planes]) + "\n").encode())
        out[label] = dict(sha256=root, planes=planes, active_tokens=count, active_bytes=count*48640)
    out["prefix_after_decode"] = out["prefill"]["sha256"]
    return out


def fixture(kind, changed_kv=False):
    old, first, measured = base
    binding = dict(plan=first["plan_sha256"], evidence=first["evidence_sha256"], rows_bound=18)
    p = dict(old, jobs=[])
    report, rows = dict(rows=[]), []
    if kind == "repeat":
        p.update(first_pin=binding["plan"], first_evidence=binding["evidence"])
        report.update(first_plan=binding["plan"], first_evidence=binding["evidence"],
                      forced_ids_checked_against_first=1152, pairs=first["pairs"])
    else:
        names = ("Cmlx ComplexModule Crypto EventSource Hub HuggingFace InternalCollectionsUtilities "
                 "Jinja MLX MLXLLM MLXLMCommon MLXNN MLXOptimizers Numerics OrderedCollections OscillaKernels "
                 "RealModule Tokenizers _NumericsShims yyjson").split()
        p.update(objects=dict(zip([k+".o" for k in names], old["objects"], strict=True)), screen=binding,
                 registered_cli={"g64": "1"*64, "k32": "2"*64})
        report["prior"] = binding
        if kind == "native":
            binding.update(executables=old["registered_cli"], rows_replayed=18)
            p.update(stage=R["NATIVE"], fast_parent=R["FAST"])
        else:
            binding.update(executable=old["registered_cli"]["k32"],
                           rows_replayed=[0, 1, 2, 3] if kind == "active" else [4, 5, 10, 11, 12, 13, 14, 15])
            if kind == "fast":
                p.update(binary="3"*64, stage=R["FAST"], stage_parent=old["stage"]["k32"])
            else:
                p.update(stage=R["ACTIVE"])
                report.update(profile="k32", groups=R["K32"], executable="2"*64)
    for i, prior in enumerate(R["ORDER"][kind]):
        job = deepcopy(old["jobs"][prior])
        job["index"] = i
        p["jobs"].append(job)
        n, prompt = job["n"], job["prompt_file_sha256"]
        row, trace = deepcopy(measured[prior])
        trace.update(index=i, spawn_ns=measured[-1][1]["spawn_ns"]+(i+1)*10**12)
        rows.append((row, trace))
        if kind == "repeat":
            continue
        key = "control" if job["group"] == 64 else "candidate"
        source = first["pairs"][prior//2][key]
        score = dict(index=i, ids_sha256=source["predictions_sha256"], sampled_peak_gib=source["sampled_peak_gib"])
        report["rows"].append(score)
        state = None
        if kind == "active" or kind == "fast" and i < 8:
            state = proof(n, prompt, changed_kv and i == 2)
            cache = R["active"](state, p["checkpoint"], prompt, n)
        if kind == "active":
            job.update(name=f"baseline_{i}", prior=dict(index=prior, ids=score["ids_sha256"], output=trace["result_sha256"]))
            job["command"][1] = job["name"]+".ids.json"
            row.update(active_kv=state, native_active_rows=n+63)
            trace.update(binary_sha256="2"*64, command=job["command"])
            score.update(first_changed_id=None, prior=job["prior"], prompt_sha256=prompt, **cache)
            continue
        through = digest(encode(row["token_ids"][:source["visible_ids"]+1]))
        job.update(prior=dict(index=prior, score=dict(ids_sha256=score["ids_sha256"], through_stop_sha256=through)))
        info = dict(schema=1, arm="native", audit=False, n=n, reused=0, limit=64, width=2044, chunks=16, pitch=33792,
                    active=n+63, appends=680, kg=32, vg=64, prompt_sha256=prompt, active_kv=state)
        if kind == "fast":
            prefix = b"M5_K32 "
            arm = ("reference", "native", "native", "reference")[i%4] if i<8 else ("native", "reference", "reference", "native")[i%4]
            info.update(arm=arm, audit=i<8)
            job.update(arm=arm, audit=i<8, env=dict(OS_FAST_K32=arm, OS_FAST_K32_AUDIT=str(int(i<8))))
            job["prior"]["result"] = trace["result_sha256"]
            trace.update(binary_sha256="3"*64)
            score.update(audit=i<8, cache=cache if i<8 else None)
        else:
            prefix = b"M5_WIDTHS "
            arm = "g64" if key == "control" else "k32"
            info.update(profile=arm, kg=64 if arm=="g64" else 32)
            job.update(arm=arm, env=dict(OS_NATIVE_WIDTH=arm))
            trace.update(binary_sha256=p["registered_cli"][arm])
        native = info["arm"] == "native"
        info.update(projections=3120 if native else 0, tails=195 if native else 0, histories=585 if native else 0,
                    history_tails=39 if native else 0, fused=624 if native else 0)
        trace.update(exit_code=0, route=info, stderr_sha256=digest(prefix+encode(info)+b"\n"))
        score.update(arm=arm, case=job["name"], prior_index=prior, matching_ids=64, matched_anchor=True,
                     matched_through_stop=True, failures=[], through_stop_sha256=through, strict=source["exact"],
                     stop_id=source["stop_id"], visible_ids=source["visible_ids"], fields=source["fields"],
                     raw_slots=source["raw_slot_correct"], correct=source["correct_positions"],
                     ttft_s=row["ttft_s"], forced_completion_s=row["ttft_s"]+63/row["decode_tps"])
    return p, report, rows


class Review(unittest.TestCase):
    def test_original(self):
        result = R["review"]()
        self.assertFalse(result["original_no_mean_loss_both_lengths"])
        self.assertIsNone(result["fast"])
        self.assertEqual(result["screen"]["ids_after_stop"], 426)
        self.assertEqual(sum(x["only_after_stop"] for x in result["original_pairs"].values()), 5)
        self.assertEqual(result["original_pairs"]["32704"]["k32_fields"], 47)

    def test_four_schedules(self):
        for kind, pairs in [("repeat", 0), ("active", 2), ("fast", 4), ("native", 0)]:
            self.assertEqual(R["audit"](kind, fixture(kind), base)[0]["active_pairs"], pairs)

    def test_wrong_profile_after_stop(self):
        study = fixture("repeat")
        study[2][0][0]["token_ids"] = base[2][0][0]["token_ids"]
        with self.assertRaisesRegex(ValueError, "after first stop"):
            R["audit"]("repeat", study, base)

    def test_drift_even_when_visible_score_unchanged(self):
        study = fixture("native")
        study[2][0][0]["token_ids"][27] = 151643
        with self.assertRaisesRegex(ValueError, "through first stop"):
            R["audit"]("native", study, base)

    def test_incompatible_profile(self):
        study = fixture("active")
        study[2][0][0]["kv_group_size"] = dict(key=64, value=32)
        with self.assertRaisesRegex(ValueError, "kv_group_size"):
            R["audit"]("active", study, base)

    def test_different_valid_cache_roots(self):
        with self.assertRaisesRegex(ValueError, "different observed KV"):
            R["audit"]("active", fixture("active", True), base)

    def test_wrong_prompt(self):
        study = fixture("fast")
        study[0]["jobs"][0]["prompt_file_sha256"] = study[0]["jobs"][2]["prompt_file_sha256"]
        with self.assertRaisesRegex(ValueError, "prompt_file"):
            R["audit"]("fast", study, base)

    def test_timing_does_not_supply_a_state(self):
        study = fixture("fast")
        t = study[2][8][1]
        t["route"]["active_kv"] = study[2][0][1]["route"]["active_kv"]
        t["stderr_sha256"] = digest(b"M5_K32 " + encode(t["route"]) + b"\n")
        with self.assertRaisesRegex(ValueError, "unexpected cache"):
            R["audit"]("fast", study, base)

    def test_unrelated_parent(self):
        study = fixture("native")
        study[0]["screen"]["evidence"] = "1"*64
        with self.assertRaisesRegex(ValueError, "different evidence"):
            R["audit"]("native", study, base)

    def test_plausible_g64_width_but_wrong_group_id(self):
        study = fixture("native")
        study[0]["jobs"][1]["group"] = "k32"
        with self.assertRaisesRegex(ValueError, "different group"):
            R["audit"]("native", study, base)

    def test_earlier_prefix_was_overwritten(self):
        study = fixture("active")
        state = study[2][0][0]["active_kv"]
        state["prefix_after_decode"] = state["final"]["sha256"]
        with self.assertRaisesRegex(ValueError, "prefix_after_decode"):
            R["audit"]("active", study, base)


if __name__ == "__main__":
    unittest.main()
