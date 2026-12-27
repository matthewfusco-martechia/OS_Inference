"""Offline regression tests for the classic campaign replay. All rows are synthetic."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import runpy
import tempfile
import unittest


api = runpy.run_path(str(Path(__file__).with_name("report.py")))
work = api["work"]
PROBE = sha256(b"synthetic probe").hexdigest()


def setUpModule():
    global tok, index
    tok = work["tokenizer"](TOKENIZER)
    index = api["verify"]["fixture"](tok, work["FROZEN"])


def emit(value):
    return work["encoded"](value)


def counters(dirty, wired):
    return dict(clean_bytes=0, reclaimable_bytes=0, swapped_or_compressed_bytes=1,
                resident_bytes=dirty-1, dirty_bytes=dirty, wired_bytes=wired)


def synthetic(size, phase):
    rows, traces = [], []
    for i, spec in enumerate(api["PHASES"][phase]):
        route = spec[0]
        retained = {}
        project = None
        shared = reserve = 0
        clock = 0.5
        for j, command in enumerate(spec[1:]):
            cancel, _, name = command.rpartition("/")
            case = index[size, name]
            n, cap, width = case["length"], case["project_tokens"], case["width"]
            prompt = case["sha256"]
            ids = tok.encode(" ".join(case["expected"]), add_special_tokens=False).ids
            ids += [151645] * (64-len(ids))
            r = dict(case=name, size=size, length=n, ids=ids, audit=True, sequence=j, prompt_sha256=prompt,
                     cancelled=bool(cancel), reason=cancel, run=f"{size}-{phase}-{i:02}-{j}", route=route,
                     initialize_s=.3, prepare_s=.02, entry_from_spawn_s=.04, request_from_spawn_s=clock,
                     since_entry_s=clock+3-.04, ttft_s=1., visible_s=1.01, total_s=2., wall_s=3.,
                     spawn_visible_s=clock+1.01 if not j else None, peak_mlx_bytes=8 << 30)
            rows.append(r)
            clock += 3.1
            if cancel:
                r.update(preserved=True, ids=ids[:4] if cancel == "decode" else [])
                if not r["ids"]:
                    r.update(visible_s=None, ttft_s=None, total_s=0)
                continue
            used = case["expected_reuse"] if route not in ("fresh", "independent") and j else 0
            if route in ("save", "restored", "damaged", "absent"):
                r["fingerprint_s"] = .25
                if route == "save":
                    r.update(route="shared", write_s=.2, archive_write_bytes=52+46080*cap+1180*(cap//width))
                else:
                    if route != "restored" or name == "changed_width":
                        r.update(route="fallback", reason="archive unavailable or rejected")
                        if name == "changed_width":
                            r.update(archive_read_bytes=52, reason="no compatible prefix")
                    else:
                        used = case["expected_reuse"]
                        r["archive_read_bytes"] = 52 + 46080*used + 1180*(used//width) + 60*(used < cap)
                    r.update(restore_s=.1, restored_tokens=used)
            r.update(cache_sha256=sha256(prompt.encode()).hexdigest(), cache_bytes=(n+63)*46080,
                     reused=used, processed=n-used)
            if route in ("live", "fresh"):
                if j:
                    r["prior_case"] = spec[j]
                r["allocated_bytes"] = ((n+1088+511)//512)*512*46080
                continue
            if case["project"] != project:
                retained.clear()
                if project:
                    r["wrong_scope_rejected"] = True
                project = case["project"]
                reserve = (cap - cap%width) if route != "independent" else 0
                shared = used if r["route"] == "restored" else reserve
            prefix = shared if not j else used
            target = name if name in ("agent_b", "chat", "chat_short") else "first"
            retained[target] = n+63-prefix
            units = (reserve+511)//512 + sum(v//512+1 for v in retained.values())
            r.update(allocated_bytes=units*512*46080, shared_bytes=shared*46080, prefix_used=prefix,
                     private_bytes=sum(retained.values())*46080, shared_tokens=shared,
                     current_private_bytes=retained[target]*46080)
        sample = dict(seconds=1.1, rows={"TOTAL": counters(101, 90), "mapped file": counters(11, 80)})
        traces.append(dict(attempted=3, samples=[sample], missed=[2.0, clock], elapsed_s=clock+.01, wall_s=clock+.01,
                           power_start="Battery Power", power_end="Battery Power", binary_sha256=PROBE,
                           swapouts=0, sampled_peak_bytes=170, command=spec))
    return rows, traces


def phase_folder(parent, phase, n=8192, probe=PROBE):
    folder = parent / f"{n}-{phase}"
    folder.mkdir()
    plan = dict(size=n, phase=phase, platform=api["HOST"], driver_sha256=api["DRIVER"],
                model=work["prior"]["PROFILE"], manifest_sha256=api["verify"]["MANIFEST_PIN"],
                schedule=api["PHASES"][phase], binary_sha256=probe,
                cache_policy="warm files, new process for each command")
    (folder / "plan.json").write_bytes(emit(plan))
    rows, traces = synthetic(n, phase)
    (folder / "results.jsonl").write_bytes(b"".join(map(emit, rows)))
    for j, trace in enumerate(traces):
        trace["binary_sha256"] = probe
        (folder/f"{folder.name}-{j:02}.trace.json").write_bytes(emit(trace))
    return folder


def run_phase(phase, changed, size=8192):
    phases = {"controls": synthetic(size, "controls"), phase: changed}
    return api["replay"](size, phases, PROBE, index, tok, {})


class Replay(unittest.TestCase):
    def test_full_schedule_both_sizes(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirs = [phase_folder(Path(tmp), p, n) for p in api["PHASES"] for n in work["SIZES"]]
            report = api["report"](dirs, TOKENIZER)
            self.assertEqual(report["status"], "diagnostic_complete")
            self.assertFalse(report["release_qualified"])
            for d in report["lengths"].values():
                self.assertEqual(d["matched_ids"], d["expected_ids"])
                self.assertEqual(d["cancelled"], 2)
                self.assertEqual(d["matching_caches"], d["comparisons"])
                self.assertEqual(d["possible_exit_polls"], d["process_count"])
                self.assertEqual(d["other_missed_polls"], d["process_count"])
                self.assertEqual(d["restart_comparisons"]["restart"][1]["save_to_restore_saved_s"], 0)
                self.assertEqual(d["session_comparisons"]["agents"]["shared_vs"]["live"]["agent_ttft_saved_s"], 0)
            self.assertEqual(api["report"](reversed(dirs), TOKENIZER, report["evidence_sha256"]), report)

    def test_pending_mixed_and_tampered(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subset = phase_folder(root, "agents")
            doc = api["report"]([subset, root/"chat-alone"], TOKENIZER)
            self.assertEqual(doc["status"], "diagnostic_subset")
            self.assertEqual(doc["lengths"]["32704"]["status"], "pending")
            self.assertEqual(doc["lengths"]["8192"]["comparisons"], 0)
            self.assertEqual(len(doc["lengths"]["8192"]["missing_fresh"]), 4)
            other = phase_folder(root, "controls", probe="f"*64)
            for folders in ([subset, other], [subset, subset]):
                with self.assertRaises(ValueError):
                    api["report"](folders, TOKENIZER)
            f = subset/"plan.json"
            plan = json.loads(f.read_bytes())
            f.write_bytes(emit(plan)+b" ")
            with self.assertRaises(ValueError):
                api["report"]([subset], TOKENIZER, doc["evidence_sha256"])
            for key, value in (("schedule", plan["schedule"][::-1]), ("driver_sha256", "f"*64),
                               ("model", {}), ("phase", "reverse")):
                f.write_bytes(emit(dict(plan, **{key: value})))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    api["load_phase"](subset, {})

    def test_bad_request(self):
        for phase, k, patch in (("agents", 4, dict(prefix_used=0)), ("agents", 3, dict(private_bytes=0)),
                                ("agents", 9, dict(prior_case="agent_b")), ("restart", 1, dict(restore_s=22)),
                                ("restart", 1, dict(restored_tokens=0)), ("restart", 0, dict(archive_write_bytes=0)),
                                ("restart", 3, dict(spawn_visible_s=1.3)), ("cancel", 4, dict(preserved=False)),
                                ("cancel", 7, dict(ids=[88])), ("cancel", 3, dict(since_entry_s=1)),
                                ("miss", 1, dict(reason="")), ("miss", 2, dict(route="restored")),
                                ("isolation", 5, dict(wrong_scope_rejected=False))):
            fixture = synthetic(8192, phase)
            fixture[0][k].update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                run_phase(phase, fixture)

    def test_mismatches_fail_and_over_budget_is_visible(self):
        for item in ("digest", "last_id", "leak"):
            fixture = synthetic(8192, "cancel")
            r = fixture[0][6]
            if item == "digest":
                r["cache_sha256"] = "1"*64
            elif item == "last_id":
                r["ids"][-1] = 42
            else:
                r["ids"][-6:] = tok.encode(work["SECRETS"]["agent_b"], add_special_tokens=False).ids
            self.assertEqual(run_phase("cancel", fixture)["status"], "failed")
        fixture = synthetic(8192, "restart")
        t = fixture[1][0]
        t["samples"][0]["rows"]["TOTAL"]["wired_bytes"] = 12 << 30
        t["sampled_peak_bytes"] = 12 << 30
        summary = run_phase("restart", fixture)
        self.assertFalse(summary["sampled_below_12_gib"])
        self.assertTrue(summary["phase_memory"]["controls"]["sampled_below_12_gib"])

    def test_bad_process(self):
        source = synthetic(8192, "short")
        for update in (dict(power_end="AC Power"), dict(swapouts=True), dict(wall_s=2), dict(attempted=1),
                       dict(missed=[1.0, 1.1]), dict(binary_sha256="c"*64), dict(sampled_peak_bytes=171)):
            trial = deepcopy(source)
            trial[1][0].update(update)
            with self.subTest(update=update), self.assertRaises(ValueError):
                run_phase("short", trial)
        source[1][0]["samples"][0]["rows"]["TOTAL"]["resident_bytes"] = 200
        with self.assertRaises(ValueError):
            run_phase("short", source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True, type=Path)
    TOKENIZER = parser.parse_args().tokenizer
    unittest.main(argv=[__file__])
