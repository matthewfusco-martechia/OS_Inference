"""CPU mutations only. Fabricated budgets, clocks and commands are never hardware evidence."""
from copy import deepcopy
from pathlib import Path
import runpy
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
C = runpy.run_path(str(HERE / "check.py"))
ENC, SHA = C["encode"], C["sha"]
BAD = (ValueError, AssertionError, KeyError, TypeError, IndexError)
BIN = SHA(b"INERT CPU TEST, NO BINARY")


def synthetic():
    _, examples = C["A"]["veto"]()
    plan = C["plan"](BIN)
    pin = SHA(ENC(plan))
    result = []
    for i in range(24):
        cmd, arm = C["command"](i)
        flag = C["options"](arm)["OS_PROJECT_VETO"]
        which = i//6
        # Historical accepted envelope as a shape fixture only. The third
        # variant is synthetic. Deliberately retain the historical regressions.
        r, = [deepcopy(x) for x in examples[4*which:4*(which+1)]
              if x["arm"] == flag and x["events"][0]["mode"] == cmd[2]]
        start = (i+1)*100_000_000_000
        r.update(index=i, pin=pin, arm=arm, started_ns=start,
                 ended_ns=start + r["ended_ns"] - r["started_ns"])
        r["trace"].update(command=cmd, binary_sha256=BIN)
        r["trace"]["samples"][0]["seconds"] += i/10**6
        e, m = r["events"][0], r["marker"]
        e["run"] = cmd[1]
        m.update(run=cmd[1], variant=arm, receiver=[], joined_before_b=cmd[2] == "decode")
        if cmd[2] == "decode":
            a, b = e["agent_a"], e["agent_b"]
            for job, d in zip((a, b), m["decoders"]):
                d["hints"] = job["requested_ordinal"] or len(job["ids"])-1
                for s in d["veto"]["steps"]:
                    if d["slot"] == 1 or s["ordinal"] == 1:
                        s["rechecked"] = False
            t = [a["return_ns"] + 1, a["return_ns"] + 2, b["polls"][29]["at_ns"] + 1,
                 b["polls"][38]["at_ns"] + 1, b["return_ns"] + 1, b["return_ns"] + 2]
            for phase, at in zip((0, 1, 30, 39, 40, 41), t):
                limit = C["CAP"] if arm == "bounded" and phase not in (0, 41) else 1024 << 20
                m["receiver"].append(dict(phase=phase, at_ns=at, limit=limit, active=8500 << 20,
                                           peak=e["peak_mlx_bytes"], cached=220 << 20))
        result.append(r)
    return result, dict(binary=BIN, pin=pin)


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.args = synthetic()

    def rejects(self, fn, i=5):
        row = deepcopy(self.rows[i])
        fn(row, row["events"][0], row["marker"])
        with self.assertRaises(BAD):
            C["verify_one"](i, row, **self.args)

    def test_complete_and_no_promotion(self):
        original = ENC(self.rows)
        report = C["review"](self.rows, **self.args)
        self.assertEqual(original, ENC(self.rows))
        self.assertEqual(report["status"], "complete")
        s = report["summary"]
        self.assertEqual((s["delivered_ids"], s["matched_active_states"], s["agent_a_wrong"]),
                         (756, 48, 12))
        self.assertEqual(s["all_correct"], 36)
        for key in ("advance", "release_qualified", "paired_p95_established",
                    "all_correct_gate", "descriptive_guards"):
            self.assertFalse(s[key])
        self.assertTrue(s["applied_and_matched"])
        self.assertTrue(s["contrasts"]["bounded_vs_baseline"]["timing"])
        self.assertFalse(s["contrasts"]["bounded_vs_baseline"]["no_rise"])
        self.assertTrue(report["runs"][5]["receiver"]["exposure"])
        self.assertFalse(report["runs"][4]["receiver"]["exposure"])
        loaded = report["runs"][5]
        self.assertEqual(loaded["queue_ns"], sum(loaded["timing"]["queue_parts_ns"]))
        self.assertEqual(loaded["hints"], [8, 27])
        self.assertEqual(loaded["counts"]["discarded"], 1)

    def test_independent_guard_arithmetic(self):
        # Exercise guard math alone on invented values, never reclassify the public screen.
        rows = C["review"](self.rows, **self.args)["runs"]
        for r in rows:
            for k in ("service_ns", "finish_ns", "a_latency_ns", "b_work_ns", "background_ns"):
                r[k] = 10000
            if r["mode"] == "alone":
                r.update(intended_ns=200000000, submit_ns=200000000)
            for k in C["V"]["PEAKS"]:
                r[k] = 10000 - 100*C["VARIANTS"].index(r["arm"])
        compare = C["comparison"]
        self.assertTrue(compare(rows)["descriptive_guards"])
        for i, key, val in ((5, "queue_ns", 20000001), (5, "sampled_peak_bytes", 9900),
                            (5, "lifetime_footprint_bytes", 9901), (5, "a_latency_ns", 10301),
                            (2, "submit_ns", 208000001), (5, "on_time_service", False)):
            x = deepcopy(rows)
            x[i][key] = val
            self.assertFalse(compare(x)["descriptive_guards"], key)

    def test_raw_marker_requires_original_clock(self):
        line = C["MARKER"]+ENC(dict(receiver=[dict(at_ns=123, active=45)]))
        self.assertEqual(C["normalize_marker"](line, 100)["receiver"][0], dict(at_ns=23, active=45))
        for bad in (line+line, line[:-1], line.replace(C["MARKER"], b"PROJECT_VETO "),
                    line.replace(b"123", b"100"), C["MARKER"]+b'{"k":1,"k":2}\n'):
            with self.assertRaises(BAD):
                C["normalize_marker"](bad, 100)

    def test_gate_mask_and_hint_count(self):
        def steps(m, i):
            return m["decoders"][i]["veto"]["steps"]
        self.rejects(lambda r,e,m: steps(m, 0)[0].update(rechecked=True))
        self.rejects(lambda r,e,m: steps(m, 0)[1].update(rechecked=False))
        self.rejects(lambda r,e,m: steps(m, 1)[1].update(rechecked=True))
        self.rejects(lambda r,e,m: steps(m, 0)[8].update(rechecked=True))
        self.rejects(lambda r,e,m: steps(m, 0)[7].update(step=6))
        self.rejects(lambda r,e,m: steps(m, 0)[8].update(ordinal=9))
        self.rejects(lambda r,e,m: steps(m, 0)[7].update(discarded_ns=e["agent_a"]["drained_ns"]+1))
        self.rejects(lambda r,e,m: steps(m, 0)[8].update(attempt_ns=e["agent_a"]["native_resume_ns"]-1))
        self.rejects(lambda r,e,m: steps(m, 0).pop())
        self.rejects(lambda r,e,m: m["decoders"][0].update(hints=9))
        self.rejects(lambda r,e,m: m["decoders"][1].update(hints=True))
        self.rejects(lambda r,e,m: steps(m, 0)[2].update(rechecked=True), 3)
        self.rejects(lambda r,e,m: m.update(variant="moved"))

    def test_marks_and_receiver_only_limit(self):
        self.rejects(lambda r,e,m: m.update(joined_before_b=False))
        self.rejects(lambda r,e,m: m.update(joined_before_b=1))
        self.rejects(lambda r,e,m: m.update(joined_before_b=True), 2)
        self.rejects(lambda r,e,m: m["receiver"].pop())
        self.rejects(lambda r,e,m: m["receiver"][1].update(phase=True))
        self.rejects(lambda r,e,m: m["receiver"][2].update(phase=39))
        self.rejects(lambda r,e,m: m["receiver"][1].update(at_ns=e["agent_b"]["received_ns"]+1))
        self.rejects(lambda r,e,m: m["receiver"][2].update(at_ns=e["agent_b"]["polls"][28]["at_ns"]))
        self.rejects(lambda r,e,m: m["receiver"][4].update(at_ns=e["agent_b"]["return_ns"]-1))
        self.rejects(lambda r,e,m: m["receiver"][5].update(limit=C["CAP"]))
        self.rejects(lambda r,e,m: m["receiver"][3].update(peak=e["peak_mlx_bytes"]-1))
        self.rejects(lambda r,e,m: m["receiver"][3].update(active=e["peak_mlx_bytes"]+1))
        self.rejects(lambda r,e,m: m["receiver"][3].update(cached=-1))
        self.rejects(lambda r,e,m: m["receiver"][1].update(limit=C["CAP"]+1))
        self.rejects(lambda r,e,m: m["receiver"][1].update(limit=C["CAP"]), 4)
        # A legitimate lower prior limit must stay lower. No efficacy credit.
        rows = deepcopy(self.rows)
        for m in rows[5]["marker"]["receiver"]:
            m["limit"] = C["CAP"]-1
        s = C["review"](rows, **self.args)["summary"]
        self.assertFalse(s["applied_and_matched"])
        self.assertFalse(s["descriptive_guards"])

    def test_late_join_kept(self):
        rows = deepcopy(self.rows)
        rows[5]["marker"].update(joined_before_b=False, receiver=[])
        report = C["review"](rows, **self.args)
        self.assertEqual(len(report["runs"]), 24)
        self.assertFalse(report["summary"]["applied_and_matched"])
        self.assertIsNone(report["runs"][5]["receiver"])

    def test_ownership_quality_and_clock(self):
        self.rejects(lambda r,e,m: e.update(owner_denied=False))
        self.rejects(lambda r,e,m: e["agent_a"]["ids"].__setitem__(3, 1))
        self.rejects(lambda r,e,m: e["agent_b"].update(cache_sha256="8"*64))
        self.rejects(lambda r,e,m: e["chat"].update(reused=1))
        self.rejects(lambda r,e,m: e["chat"].update(visible_ns=e["chat"]["token_times_ns"][1]+1))
        self.rejects(lambda r,e,m: e["chat"]["admission"].update(paused=0))
        self.rejects(lambda r,e,m: e["agent_b"]["admission"].update(reserve=0))
        self.rejects(lambda r,e,m: e["final"].pop("2"))
        self.rejects(lambda r,e,m: e.update(signal_ns=e["submit_ns"]+1))
        self.rejects(lambda r,e,m: e["agent_a"].update(requested_ns=e["received_ns"]-1))
        self.rejects(lambda r,e,m: e["chat"].update(status="cancelled"))
        self.rejects(lambda r,e,m: m["preload"].update(retained_bytes=1))

    def test_peak_swap_ack_identity(self):
        self.rejects(lambda r,e,m: m["after"].update(peak_resident_bytes=12 << 30))
        self.rejects(lambda r,e,m: r["trace"].update(missed=[1.25]))
        self.rejects(lambda r,e,m: r.update(swap_after=r["swap_before"]+1))
        self.rejects(lambda r,e,m: r.update(ack_ns=e["audited_ns"]-1))
        self.rejects(lambda r,e,m: r["trace"].update(sampled_peak_bytes=1))
        self.rejects(lambda r,e,m: r["trace"].update(binary_sha256="c"*64))
        self.rejects(lambda r,e,m: r.update(pin="1"*64))
        self.rejects(lambda r,e,m: r.update(arm="moved"))
        self.rejects(lambda r,e,m: r.update(index=True), 1)
        with self.assertRaises(BAD):
            C["review"](self.rows[::-1], **self.args)
        with self.assertRaises(BAD):
            C["review"](self.rows, binary="c"*64, pin=self.args["pin"])
        rows = deepcopy(self.rows[:2])
        rows[1]["swap_before"] += 1
        rows[1]["swap_after"] += 1
        with self.assertRaises(BAD):
            C["review"](rows, **self.args)

    def test_terminal_spent_and_prefix(self):
        failure = dict(index=3, status="orphan", receipt_sha256=SHA(b"synthetic terminal"))
        review = C["review"]
        out = review(self.rows[:3], **self.args, terminal_failure=failure)
        self.assertEqual((out["status"], out["summary"]["outstanding"]), ("stopped", 21))
        self.assertNotIn("contrasts", out["summary"])
        self.assertEqual(review([], **self.args)["status"], "prefix")
        for bad in (dict(failure, index=True), dict(failure, receipt_sha256="0"*64),
                    dict(failure, status="passed"), dict(failure, extra=True)):
            with self.assertRaises(BAD):
                review(self.rows[:3], **self.args, terminal_failure=bad)
        with self.assertRaises(BAD):
            review(self.rows[:4], **self.args, terminal_failure=failure)
        with self.assertRaises(BAD):
            C["package"](self.rows[:3], **self.args)

    def test_sealed_portable_replay(self):
        for n in (0, 5, 24):
            stop = None if n == 24 else dict(index=n, status="preflight", receipt_sha256=SHA(b"stop"))
            data = C["package"](self.rows[:n], **self.args, terminal_failure=stop)
            stamp = SHA(data["registry.json"])
            with tempfile.TemporaryDirectory(dir=HERE) as tmp:
                root = Path(tmp)
                for name, raw in data.items():
                    (root/name).write_bytes(raw)
                out = C["replay"](root, **self.args, stamp=stamp)
                self.assertEqual(len(out["runs"]), n)
                self.assertEqual(out["status"], "complete" if n == 24 else "stopped")
                with self.assertRaises(BAD):
                    C["replay"](root, **self.args, stamp="3"*64)
                (root/"unexpected").write_bytes(b"0")
                with self.assertRaises(BAD):
                    C["replay"](root, **self.args, stamp=stamp)
                (root/"unexpected").unlink()
                out["summary"]["advance"] = True
                altered = C["parse"](data["registry.json"])
                altered["report_sha256"] = SHA(ENC(out))
                (root/"registry.json").write_bytes(ENC(altered))
                (root/"verified.json").write_bytes(ENC(out))
                with self.assertRaises(BAD):
                    C["replay"](root, **self.args, stamp=SHA(ENC(altered)))


if __name__ == "__main__":
    unittest.main()
