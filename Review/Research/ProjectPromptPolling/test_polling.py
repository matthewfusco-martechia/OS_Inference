"""Invented receipts and optional parent-source check. No tokenizers or device dependencies."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
O, M = (runpy.run_path(str(HERE / f"{name}.py")) for name in ("opportunities", "study"))
P, S, L = M["Polling"], M["S"], M["L"]
BV = runpy.run_path(str(L["LIVE"] / "check_boundaries_test.py"))
JOBS, ARMS = P.schedule(8192, "screen")
PARENT = HERE.parents[2] / "project-prompt-boundaries"
NATIVE = PARENT / "Research/ProjectSession/PromptGates.swift"


def fields(obj, kind, **expected):
    BV["C"]["exact"]({k: obj[k] for k in expected}, expected, kind)


def fixture(index, pickup=None):
    arm, job = ARMS[index], JOBS[index]
    event, controls, marker = BV["sample"](8192, "agent_a", "prefill", "deadline", "fine", None, 3)
    # Inflate only the synthetic gap before submission, and the synthetic claim delay.
    value, dt = int(job[3]), int(job[3])*10**6
    wait = (12 if arm == "fine" else 4)*10**6
    submit, claim = event["submit_ns"], event["chat"]["begin_ns"]
    def shift(v, k=""):
        if type(v) is dict:
            return {key: shift(a, key) for key, a in v.items()}
        if type(v) is list:
            return [shift(a, k) for a in v]
        if v is not None and k.endswith("_ns"):
            return v + dt * (v >= submit) + wait * (v >= claim)
        return v
    event, marker = shift(event), shift(marker)
    event.update(run=job[1], value=value, due_ns=event["due_ns"]+dt, peak_mlx_bytes=1 << 30)
    marker.update(run=job[1], value=value, polling=arm, samples=[])
    marker["after"]["peak_mlx_bytes"] = event["peak_mlx_bytes"]
    first = [41]
    for i in range(39):
        if arm == "four":
            first.extend((81+i, 42+i, 120+i, i+1))
        else:
            first.extend((42+i, i+1))
    if pickup is None:
        pickup = 120 if arm == "four" else 42
    for slot, key in enumerate(("agent_a", "agent_b")):
        job_row = event[key]
        frame = marker["boundaries"][slot]
        codes = first if slot else first[:first.index(pickup)+1]
        polls = [dict(at_ns=job_row["opened_ns"]+2*(i+1), rows=frame["end"], layer=code)
                 for i, code in enumerate(codes)]
        if slot:
            polls.extend(job_row["polls"][79:])
        else:
            polls[-1]["at_ns"] = event["chat"]["begin_ns"]
        job_row["polls"] = polls
        frame.update(stages=codes, evaluated=sum(c >= 42 for c in codes),
                     pickup=None if slot else pickup)
        marker["samples"].append([
            dict(start_ns=p["at_ns"]-1, at_ns=p["at_ns"], active_bytes=900 << 20, peak_bytes=950 << 20,
                 before_bytes=875 << 20, prior_peak_bytes=950 << 20,
                 cache_bytes=1000, code=p["layer"],
                 tensor_bytes=(2048-slot)*2*(5120 if 81 <= p["layer"] <= 119 else 17408))
            for p in polls if p["layer"] >= 42])
    plan = dict(n=8192, profile="screen", controls=controls, scores={
        name: dict(exact=True, visible=True) for name in L["M"]["NAMES"]})
    return event, marker, plan


def replay(index, sample):
    e, m, p = sample
    row = P.verify([dict(classic=dict(fields=fields))], p, e, m, JOBS[index], ARMS[index],
                   e["audited_ns"]+10000)
    return dict(row, arm=ARMS[index], sampled_peak_bytes=10 << 30, sampled_below_12_gib=True,
                missed_polls=0, swapouts=0)


class TestPolling(unittest.TestCase):
    def test_published_traces_and_geometry(self):
        for n, values in [(8192, [54.89, 27.30, 18.03, 13.64]), (32704, [53.47, 26.60, 17.75, 13.26])]:
            r = O["analyze"](n)
            self.assertFalse(r["p95_qualified"])
            self.assertEqual(len(r["traces"]), 8)
            self.assertEqual([round(t, 2) for t in r["median_of_trace_quantiles_ms"]["0"]], values)
            _, event = O["inputs"](n)[0]
            event["agent_a"]["polls"].pop(2)
            with self.assertRaises(ValueError):
                O["timeline"](n, event)
            with self.assertRaises(ValueError):
                O["pinned"](O["EVIDENCE"]/O["PINS"][n][0], "index.json", "1"*64)

    @unittest.skipUnless(NATIVE.is_file(), "optional reviewed native parent")
    def test_native(self):
        old = S["inventory"](PARENT)
        new = S["render"](old)
        self.assertEqual(S["digest"](new), S["SOURCE"])
        self.assertEqual({key for key in old if old[key] != new[key]},
                         {S[k] for k in ("STEPS", "GATES", "WARM", "HOST", "READER", "BUILD")})
        reader = new[S["READER"]].decode()
        self.assertEqual(reader.replace(S["LOOP"], self.old_loop()), old[S["READER"]].decode())
        self.assertIn("if !pass.inbox.polling(job) { break }", S["LOOP"])
        gates = new[S["GATES"]].decode()
        self.assertEqual(gates.count("super.callAsFunction(x)"), 1)
        self.assertIn("input === expectedInput", gates)
        self.assertIn("MLX.Stream.gpu.synchronize()", gates)
        self.assertIn("ticket.shareable == 0", gates)
        self.assertIn("original === delivered", gates)
        self.assertIn("selected == .four ? [81, 42, 120] : [42]", gates)
        bad = dict(old)
        bad[S["GATES"]] += b"\n"
        with self.assertRaises(ValueError):
            S["render"](bad)

    @staticmethod
    def old_loop():
        return """                    try promptGates.evaluateGate(layer - 1)
                    try liveOpportunity(pass, job, end: end, layer: 41 + layer)
                    if !pass.inbox.polling(job) { break }
                    try checkpoint()"""

    def test_fixed_registration(self):
        self.assertEqual(len(JOBS), 16)
        self.assertEqual(ARMS, ["fine","four","four","fine"]*4)
        self.assertEqual([int(j[3]) for j in JOBS[::2]], list(M["B"]["DEADLINES"]))
        self.assertEqual(P.files()["base"], M["Reference"].source)
        for arm in M["ARMS"]:
            self.assertEqual(P.options(arm), dict(OS_PROJECT_WARM="1", OS_PROJECT_WARM_RING="two",
                OS_PROJECT_BOUNDARIES="fine", OS_PROJECT_PROMPT_POLLING=arm))
        for args in [(32704,"screen"), (8192,"prompt")]:
            with self.assertRaises(ValueError):
                P.schedule(*args)

    def test_delivery_at_every_cut_and_unmodified_continuation(self):
        for index, codes in [(0, BV["C"]["FIRST"]), (1, M["FIRST"])]:
            for code in codes:
                row = replay(index, fixture(index, code))
                self.assertEqual((row["claim_code"], row["extra_pickup"]), (code, code > 80))
                self.assertEqual(row["kv_required_bytes"], 630 << 20)
                self.assertTrue(row["on_time_service"])
                self.assertEqual(row["tokens"], 63)

    def test_reject_lost_receipt_or_changed_active_state(self):
        for change in (
            lambda e,m: e["agent_a"]["polls"].pop(1),
            lambda e,m: e["agent_a"]["polls"][1].update(layer=120),
            lambda e,m: e["agent_a"]["polls"][-2].update(at_ns=e["received_ns"]),
            lambda e,m: e["agent_a"]["polls"][-2].update(at_ns=e["received_ns"]+1),
            lambda e,m: e["chat"].update(received_ns=e["received_ns"]+1),
            lambda e,m: e["chat"].update(reused=1),
            lambda e,m: e["chat"]["admission"].update(held=0),
            lambda e,m: e["agent_b"]["polls"].pop(107),
            lambda e,m: e["agent_b"].update(reused=0),
            lambda e,m: e["agent_b"]["ids"].pop(),
            lambda e,m: e["agent_b"]["callback_times_ns"].pop(),
            lambda e,m: e["agent_a"].update(resume_ns=None),
            lambda e,m: e["final"]["2"].update(cache_sha256="0"*64),
            lambda e,m: e.update(owner_denied=False),
            lambda e,m: m["boundaries"][0].update(pickup=42),
            lambda e,m: m["samples"][0].pop(),
            lambda e,m: m["samples"][0][1].update(at_ns=e["chat"]["last_ns"]),
            lambda e,m: m["samples"][0][1].update(start_ns=e["agent_a"]["polls"][1]["at_ns"]),
            lambda e,m: m["samples"][0][1].update(prior_peak_bytes=949 << 20),
            lambda e,m: m["samples"][1][0].update(tensor_bytes=2048*5120*2),
            lambda e,m: m["samples"][0][0].update(active_bytes=1),
            lambda e,m: m["samples"][0][0].update(peak_bytes=2 << 30),
            lambda e,m: m.update(polling="fine"),
        ):
            e, m, plan = fixture(1)
            change(e, m)
            with self.assertRaises(ValueError):
                replay(1, (e,m,plan))

    def test_gates_and_no_credit_for_service_or_sender(self):
        rows = [replay(i, fixture(i)) for i in range(16)]
        plan = fixture(0)[2]
        self.assertTrue(P.outcome(rows, plan)["advance"])
        self.assertFalse(P.outcome(rows[:-1], plan)["advance"])
        for field in M["MAXIMA"]:
            changed = deepcopy(rows)
            changed[1][field] += 1
            result = P.outcome(changed, plan)
            self.assertEqual(result["change_bytes"][field], 1)
            self.assertFalse(result["advance"])
        for bad in (dict(missed_polls=1), dict(swapouts=1), dict(on_time_service=False),
                    dict(first_ns=9*10**9), dict(hit_ns=9*10**9), dict(finish_ns=9*10**9)):
            changed = deepcopy(rows)
            changed[1].update(bad)
            self.assertFalse(P.outcome(changed, plan)["advance"])
        for k in ("private_ns", "overshoot_ns"):
            changed = deepcopy(rows)
            for row in changed:
                if row["arm"] == "fine":
                    row["queue_ns"] -= 8_000_000
                    row[k] += 8_000_000
                    row["claim_ns" if k == "private_ns" else "submit_ns"] -= 8_000_000
            result = P.outcome(changed, plan)
            self.assertEqual(result["new_opportunity_wins"], 0)
            self.assertFalse(result["advance"])
        changed = deepcopy(rows)
        changed[1]["submit_ns"] -= 1
        with self.assertRaises(ValueError):
            P.outcome(changed, plan)


if __name__ == "__main__":
    unittest.main()
