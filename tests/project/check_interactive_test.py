"""Invented clocks, histories and digests. No model or saved requests."""
from pathlib import Path
import runpy
import unittest

verify = runpy.run_path(str(Path(__file__).with_name("check_interactive.py")))["verify"]


def example(n, route, phase, trigger="deadline"):
    size, width, cap, public = (128, 2048, 6144, 540) if n == 8192 else (160, 2044, 30660, 2700)
    lengths = [28 if n == 8192 else 21, 28, 7]
    refs = [dict(ids=[100 + j] * (lengths[j] - 1) + [151645], active_tokens=prompt + lengths[j] - 1,
                 prompt_sha256=str(j) * 64, cache_sha256=str(j + 3) * 64)
            for j, prompt in enumerate([n, n, size])]
    tick = 1000

    def now():
        nonlocal tick
        tick += 100
        return tick

    alone = route == "alone"
    deferred = route in ("before_b", "after_b")
    mode = "alone" if alone else "deadline" if trigger == "deadline" else "decode"
    value = {"missed": 64, "token": 4}.get(trigger, 0)
    row = dict(schema=1, run="p", n=n, width=width, mode=mode, value=value, owner_denied=True,
               clock_ns=now(), opened_ns=None, signal_ns=None, due_ns=None, trigger=trigger,
               disposition="direct" if alone else "deferred" if deferred else "served",
               route=route, final={}, peak_mlx_bytes=10000, agent_a=None, agent_b=None)
    queues = [now(), now()]
    unit = 524288

    def submit():
        row.update(submit_ns=now(), received_ns=now())
        if deferred:
            row["outcome_ns"] = now()
        row["reply_ns"] = now()

    def job(slot):
        j = dict(refs[slot], slot=slot, status="served", limit=64, reused=cap if slot == 1 else 0,
                 enqueued_ns=row["submit_ns"] if slot == 2 else queues[slot],
                 received_ns=row["received_ns"] if slot == 2 and not deferred else now(),
                 begin_ns=now(), token_times_ns=[], callback_times_ns=[])
        # Retained and paused reservations in half-MiB units.
        seen = route in ("agent_a", "before_b")
        if slot == 0:
            held = paused = 0
            retained = public + 225 + (45 if route == "agent_a" else 0)
        elif slot == 1:
            held, paused = public + 225 + (45 if seen else 0), 0
            retained = public + 450 + (0 if route == "after_b" else 45)
        else:
            held, paused = {"alone": (0, 0), "agent_a": (public + 225, public + 225),
                            "before_b": (public + 225, 0), "agent_b": (public + 450, 225),
                            "after_b": (public + 450, 0)}[route]
            retained = held - paused + 45
        extra = [public + 225, 225, 45][slot]
        budget = dict(held=held, paused=paused, extra=extra, tail=45 if slot == 2 else 225, limit=5120,
                      reserve=225, peak=held + extra, candidate=0 if slot else public, chunk=0 if slot else 180,
                      required=held + extra + (0 if slot == 2 else 225))
        j["admission"] = {k: v * unit for k, v in budget.items()}
        j["admission"].update(accepted=1, shared_rows=cap if slot < 2 else 0, page=16384)
        j["allocated_bytes"] = retained * unit
        return j

    def deliver(j):
        j["token_times_ns"].append(now())
        j["callback_times_ns"].append(now())

    def finish(j):
        j.update(first_ns=j["token_times_ns"][0], first_callback_ns=j["callback_times_ns"][0],
                 visible_ns=j["callback_times_ns"][1], last_ns=j["token_times_ns"][-1],
                 gate_ns=now(), end_ns=now(), return_ns=now())
        row["final"][str(j["slot"])] = {k: j[k] for k in ("active_tokens", "cache_sha256")}

    def chat(pickup=None):
        c = job(2)
        if pickup:
            c["begin_ns"] = pickup
        for _ in c["ids"]:
            deliver(c)
        finish(c)
        if not deferred:
            row["outcome_ns"] = c["end_ns"]
        row["chat"] = c

    def agent(slot, name):
        j = job(slot)
        j.update(opened_ns=now(), polls=[], requested_ordinal=None, requested_ns=None, resume_ns=None,
                 native_resume_ns=None)
        if not slot:
            row["opened_ns"] = j["opened_ns"]
            if mode == "deadline":
                row.update(signal_ns=now(), due_ns=j["opened_ns"])
        host = name == route
        early = host and phase in ("prefill", "prompt_ready")
        k = 5 if host and phase == "decode" else lengths[slot]
        for base in range(cap if slot else 0, n - 1, width):
            for layer in range(1, 40):
                j["polls"].append(dict(at_ns=now(), layer=layer, rows=min(n - 1, base + width)))
        j["polls"].append(dict(at_ns=now(), layer=40, rows=n))
        if early:
            if phase == "prefill":
                j["polls"] = j["polls"][:3]
            submit()
            j["polls"][-1]["at_ns"] = now()
            chat(j["polls"][-1]["at_ns"])
            j["resume_ns"] = now()
        for ordinal in range(1, k + 1):
            deliver(j)
            if not slot and trigger == "token" and ordinal == value:
                row["signal_ns"] = now()
            if host and phase == "decode" and ordinal == 4:
                submit()
                j.update(requested_ordinal=4, requested_ns=now())
        j.update(drained_ns=now(), drained_ordinal=k)
        if not early:
            if host and phase == "terminal":
                submit()
            j["polls"].append(dict(at_ns=now(), layer=0, rows=n))
            if host:
                chat(j["polls"][-1]["at_ns"])
                j["resume_ns"] = now()
        if k < lengths[slot]:
            j["native_resume_ns"] = now()
            for _ in range(lengths[slot] - k):
                deliver(j)
        j["native_end_ns"] = now()
        finish(j)
        if not slot and trigger == "missed":
            row["signal_ns"] = now()
        row[name] = j

    if alone:
        submit()
        chat()
    else:
        agent(0, "agent_a")
        if route == "before_b":
            submit()
            chat()
        agent(1, "agent_b")
        if route == "after_b":
            submit()
            chat()
    row.update(end_ns=now(), audited_ns=now())
    return row, refs


class InteractiveReplay(unittest.TestCase):
    def test_all_routes(self):
        for n in (8192, 32704):
            for route, phase, trigger in [
                ("alone", "alone", "direct"), ("agent_a", "prefill", "deadline"),
                ("agent_a", "prompt_ready", "deadline"), ("agent_a", "decode", "token"),
                ("agent_a", "terminal", "token"), ("agent_b", "prefill", "missed"),
                ("agent_b", "decode", "deadline"), ("agent_b", "terminal", "deadline"),
                ("before_b", "deferred", "deadline"), ("after_b", "deferred", "missed"),
            ]:
                with self.subTest(n=n, route=route, phase=phase):
                    row, refs = example(n, route, phase, trigger)
                    result = verify(row, refs, "p")
                    self.assertEqual(result["phase"], phase)
                    self.assertEqual(result["prior_32k_a_miss"], n == 32704 and route != "alone")

    def test_bad(self):
        for alter in (
            lambda r: r.update(owner_denied=False),
            lambda r: r["agent_a"]["ids"].pop(),
            lambda r: r["agent_b"].update(reused=0),
            lambda r: r["chat"].update(reused=100),
            lambda r: r["chat"]["admission"].update(paused=0),
            lambda r: r["agent_b"].update(enqueued_ns=r["end_ns"]),
            lambda r: r["agent_a"].update(drained_ordinal=4),
            lambda r: r["agent_a"].update(native_resume_ns=r["chat"]["begin_ns"]),
            lambda r: r["agent_a"].update(first_callback_ns=0),
            lambda r: r["agent_a"]["polls"].pop(39),
            lambda r: r["agent_a"].update(requested_ns=r["submit_ns"]),
            lambda r: r.update(trigger="missed"),
            lambda r: r.update(signal_ns=r["clock_ns"]),
            lambda r: r.update(value=4.0),
            lambda r: r.update(outcome_ns=r["received_ns"]),
            lambda r: r.update(route="agent_b"),
            lambda r: r.update(disposition="deferred"),
            lambda r: r["final"].pop("0"),
            lambda r: r["final"]["2"].update(cache_sha256="a" * 64),
        ):
            with self.subTest(line=alter.__code__.co_firstlineno):
                row, refs = example(32704, "agent_a", "decode", "token")
                alter(row)
                with self.assertRaises(ValueError):
                    verify(row, refs, "p")

    def test_forged_late(self):
        row, refs = example(8192, "after_b", "deferred")
        row.update(received_ns=row["agent_a"]["first_ns"], submit_ns=row["agent_a"]["begin_ns"] + 1000)
        row["chat"]["enqueued_ns"] = row["submit_ns"]
        with self.assertRaises(ValueError):
            verify(row, refs, "p")
        row, refs = example(8192, "agent_a", "prefill")
        row.update(due_ns=row["submit_ns"] + 1000)
        with self.assertRaises(ValueError):
            verify(row, refs, "p")


if __name__ == "__main__":
    unittest.main()
