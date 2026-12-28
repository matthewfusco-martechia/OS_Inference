"""Synthetic replay fixtures, independent of any device output."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest

ROOT = Path(__file__).parent
verify = runpy.run_path(str(ROOT / "check_dynamic.py"))["verify"]
previous = runpy.run_path(str(ROOT / "check_live_test.py"))
REFS = previous["REFS"]
REFS.append(dict(REFS[0], ids=REFS[0]["ids"][:28], active_tokens=8219, cache_sha256="a" * 64))


def example():
    prior = previous["example"]()
    rows, state, tick = [], {}, 100

    def now():
        nonlocal tick
        tick += 1
        return tick

    for i, (phase, slot, at, before, total) in enumerate([
        ("seed", 0, 4, 5, 64), ("first", 1, 1, 1, 64), ("reference", 0, 4, 28, 28),
        ("pending_stop", 0, 27, 28, 28), ("natural_resume", 0, 4, 5, 28),
        ("cancel_chat", 1, 4, 5, 64), ("cancel_paused", 0, 4, 5, 5),
        ("revoke_paused", 1, 4, 5, 5), ("revoke_chat", 1, 4, 5, 64),
        ("at_limit", 1, 63, 64, 64), ("prompt_ready", 0, 0, 0, 64),
    ]):
        actions, polls = [], []
        row = dict(schema=1, run="d", sequence=i, phase=phase, owner_denied=True, before=deepcopy(state),
                   clock_ns=now(), arrival_ordinal=at, requested_ordinal=None, requested_ns=None,
                   drained_ordinal=None, drained_ns=None, native_resume_ns=None, native_end_ns=None,
                   actions=actions, polls=polls, denied_slots={7: [1], 8: [2]}.get(i, []), peak_mlx_bytes=tick)

        def ticket(name, index, size, result):
            control = REFS[3] if size == 28 else REFS[index]
            return dict(slot=index, prompt_sha256=control["prompt_sha256"], ids=control["ids"][:size],
                        admission=prior[min(i, 2)][name]["admission"], limit=256 if index == 0 and i == 4 else 64,
                        token_times_ns=[], status=result, received_ns=now(), gate_ns=None,
                        reused=None, active_tokens=None, allocated_bytes=None, cache_sha256=None)

        def done(t):
            j = t["slot"]
            if t["status"] == "served":
                ref = REFS[3] if len(t["ids"]) == 28 else REFS[j]
                state[str(j)] = {k: ref[k] for k in ("active_tokens", "cache_sha256")}
                retained = (45 if j == 2 else 810) if i == 0 else 810 if i == 1 and j == 2 else 1035
                t.update(**state[str(j)], allocated_bytes=retained * 524288, reused=6144 if i and j != 2 else 0,
                         gate_ns=now(), end_ns=now())
            t["return_ns"] = now()

        def action(event, start):
            actions.append(dict(event=event, start_ns=start, end_ns=now(), external=True))

        a = ticket("agent", slot, total, {6: "cancelled", 7: "denied"}.get(i, "served"))
        a["begin_ns"] = now()
        for end in ([2048, 4096, 6144, 8191] if not i else [8191]):
            for layer in range(1, 40):
                polls.append(dict(rows=end, layer=layer, at_ns=now()))
        if i not in (2, 10):
            polls.append(dict(rows=8192, layer=40, at_ns=now()))
        a["token_times_ns"].extend(now() for _ in range(at))
        start = now()
        c = ticket("chat", 2, 4 if i in (5, 8) else 64, {5: "cancelled", 8: "denied"}.get(i, "served"))
        action("submit", start)
        action("full", now())
        if i not in (2, 10):
            row.update(requested_ordinal=at, requested_ns=now())
        a["token_times_ns"].extend(now() for _ in range(at, before))
        if i not in (2, 10):
            row.update(drained_ordinal=before, drained_ns=now())
        c["begin_ns"] = now()
        polls.append(dict(rows=8192, layer=40 if i == 10 else 0, at_ns=c["begin_ns"]))
        action("closed", now())
        c["token_times_ns"].extend(now() for _ in range(4))
        if 5 <= i <= 8:
            start = now()
            victim = a if i in (6, 7) else c
            victim["end_ns"] = now()
            action(phase, start)
        c["token_times_ns"].extend(now() for _ in c["ids"][4:])
        done(c)
        row["resume_ns"] = now()
        if before and total > before:
            row["native_resume_ns"] = now()
        a["token_times_ns"].extend(now() for _ in range(before, total))
        if i == 10:
            row.update(drained_ordinal=total, drained_ns=now())
        if i != 2:
            row["native_end_ns"] = now()
        done(a)
        row.update(agent=a, chat=c, end_ns=now(), audited_ns=now(), after=deepcopy(state))
        rows.append(row)
    return rows


class Replay(unittest.TestCase):
    def test_valid(self):
        result = verify(example(), REFS, "d")
        self.assertEqual(result["native_resumes"], 5)
        self.assertEqual(result["peak_required_kv_bytes"], 742.5 * 1024**2)

    def test_reject(self):
        for alter in (
            lambda r: r.pop(),
            lambda r: r[0]["agent"]["ids"].pop(4),
            lambda r: r[0]["agent"]["ids"].insert(5, r[0]["agent"]["ids"][4]),
            lambda r: r[0]["chat"]["admission"].update(paused=0),
            lambda r: r[0].update(drained_ordinal=4),
            lambda r: r[0].update(native_resume_ns=r[0]["chat"]["begin_ns"]),
            lambda r: r[0].update(drained_ns=r[0]["agent"]["token_times_ns"][3]),
            lambda r: r[1].update(drained_ordinal=2),
            lambda r: r[1]["actions"][0].update(external=False),
            lambda r: r[1]["agent"].update(reused=0),
            lambda r: r[2].update(native_resume_ns=r[2]["resume_ns"]),
            lambda r: r[3].update(native_resume_ns=r[3]["resume_ns"]),
            lambda r: r[3]["agent"].update(cache_sha256=REFS[0]["cache_sha256"]),
            lambda r: r[4]["agent"].update(limit=64),
            lambda r: r[4].update(requested_ns=r[4]["actions"][0]["start_ns"]),
            lambda r: r[5]["chat"].update(status="served"),
            lambda r: r[6]["after"].pop("0"),
            lambda r: r[6]["agent"]["token_times_ns"].append(1),
            lambda r: r[7].update(denied_slots=[]),
            lambda r: r[8]["chat"].update(gate_ns=r[8]["chat"]["end_ns"]),
            lambda r: r[9].update(native_resume_ns=r[9]["resume_ns"]),
            lambda r: r[10]["polls"][-1].update(layer=0),
            lambda r: r[10]["polls"][-2].update(rows=8192),
            lambda r: r[10].update(resume_ns=r[10]["agent"]["token_times_ns"][1]),
        ):
            with self.subTest(line=alter.__code__.co_firstlineno):
                rows = example()
                alter(rows)
                with self.assertRaises(ValueError):
                    verify(rows, REFS)


if __name__ == "__main__":
    unittest.main()
