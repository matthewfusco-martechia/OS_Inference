"""Model-free test vectors for the live replay checker. No captured IDs."""
from copy import deepcopy
from pathlib import Path
import runpy
import unittest


verify = runpy.run_path(str(Path(__file__).with_name("check_live.py")))["verify"]
REFS = [dict(ids=list(range(10 * j, 64 + 10 * j)), prompt_sha256=str(j) * 64,
             active_tokens=n + 63, cache_sha256=str(j + 3) * 64)
        for j, n in enumerate((8192, 8192, 128))]


def example():
    # An independent scheduler trace with synthetic IDs, timestamps and KV
    # plans expressed in half MiB. A cancellation returns before drain.
    rows, final = [], {}
    for i, (phase, agent, chat, event) in enumerate([
        ("seed", "served", "served", None),
        ("cancel_foreground", "served", "cancelled", "cancel_chat"),
        ("consumer_error", "served", "failed", None),
        ("cancel_paused", "cancelled", "served", "cancel_agent"),
        ("revoke_background", "denied", "served", "revoke_agent"),
        ("revoke_before_publish", "denied", "served", "revoke_at_gate"),
        ("revoke_foreground", "served", "denied", "revoke_chat"),
        ("retry", "served", "served", None),
        ("close", "denied", "denied", "close"),
    ]):
        before = deepcopy(final)
        t = 1000 + 1000 * i
        late = i == 7
        at = 120 if late else 16
        polls = [dict(rows=2048 if i == 0 else 8191, layer=j + 1, at_ns=t + 5 + j)
                 for j in range(39 if late else 2)]
        if late:
            polls.append(dict(rows=8192, layer=0, at_ns=t + at))
        else:
            polls[-1]["at_ns"] = t + at
        submit = 49 if late else 6
        actions = []

        def action(name, start):
            actions.append(dict(event=name, external=True, start_ns=t + start, end_ns=t + start + 2))

        action("submit", submit)
        action("full", submit + 3)
        action("closed", at + 1)
        if event:
            action(event, {4: 104, 5: 173}.get(i, 24))
        unit = 1 << 19

        def job(j, status):
            child = j == 2
            ref = REFS[j]
            committed = status == "served"
            count = 64 if committed else (4 if child or i == 4 else 8 if i == 5 else 0)
            if child:
                offsets = [at + 4 + k + (4 if k >= 4 else 0) for k in range(count)]
                received, begin, gate, end, drain = submit + 1, at, at + 73, at + 74, at + 75
                if not committed:
                    end = 25
            else:
                offsets = [(45 + k + (10 if k >= 4 else 0)) if late else 100 + k for k in range(count)]
                received, begin, gate, end, drain = 1, 2, 202 if late else 172, 205 if late else 175, 210
                if not committed:
                    end = {3: 25, 4: 105, 5: 174, 8: 25}[i]
            held = [0, 810][i] if i < 2 else 1035
            outer = 765 if i == 0 else 225
            paused = outer if child else 0
            extra = 45 if child else outer
            peak = held + paused + extra
            seed = i == 0 and not child
            budget = dict(held=held + paused, paused=paused, extra=extra, peak=peak,
                          limit=5120, reserve=225, candidate=540 if seed else 0,
                          chunk=180 if seed else 0, tail=45 if child else 225,
                          required=peak if child else peak + 225)
            budget = {k: v * unit for k, v in budget.items()}
            budget.update(page=16384, accepted=1, shared_rows=0 if child else 6144)
            result = dict(slot=j, status=status, ids=ref["ids"][:count], prompt_sha256=ref["prompt_sha256"],
                          limit=8 if i == 5 and not child else 64,
                          received_ns=t + received, begin_ns=t + begin, end_ns=t + end, return_ns=t + drain,
                          gate_ns=t + gate if committed or i == 5 else None,
                          token_times_ns=[t + o for o in offsets], admission=budget, reused=None,
                          active_tokens=None, allocated_bytes=None, cache_sha256=None)
            if committed:
                final[str(j)] = {k: ref[k] for k in ("cache_sha256", "active_tokens")}
                allocated = (45 if child else 810) if i == 0 else 1035
                result.update(**final[str(j)], allocated_bytes=unit * allocated,
                              reused=0 if child or i == 0 else 6144)
            return result

        a, c = job(i % 2, agent), job(2, chat)
        rows.append(dict(schema=1, run="smoke", phase=phase, sequence=i, owner_denied=True,
                         clock_ns=t, end_ns=t + 215, audited_ns=t + 220, resume_ns=t + at + 76,
                         before=before, after=deepcopy(final), agent=a, chat=c,
                         actions=actions, polls=polls, callback_failure_ns=t + 24 if i == 2 else None,
                         denied_slots={4: [0], 5: [1], 6: [2], 8: [0, 1, 2]}.get(i, []),
                         peak_mlx_bytes=t))
    return rows


class LiveReplay(unittest.TestCase):
    def test_valid(self):
        r = verify(example(), REFS, "smoke")
        self.assertEqual((r["attempted_jobs"], r["committed_slots"]), (18, 3))
        self.assertEqual(r["peak_required_kv_bytes"], 742.5 * 1024**2)

    def test_negative(self):
        for alter in (
            lambda r: r.pop(),
            lambda r: r[0].update(owner_denied=False),
            lambda r: r[0]["actions"][1].update(external=False),
            lambda r: r[0]["polls"][1].update(layer=3),
            lambda r: r[0]["chat"]["admission"].update(paused=0),
            lambda r: r[1]["chat"].update(status="served"),
            lambda r: r[1]["chat"]["ids"].append(88),
            lambda r: r[1]["agent"].update(cache_sha256="a" * 64),
            lambda r: r[2].update(callback_failure_ns=None),
            lambda r: r[2]["agent"]["admission"].update(accepted=True),
            lambda r: r[3]["after"].pop("1"),
            lambda r: r[3]["chat"]["token_times_ns"].__setitem__(4, r[3]["chat"]["token_times_ns"][3]),
            lambda r: r[4].update(denied_slots=[]),
            lambda r: r[5]["agent"].update(gate_ns=None),
            lambda r: r[5]["actions"][-1].update(start_ns=r[5]["agent"]["gate_ns"] - 1),
            lambda r: r[6]["before"].pop("2"),
            lambda r: r[7]["polls"].pop(-2),
            lambda r: r[7]["agent"]["token_times_ns"].__setitem__(-1, r[7]["chat"]["begin_ns"] + 1),
            lambda r: r[8]["chat"].update(return_ns=r[8]["end_ns"] + 1),
        ):
            with self.subTest(line=alter.__code__.co_firstlineno):
                rows = example()
                alter(rows)
                with self.assertRaises(ValueError):
                    verify(rows, REFS)


if __name__ == "__main__":
    unittest.main()
