"""Offline source-only checks. Never supply real payloads, a binary or a tokenizer."""
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch

A = runpy.run_path(str(Path(__file__).with_name("assembly.py")))
C, M, CLI = A["C"], A["M"], A["CLI"]
EVIDENCE = M["EXAMPLE"]


def positions():
    rows = []
    for index, (name, mode) in enumerate(C["X"]["SCHEDULE"]):
        end = dict(stop_index=27, stop_id=151645)
        rows.append(dict(index=index, name=name, mode=mode, failures=[], state=end,
                         answer=dict(end, exact=(mode == "fit"))))
    return dict(cases=rows)


def fragments():
    files = {str(i): b"inert" for i in range(7)}
    files[CLI] = M["GUARD"] + b', env["OS_FIT_TRANSFER"]\n'
    for name, old, _ in M["O"]["_changes"]():
        if name == CLI and "standardOutput" in old:
            files[name] += b"        json.append(10)\n"
        files[name] = files.get(name, b"") + old.encode() + b"\n"
    return files


class Derivation(unittest.TestCase):
    def test_fragment_order_and_rollback(self):
        original = fragments()
        staged = M["_finish"](original, M["O"]["_apply"](original), EVIDENCE)
        joined = A["_splice"](staged, EVIDENCE)
        self.assertEqual(M["undo"](A["undo"](joined), EVIDENCE), original)
        self.assertEqual([k for k in joined if joined[k] != staged[k]], [CLI])
        raw = joined[CLI]
        for term in (b"let synthetic", b"fixtureOnly()", b"@main\nenum Fixture",
                     b"wire.send(STDOUT_FILENO"):
            self.assertNotIn(term, raw)
        for marker in (M["gate"](EVIDENCE), b"json.append(10)", M["HOLD"],
                       b"try transportDisabled()", b"FITPRE01", b"try frame(pin)",
                       b"BeforeOutput().check(frameBytes", b"wire.send(3, $0)",
                       b"Darwin.close(4)", b"try retainPrivateEnd(endWords, stdout: json)", A["write"]):
            self.assertEqual(raw.count(marker), 1, marker)
            raw = raw.split(marker)[1]

    def test_fragments_never_qualify(self):
        with self.assertRaises(ValueError):
            A["derive"](fragments(), EVIDENCE)

    def test_stale_or_missing_guards(self):
        src = fragments()
        staged = M["_finish"](src, M["O"]["_apply"](src), EVIDENCE)
        with self.assertRaises(ValueError):
            A["_splice"](staged, "a"*64)
        for part in (M["GUARD"], M["HOLD"], A["write"], b"json.append(10)"):
            bad = staged.copy()
            bad[CLI] = bad[CLI].replace(part, b"")
            with self.assertRaises(ValueError):
                A["_splice"](bad, EVIDENCE)

    def test_observer_pair_is_private(self):
        original = C["N"]["compose_after_replay"]
        stale = dict(C, N=dict(C["N"], compose_after_replay=A["compose_after_replay"]))
        self.assertIs(stale["open_chain"].__globals__["N"]["compose_after_replay"], original)
        view = A["linked"]()
        self.assertIs(view["N"], view["open_chain"].__globals__["N"])
        self.assertIs(view["N"]["compose_after_replay"], A["compose_after_replay"])
        self.assertIs(view["open_chain"].__code__, C["open_chain"].__code__)
        self.assertIs(view["_Chain"], C["_Chain"])
        self.assertIs(C["N"]["compose_after_replay"], original)

    def test_every_position_checked(self):
        doc = positions()
        A["compatible"](doc)
        for case in doc["cases"]:
            for bad in (dict(stop_index=0), dict(stop_index=None), dict(stop_index=64),
                        dict(stop_id=151643), dict(stop_index=True)):
                with patch.dict(case["state"], bad), patch.dict(case["answer"], bad):
                    with self.assertRaises(ValueError):
                        A["compatible"](doc)
            with patch.dict(case["answer"], stop_index=28):
                with self.assertRaises(ValueError):
                    A["compatible"](doc)

    def test_invalid_or_missing_control(self):
        doc = positions()
        for change in (dict(failures=["control"]), dict(mode="fit"), dict(index=False)):
            with patch.dict(doc["cases"][0], change), self.assertRaises(ValueError):
                A["compatible"](doc)
        doc["cases"].pop()
        with self.assertRaises(ValueError):
            A["compatible"](doc)

    def test_both_consumers_reject_a_partial_replay(self):
        # Use the original fixed-phase gate with an empty public-shaped summary.
        x = C["X"]
        doc = dict(x["NO_CREDIT"], cases=[], complete=False, pending=list(range(21)),
                   plan="d"*64, evidence=EVIDENCE, first_failure=None, spent=0,
                   full_panel_if_complete=None, sentinel_denominator=0, verdict="review_only",
                   previous_32k=None, prior_8k=None, parent_fit_questions=0, parent_exit_misses=[],
                   new_questions_attempted=0, retained_questions=0, retained_fields=0)
        view = A["linked"]()
        args = (None, None, None, None, doc["plan"], EVIDENCE)
        with patch.dict(C["V"], verify=lambda *a: None,
                        compose=lambda *a: self.fail("partial fixed set reached composition")), \
             patch.dict(x, replay=lambda *a, **k: doc):
            with self.assertRaisesRegex(ValueError, "forced phase incomplete"):
                view["N"]["compose_after_replay"](*args)
            with self.assertRaisesRegex(ValueError, "forced phase incomplete"):
                view["open_chain"](*args, None, "c"*64, "e"*64)


if __name__ == "__main__":
    unittest.main()
