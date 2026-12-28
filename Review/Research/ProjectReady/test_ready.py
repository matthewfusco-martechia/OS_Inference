"""CPU tests. Supplying --repo and --tokenizer also replays the prepared IDs."""
from argparse import ArgumentParser
import json
from pathlib import Path
import runpy
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
r = runpy.run_path(str(HERE/"ready.py"))
p = runpy.run_path(str(HERE/"policy.py"))
MIB = 1 << 20
ARGS = None
CASES = p["cases"]()


class Accounting(unittest.TestCase):
    def test_policy_pin(self):
        raw = json.dumps(p["report"](), indent=2, sort_keys=True, allow_nan=False) + "\n"
        self.assertEqual(raw.encode(), (HERE/"policy.json").read_bytes())

    def test_both_lengths(self):
        for arm in ("bounded", "fifo"):
            small = p["simulate"](CASES[8192], arm)
            self.assertEqual((small["processed"], small["reused"], small["passes"]), (18625,6144,0))
            self.assertEqual([e["required"]/MIB for e in small["events"] if "required" in e],
                             [495,405,900,1012.5])
            self.assertEqual([e.get("name") for e in small["events"]],
                             ["baseline","chat_short","agent_b","agent_a",None])
            long = p["simulate"](CASES[32704], arm)
            events = long["events"]
            self.assertEqual(events[2]["action"], "defer")
            self.assertEqual(events[2]["held"], events[2]["after"])
            budget = [e["required"]/MIB for e in events if "required" in e]
            self.assertEqual(budget[:3], [1575,1485,3060])
            remainder = [(e["action"], e.get("name",e.get("scope"))) for e in events[3:]]
            if arm == "fifo":
                self.assertEqual(remainder, [("owner_release","all"), ("commit","agent_b"),
                                             ("owner_release","slot1"), ("commit","agent_a")])
                self.assertEqual(budget[3:], [1575,1575])
                self.assertEqual((long["processed"],long["reused"],long["passes"]), (98337,0,0))
            else:
                self.assertEqual(remainder, [("commit","agent_a"), ("owner_release","all"),
                                             ("commit","agent_b")])
                self.assertEqual(budget[3:], [1710,1575])
                self.assertEqual((long["processed"],long["reused"],long["passes"]), (67677,30660,1))

    def test_authorization_bounds(self):
        jobs = CASES[32704]
        seed, follow = jobs["baseline"], jobs["agent_a"]
        for changes, expected in (({},30660), ({"project":"visitor"},0), ({"length":32706},0),
                                  ({"project_tokens":30659},28616), ({"common_tokens":2043},0),
                                  ({"length":34748},30660)):
            self.assertEqual(p["overlap"](seed, dict(follow, **changes)), expected)
        self.assertEqual(p["overlap"](seed, jobs["chat_short"]), 0)
        for n in (False, 0, 131009):
            with self.assertRaises(ValueError):
                p["width"](n)

    def test_backfill_restrictions(self):
        allowed = dict(bounded=True,blocked=True,passes=0,ready=True,same_owner=True,
                       may_replace=True,reused=30660,required=2560*MIB)
        self.assertTrue(p["can_pass"](**allowed))
        for k,v in dict(bounded=False,blocked=False,passes=1,ready=False,same_owner=False,
                        may_replace=False,reused=0,required=2560*MIB+1).items():
            self.assertFalse(p["can_pass"](**dict(allowed, **{k:v})), k)

    def test_no_silent_slot_eviction(self):
        state = p["Ledger"](CASES[32704])
        self.assertTrue(state.attempt("baseline","create"))
        before = state.held()
        with self.assertRaises(ValueError):
            state.attempt("agent_a","match")
        with self.assertRaises(ValueError):
            state.release("slot1")
        self.assertFalse(state.attempt("agent_b","match"))
        self.assertEqual(before, state.held())
        state.release("all")
        with self.assertRaises(ValueError):
            state.attempt("agent_a","match")


class Prepared(unittest.TestCase):
    def test_generate_and_corrupt(self):
        if not ARGS or not ARGS.repo:
            self.skipTest("requires --repo and --tokenizer")
        w = r["library"](ARGS.repo)
        tok = w["tokenizer"](ARGS.tokenizer)
        _, originals = w["generate"](tok)
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            directory = Path(tmp)/"readback"
            result = r["materialize"](ARGS.repo, ARGS.tokenizer, directory)
            self.assertEqual(result, dict(cases=8,manifest_sha256=p["MANIFEST"]))
            self.assertEqual(p["report"](directory), p["report"]())
            for jobs in CASES.values():
                for name, job in jobs.items():
                    old = json.loads(originals[job["path"]])
                    new = json.loads((directory/job["path"]).read_bytes())
                    if name in ("agent_b","agent_a"):
                        plus = 64 if name == "agent_b" else 1
                        first = next(i for i,v in enumerate(old) if v != new[i])
                        self.assertGreater(first, job["project_tokens"])
                        self.assertEqual(old,new[:first]+new[first+plus:])
                    else:
                        self.assertEqual(old,new)
            with self.assertRaises(FileExistsError):
                r["materialize"](ARGS.repo, ARGS.tokenizer, directory)
            path = directory/"32704/agent_a.json"
            path.write_bytes(path.read_bytes()+b" ")
            with self.assertRaisesRegex(ValueError, "IDs changed"):
                p["report"](directory)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--repo", type=Path)
    cli.add_argument("--tokenizer", type=Path)
    ARGS = cli.parse_args()
    if bool(ARGS.repo) != bool(ARGS.tokenizer):
        cli.error("supply both --repo and --tokenizer for the fixture checks")
    suite = unittest.TestSuite()
    for cls in ([Accounting, Prepared] if ARGS.repo else [Accounting]):
        suite.addTests(unittest.defaultTestLoader.loadTestsFromTestCase(cls))
    raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
