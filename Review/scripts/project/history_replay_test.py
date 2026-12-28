"""Offline regression tests. Mutations affect only in-memory copies of the records."""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import runpy
import unittest
import tempfile


api = runpy.run_path(str(Path(__file__).with_name("history_replay.py")))
row_bytes = 46080


def records(size, name):
    model, cases, tickets = api["witnesses"](args.fixtures, size)
    path = args.evidence/name
    registry = api["parse"]((path/"registry.json").read_bytes())
    phases = [path/p for p in registry["phases"]]
    groups, _, _ = api["load"](phases, model, pin=registry["reports"]["project"])
    return groups, cases, tickets


def synthetic_miss(groups, cases):
    # Construct missing and damaged *trial metadata* only. These rows do not
    # constitute a measured miss. A new mapping can be published after a miss.
    trials = []
    for i, spec in enumerate(api["SCHEDULE"]["miss"]):
        stem = f"8192-miss-{i:02}"
        mode, name = spec
        if i == 0:
            r = dict(groups["restart"][0][2][0])
        else:
            r = dict(groups["edits"][-1][2][-1] if i == 1 else groups["agents"][1][2][1])
            cap, n = cases[name]["authorized"], cases[name]["length"]
            r.update(reason="no compatible prefix" if i == 1 else "archive unavailable or rejected",
                     route="fallback", reused=0, processed=n, restored_tokens=0, prefix_used=cap,
                     shared_tokens=cap, shared_bytes=cap*row_bytes, private_bytes=(n+63-cap)*row_bytes,
                     current_private_bytes=(n+63-cap)*row_bytes, fingerprint_s=.1, restore_s=.1,
                     allocated_bytes=(5120+3584 if i == 1 else 8704)*row_bytes)
            if i == 1:
                r.update(archive_read_bytes=52)
        r.update(sequence=0, run=stem+"-0")
        trials.append((stem, spec, [r]))
    groups["miss"] = trials


class History(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.groups, cls.cases, cls.tickets = records(8192, "v4-8192")

    def evaluate(self, groups):
        return api["ledger"](groups, self.cases, self.tickets)

    def test_sealed(self):
        a, b = [api["sealed"](args.fixtures, args.evidence/k, pin) for k,pin in api["BUNDLES"].items()]
        self.assertEqual((a["matching_caches"], a["matched_ids"], a["scope_rejections"]), (35, 2240, 1))
        self.assertEqual([c["returned"] for c in a["cancellations"]], [0, 4])
        self.assertEqual((b["matching_caches"], b["matched_ids"], b["cancellations"]), (16, 1024, []))
        self.assertIn("miss", a["pending"])
        self.assertIn("isolation", b["pending"])
        self.assertEqual([r["required_mib"] for r in b["default_limit_exceeded_at_recorded_state"]],
                         [2992.5, 2992.5, 4432.5])
        with self.assertRaises(ValueError):
            api["sealed"](args.fixtures, args.evidence/"v6-32704", "0"*64)
        for name in ("v7", "v7par"):
            sidecar = args.evidence/(name+".registration.json")
            with self.assertRaisesRegex(ValueError, "binary_sha256"):
                api["registered"](args.fixtures, [args.evidence/"v4-8192"/"8192-controls"], sidecar)

    def test_token_derivation(self):
        for size, label, edits in ((8192, "v4-8192", [2048,4096,4096]), (32704, "v6-32704", [14308,16352,16352])):
            _, cases, _ = records(size, label)
            for c in cases.values():
                c.update(expected_reuse=1, common_tokens=0, width=1)
            seed = cases["baseline"]
            self.assertEqual([api["eligible"](seed, cases[k]) for k in api["EDITS"]], edits+[0])
            self.assertEqual(api["eligible"](seed, cases["foreign_scope"]), 0)
            self.assertEqual(api["eligible"](seed, seed), seed["project_tokens"])
            cases["agent_b"]["tokens"][100] += 1
            self.assertEqual(api["eligible"](seed, cases["agent_b"]), 0)

    def test_inconsistent_history(self):
        for phase, job, item, mutation in [
                ("cancel",0,4,dict(preserved=False)), ("cancel",0,7,dict(reused=6144)),
                ("cancel",0,7,dict(ids=[0,1,2,3])), ("cancel",0,8,dict(cache_sha256="2"*64)),
                ("cancel",0,9,dict(private_bytes=0)), ("agents",1,1,dict(private_bytes=194549760)),
                ("agents",2,2,dict(prior_case="baseline")), ("isolation",3,2,dict(wrong_scope_rejected=False)),
                ("isolation",3,2,dict(reused=6144, processed=2048)), ("isolation",3,3,dict(wrong_scope_rejected=True)),
                ("edits",4,1,dict(reused=4096, processed=4096)), ("edits",4,4,dict(reused=1645)),
                ("restart",0,0,dict(archive_write_bytes=8192*row_bytes)),
                ("restart",3,0,dict(restored_tokens=6144)), ("restart",3,0,dict(archive_read_bytes=188746092))]:
            data = deepcopy(self.groups)
            data[phase][job][2][item].update(mutation)
            with self.subTest(phase=phase, job=job, item=item), self.assertRaises(ValueError):
                self.evaluate(data)

    def test_foreign_digits_after_stop_even_when_fresh_agrees(self):
        data = deepcopy(self.groups)
        code = self.tickets["agent_b"]
        for jobs in data.values():
            for _, _, rows in jobs:
                for r in rows:
                    if r["case"] == "agent_a" and not r["cancelled"]:
                        r["ids"][-7:] = [*code[:3], 151645, *code[3:]]
        with self.assertRaisesRegex(ValueError, "foreign ticket"):
            self.evaluate(data)

    def test_absent_damaged_and_incompatible(self):
        data = deepcopy(self.groups)
        synthetic_miss(data, self.cases)
        out = self.evaluate(data)
        self.assertEqual([r["operation"] for r in out["decisions"] if r["route"] == "fallback"],
                         ["restored", "damaged", "absent"])
        for i, values in [(1, dict(archive_read_bytes=112)), (2, dict(reused=6144)), (3, dict(archive_read_bytes=0)),
                          (2, dict(route="restored")), (3, dict(reason="no compatible prefix"))]:
            trial = deepcopy(data)
            trial["miss"][i][2][0].update(values)
            with self.assertRaises(ValueError):
                self.evaluate(trial)
        del data["edits"]
        with self.assertRaisesRegex(ValueError, "missing same-input"):
            self.evaluate(data)


if __name__ == "__main__":
    p = ArgumentParser()
    opts = p.add_mutually_exclusive_group(required=True)
    opts.add_argument("--fixtures", type=Path)
    opts.add_argument("--tokenizer", type=Path)
    p.add_argument("--evidence", required=True, type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        if args.tokenizer:
            args.fixtures = Path(tmp)/"fixed"
            work = runpy.run_path(str(Path(__file__).with_name("workload.py")))
            work["materialize"](work["tokenizer"](args.tokenizer),args.fixtures)
        unittest.main(argv=[__file__])
