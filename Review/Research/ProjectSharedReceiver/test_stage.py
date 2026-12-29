"""Portable checks on the five commands and, with --combined, generated sources."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy
import unittest


HERE = Path(__file__).resolve().parent
S = runpy.run_path(str(HERE / "stage.py"))
K = S["K"]
COMBINED = None
STAGE = "01db7d9cdaa3f29243a66cac0973d48a26e60f163683504e58665ab27892bc38"
SOURCE = "79abb2ffbbbfa0b838d33a3f2e2c0e6f420441fe3f1649ac88c5a826223fa1e3"
A, B, T = "agent_a", "agent_b", "chat_short"


def digest(raw):
    return sha256(raw).hexdigest()


class Portable(unittest.TestCase):
    def test_registered_commands(self):
        self.assertEqual(digest((HERE / "stage.py").read_bytes()), SOURCE)
        jobs = S["commands"]()
        self.assertEqual(len(jobs), 5)
        for i, cmd in enumerate(jobs):
            self.assertEqual(cmd[:3], ["combined", f"32704-receiver-{i:03d}", "natural"])
            if i < 3:
                self.assertEqual(cmd[3:], ["0", "0", "alone", (A, B, T)[i]])
            else:
                self.assertEqual(cmd[3:6], ["1", "1", "contract"])
                self.assertEqual(cmd[6:], [A, B, T] if i == 3 else [B, A, T])
        self.assertTrue(all(cmd not in K["commands"]() for cmd in jobs))

    def test_reversal_changes_roles_only(self):
        # Cross-check the two directions against the immutable parent's
        # admission geometry. No ID or hash is invented for a reversed run.
        path = HERE.parent / "ProjectSharedKeys" / "ledger.py"
        self.assertEqual(digest(path.read_bytes()),
                         "4c008603371b177cfb8a2edf1bbba84876895b9ab7d4706b01d3424fb16badcc")
        ledger = runpy.run_path(str(path))
        self.assertEqual(ledger["commands"](), K["commands"]())
        fresh = {r["case"]: r for i in (3, 4, 5) for r in ledger["plan"](i)["turns"]}
        q = ledger["plan"](8, [28, 28, 7])
        for i, cmd in enumerate(S["commands"]()[3:]):
            producer, receiver, chat = [fresh[name] for name in cmd[6:]]
            self.assertEqual([producer["slot"], receiver["slot"], chat["slot"]], [i, 1-i, 2])
            self.assertNotEqual(producer["prompt_sha256"], receiver["prompt_sha256"])
            self.assertEqual([producer["length"], receiver["length"], chat["length"]],
                             [32704, 32704, 160])
            for role, anchor in zip(q["turns"], [producer, receiver, chat]):
                self.assertEqual(role["length"], anchor["length"])
                self.assertEqual(role["admission"]["tail"] // 48640, 512 if anchor["slot"] == 2 else 2560)
        self.assertEqual(q["max_required_bytes"], 1805 << 20)
        self.assertEqual(q["retained_bytes"], 36352 * 48640)
        self.assertEqual(q["active_rows"], 2 * (32704 + 27) + 166 - 30660)


class Source(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if COMBINED is None:
            raise unittest.SkipTest("supply --combined for generated Swift checks")
        cls.original, cls.base = K["compose"](COMBINED)
        cls.files, cls.manifest = S["compose"](COMBINED)
        cls.contract = cls.files[S["CONTRACT"]].decode()
        cls.reader = cls.files[S["READER"]].decode()
        cls.plan = cls.files[S["PLAN"]].decode()
        cls.stop = cls.files[S["STOP"]].decode()

    def test_ancestry(self):
        m = self.manifest
        self.assertEqual(digest(S["encode"](m)), STAGE)
        self.assertEqual(digest(S["encode"](self.base)), m["parent_stage"])
        self.assertEqual(m["parent_stage"], "cfb7081532a8f1e58d3538c54882ceca9e38a020a9094b548236ae765a26c7b1")
        self.assertEqual(m["parent_commands"], [3, 4, 5, 8, 8])
        self.assertEqual(m["commands"], S["commands"]())
        self.assertEqual(m["files"], {k: digest(v) for k, v in self.files.items()})
        for key in ("execution", "revision", "cache", "source_plan", "source_sha256"):
            self.assertEqual(m[key], self.base[key])
        self.assertEqual(set(self.files), set(self.original))
        self.assertEqual({k for k in self.original if self.original[k] != self.files[k]},
                         {S[k] for k in ("PLAN", "CONTRACT", "READER", "STOP")})

    def test_cli_and_grant(self):
        host = self.contract
        allow = host.split("let allowed: [[String]] = ", 1)[1].split("    guard args.count", 1)[0]
        self.assertEqual(json.loads(allow), S["commands"]())
        self.assertLess(host.index("allowed.contains("), host.index("try CheckpointLease("))
        self.assertIn("guard n == 32704, !forced", self.plan)
        self.assertIn('guard share, priority, trigger == "contract", Self.pair(names)', self.plan)
        self.assertIn("cases.map({ $0.slot }) == [producer, 1 - producer, 2]", host)
        self.assertIn("try verifyOwner(reader, lease: lease, foreign: foreign.scope, chat: standard[2])", host)
        self.assertIn("try withExtendedLifetime(trial) { try acknowledge() }", host)
        # Registered input loading, including private suffix and project ACL,
        # and all-slot SHA comparisons are byte-identical to the parent.
        parent = self.original[S["STOP"]].decode()
        self.assertEqual(self.stop.split("struct Reservation")[0], parent.split("struct Reservation")[0])
        self.assertEqual(self.stop.split("func audit(")[1], parent.split("func audit(")[1])
        self.assertIn("a.prefix(cap) == b.prefix(cap), a.dropFirst(cap) != b.dropFirst(cap)", self.stop)

    def test_interrupt_and_receipt(self):
        self.assertIn("CombinedOffer(producer: a.fixture.slot, ordinal: plan.ordinal", self.contract)
        self.assertIn("agent: job.producer, shareable: share ? cap : 0", self.reader)
        self.assertIn("guard agent == job.producer, paused == 0, reserved > 0", self.reader)
        self.assertIn("owner.utf8.elementsEqual(chat.scope.utf8), chat.audit, chat.limit == 64", self.reader)
        self.assertIn("chat.prompt.count == 160,", self.reader)
        self.assertIn("let create = share && prefix == 0", self.stop)
        self.assertIn("reuse && plan.budget.candidate_bytes == 0 ? fixture.cap : 0", self.stop)
        self.assertIn("arrivalMS = 250", self.plan)
        parent = self.original[S["CONTRACT"]].decode()
        for marker, end in (("let dispatch = now()", "    // An explicit test-owner"),
                            ("func report(_ emit:", "func combinedContract(")):
            self.assertEqual(self.contract.split(marker)[1].split(end)[0], parent.split(marker)[1].split(end)[0])

    def test_cancellation_and_revocation(self):
        body = self.contract.split("private func cancelReceiver(")[1].split("func execute()")[0]
        self.assertIn("committed[b.fixture.slot] == nil", body)
        self.assertIn("committed[turns[0].fixture.slot] != nil, committed[2] != nil", body)
        self.assertEqual(body.count("reader.generate(b.fixture.prompt, scope: scope, agent: b.fixture.slot"), 2)
        self.assertEqual(body.count("try audit(reader, lease: lease, committed: committed)"), 2)
        self.assertIn("cancelled: { ids.count >= 4 }", body)
        self.assertIn("b.ids.starts(with: first)", body)
        self.assertIn("reader.auditBranch(scope: scope, agent: turns[0].fixture.slot)", body)
        self.assertIn("!lease.active, delivered == 0, calls == 3, removals == 1", body)
        sequence = self.contract.split("let b = turns[1], chat = turns[2]")[1]
        actions = ["try first(a, chat: chat)", "try commit(a)", "try cancelReceiver(b)",
                   "try b.run(reader, scope)", "try commit(b)", "let final = try audit(",
                   "try revoke(turns[1])", "try emit(row)"]
        self.assertEqual([sequence.index(x) for x in actions], sorted(sequence.index(x) for x in actions))

    def test_input_drift_fails_closed(self):
        for name, func in (("STOP", "_stop"), ("READER", "_reader"),
                           ("PLAN", "_plan"), ("CONTRACT", "_contract")):
            text = self.original[S[name]].decode()
            for bad in ("", text + text):
                with self.assertRaises(ValueError):
                    S[func](bad)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--combined", type=Path)
    args, rest = parser.parse_known_args()
    COMBINED = args.combined
    unittest.main(argv=[__file__, *rest])
