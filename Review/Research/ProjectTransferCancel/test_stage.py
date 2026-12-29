"""Read-only checks for the transfer probe, registered inputs and disabled path."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
K = runpy.run_path(str(HERE / "stage.py"))
G = K["G"]
BASE = None
STAGE = "047ac5770a5027acd051e332838e5ca8db5dfdb18c24d7d6acf9a7e0eca3c957"
PINS = {
    "stage.py": "1ab9610d0a60842b3ab2d720d0e377eb28a80c7d7dfba2038aced3d67d82dbe3",
    "Transfer.swift.in": "b2100868992926fd71fd4cd95b3b9bc37a97b73e476ee6b3536982d490b1312d",
}


def ordered(test, text, *steps):
    pos = [text.index(step) for step in steps]
    test.assertEqual(pos, sorted(pos))


class Portable(unittest.TestCase):
    def test_extension_inherits_the_private_type_access(self):
        template=(HERE/"Transfer.swift.in").read_text()
        self.assertIn("\nextension InteractiveRun {",template)
        self.assertNotIn("fileprivate extension InteractiveRun",template)

    def test_source_pins_and_controls(self):
        for name, expected in PINS.items():
            self.assertEqual(sha256((HERE / name).read_bytes()).hexdigest(), expected)
        controls = K["anchors"]()
        self.assertEqual([len(r["ids"]) for r in controls], [21, 28, 7])
        self.assertEqual([r["active_tokens"] for r in controls], [32724, 32731, 166])
        self.assertEqual(len({r["cache_sha256"] for r in controls}), 3)
        self.assertEqual(controls[2]["ids"][:4], [19, 21, 16, 23])
        for r in controls:
            self.assertEqual(r["ids"][-1], 151645)
            self.assertFalse({151643, 151645}.intersection(r["ids"][:-1]))

    def test_reject_bad_ancestry(self):
        for key, bad in (("PARENT", "0" * 64), ("NATIVE", "0" * 64),
                         ("REVISION", "1" * 40), ("CONTROLS", tuple(reversed(K["CONTROLS"])))):
            with self.subTest(key=key), patch.dict(K["anchors"].__globals__, {key: bad}):
                with self.assertRaises(ValueError):
                    K["anchors"]()

    def test_capacity_and_expected_delivery(self):
        # Independent of the live reader's admission. B pauses with its full
        # tail charged. Only the successful chat survives B's return.
        pitch = lambda n: ((n + 511) // 512) * 512
        public, private, chat = pitch(30660), pitch(32704 + 64 - 30660), pitch(160 + 64)
        per_row = 40 * 8 * 2 * (64 + 4 + 4)
        resident = (public + 2 * private) * per_row
        self.assertEqual(resident, 1651507200)
        self.assertEqual((public + 2 * private + chat) * per_row, 1675100160)
        self.assertLess(resident + pitch(2048 + 256) * per_row, 2560 << 20)
        refs = K["anchors"]()
        agents = sum(len(x["ids"]) for x in refs[:2])
        self.assertEqual([agents + k for k in [len(refs[2]["ids"]), 0, 4]], [56, 49, 53])
        self.assertEqual(K["commands"](), [
            ["transfer-cancel", "transfer-32704-00", "success", "64"],
            ["transfer-cancel", "transfer-32704-01", "cancel-gap", "64"],
            ["transfer-cancel", "transfer-32704-02", "cancel-four", "64"],
        ])


class Overlay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if BASE is None:
            raise unittest.SkipTest("pass --base to inspect the generated source")
        cls.original = G["inventory"](BASE)
        cls.files, cls.manifest = K["compose"](BASE)
        cls.inbox = cls.files[K["INBOX"]].decode()
        cls.host = cls.files[K["HOST"]].decode()
        cls.entry = cls.files[K["ENTRY"]].decode()
        cls.trial = cls.host.split("\nextension InteractiveRun {")[1]

    def test_inventory(self):
        self.assertEqual(sha256(K["encode"](self.manifest)).hexdigest(), STAGE)
        self.assertEqual(self.manifest["files"], G["hashes"](self.files))
        self.assertEqual(self.manifest["commands"], K["commands"]())
        changed = {p for p in self.files if self.files[p] != self.original.get(p)}
        self.assertEqual(changed, {"build.sh", K["ENTRY"], K["HOST"], K["INBOX"]})
        build = self.files["build.sh"].decode()
        self.assertIn('set -- "$xroot" transfercancel handoff', build)
        self.assertIn("-DOS_PROJECT_TRANSFER_CANCEL -DOS_PROJECT_COMBINED", build)
        self.assertIn("stale staged file", build)
        self.assertIn("unregistered source", build)

    def test_disabled_path(self):
        for name in ("HOST", "ENTRY", "INBOX"):
            src = self.files[K[name]].decode()
            # All new sections are flat guards. Reconstruct the old compile
            # path and compare every nonblank line, including its indentation.
            src = re.sub(r"(?ms)^        #if OS_PROJECT_TRANSFER_CANCEL$.*?"
                         r"^        #elseif OS_PROJECT_COMBINED$", "        #if OS_PROJECT_COMBINED", src)
            src = re.sub(r"(?ms)^#if OS_PROJECT_TRANSFER_CANCEL$.*?^#endif\n", "", src)
            clean = lambda s: [line for line in s.splitlines() if line.strip()]
            self.assertEqual(clean(src), clean(self.original[K[name]].decode()))

    def test_bounded_original_receipt(self):
        t = self.trial
        self.assertEqual(t.count("InteractiveProducer(sender,"), 1)
        self.assertNotIn("runDirect(", t)
        self.assertNotIn("take(wait: true)", t)
        self.assertNotIn("sleep(", t)
        ordered(self, t, "try agent(0)", "waitStart = now()", "producer.finished(by:",
                "producer.take(wait: false)", "let joined = now()", "joined <= deadline",
                "inbox.queuedBetweenAgents(original)", "let queued = now()",
                "if gap { try cancelOriginal(receipt) }", "try agent(1)",
                "inbox.resolve(receipt, after: last", "let final = try reader.auditLive")
        self.assertIn("waitStart + 5_000_000_000", t)
        self.assertIn("inbox.identify(receipt) === job", self.host)
        self.assertIn("cancelFourth && ordinal == 4 { try cancelOriginal(receipt) }", self.host)
        self.assertIn("case .refused(.cancelled):", t)
        self.assertIn("receipt.inbox === self, receipt.job === job", self.inbox)
        self.assertEqual(self.inbox.count("requests += 1"), 1)
        self.assertEqual(self.inbox.count("retries += 1"), 2)
        self.assertIn("requests == 1, retries == 0", self.inbox)
        self.assertIn("item.state == .queued, waiting == nil, child == nil", self.inbox)

    def test_evidence_and_guard_order(self):
        t = self.trial
        self.assertIn("let allowed = " + json.dumps(K["commands"]()), t)
        ordered(self, t, "allowed.contains(", "Fixture.load(", "CheckpointLease(",
                "verifyOwner(", "reader.connectLive(", "try trial.transfer(",
                "try emit(result)", "try acknowledge()", "try trial.terminal(", "try reader.forget(")
        self.assertIn("let originalReceipt", t)
        self.assertIn("(final[2] != nil) == success", t)
        self.assertIn("state.ids == Array(TransferReference.controls[2].ids.prefix(4))", t)
        self.assertIn("b.admissions[2] == nil, b.returns[2] == nil", t)
        self.assertIn("b.results[2] == nil, b.gates[2] == nil", t)
        self.assertIn("final[slot]?.1 == ref.cache", t)
        self.assertIn("pickup.layer == 1", t)
        for r in K["anchors"]():
            self.assertIn(r["cache_sha256"], self.host)
            self.assertIn(r["prompt_sha256"], self.host)
            self.assertIn("ids: " + str(r["ids"]), self.host)

    def test_changed_source_is_rejected(self):
        altered = dict(self.original)
        altered[K["INBOX"]] += b"// altered"
        with patch.dict(G, inventory=lambda root: altered):
            with self.assertRaises(ValueError):
                K["compose"](BASE)
        for src in ("", self.original[K["INBOX"]].decode() * 2):
            with self.assertRaises(ValueError):
                K["instrument"](src)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path)
    args, rest = parser.parse_known_args()
    BASE = args.base
    unittest.main(argv=[__file__, *rest])
