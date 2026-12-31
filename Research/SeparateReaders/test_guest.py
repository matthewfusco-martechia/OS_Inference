from hashlib import sha256
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
api = runpy.run_path(str(HERE / "stage.py"))
root = HERE.parents[1] if HERE.parent.name == "Research" else Path.cwd()
raw = api["inputs"](root)
swift = api["stage"](raw).decode()
worker = swift.split("@main private struct PrefixWorker {", 1)[1]
serve = swift.split("private func serveWillow(", 1)[1].split("// Standalone synthetic worker", 1)[0]


def ordered(text, *anchors):
    cursor = 0
    for anchor in anchors:
        cursor = text.index(anchor, cursor) + len(anchor)


class Guest(unittest.TestCase):
    def test_identity(self):
        self.assertEqual(sha256(swift.encode()).hexdigest(),
                         "21fba7ff835dd366c7957661802685a6cfe81dfbbf5983e805a24586b500eb3b")
        self.assertEqual(api["stage"](raw), swift.encode())
        for name in raw:
            with self.subTest(name=name), self.assertRaises(ValueError):
                api["stage"]({**raw, name: raw[name]+b"\n"})
        with self.assertRaises(ValueError):
            api["stage"]({**raw, "extra": b""})

    def test_disabled_and_refused_before_reads(self):
        self.assertTrue(swift.startswith("#if !OS_WILLOW_PAIR"))
        ordered(worker, "[0, 1, 2, 3, 7].contains(slot)", "try PairPlan.admit(", "try send(",
                "Data(contentsOf:", "manifest.input(", "CheckpointLease(", "ProjectReader(")
        ordered(swift, "guard charge < (UInt64(12) << 30)", "throw ProjectAccessError.deferForMemory",
                "try PairPlan.admit(enabled)", "let auth = try CheckpointLease", "child = try await ProjectReader")
        self.assertIn("2 * pages + UInt64(donor + tail(auto) + protection)", swift)
        for slot in (0,1,2,3,7):
            b = api["budget"](slot)
            self.assertTrue(b["refused"])
            self.assertFalse(b["launch"])
            self.assertGreater(b["mapped"], 12*2**30)
            self.assertEqual(b["charged"], 17417994240 if slot in (0,3) else 17134878720)
            self.assertEqual(b["charged"]-b["mapped"], b["held"]+b["paused"]+b["protected"])
            self.assertLess(b["child"], b["protected"])
        for slot in (True, -1, 4, 5, 6, 8):
            with self.assertRaises(ValueError):
                api["budget"](slot)

    def test_owner_and_binding(self):
        ordered(swift, 'project: "willow", execution: profile', "auth.archiveBinding() == expected.binding",
                "auth.directory == parent.directory", "auth.shards == parent.shards",
                "scope: auth.scope, authorization: auth")
        ordered(swift, "private func verifyPairOwner(", "actual === auth", "owner == expected.scope",
                "auth.requireActive(owner: owner)", "auth.archiveBinding() == expected.binding",
                "osc_project_matches_source(handle.value", "auth.requireActive(owner: owner)")
        ordered(serve, "child.handle.value != handle.value", "child.cacheBudget == cacheBudget",
                "guest.child = nil", "guest.lease.revoke()", "MLX.Stream.gpu.synchronize()",
                'verifyPairOwner(parent, "orchard"', 'child.verifyPairOwner(guest.lease, "willow"',
                "parent.directory == guest.lease.directory", "parent.shards == guest.lease.shards")

    def test_no_ticket_before_admission(self):
        self.assertNotIn("ProjectChat(", worker)
        self.assertNotIn('"chat_short"', worker)
        self.assertEqual(swift.count('input(guest.root, 8192, "chat_short")'), 1)
        ordered(serve, "selected = now()", "paused == UInt64(PairPlan.tail(guest.auto))",
                "charged = paused + UInt64(held.allocated)", "child.enter(guest.lease.scope)",
                "try verifyBoth()", 'ticket[0].project == "willow"', "ticket[0].project_tokens == 0",
                "osc_project_admit_chat(child.handle.value, child.owner, guest.lease.scope",
                "child.admit(OSC_KV_CHAT", "paused: charged", "try verifyBoth()",
                "authorized = now()", "selected <= authorized", "guest.manifest.input(",
                "try verifyBoth()", "child.generateLocked(ids, scope: child.owner, agent: 2, shareable: 0",
                "reuse: false, audit: true", "serviceChat: nil", "paused: charged")
        self.assertNotIn("catch", serve)

    def test_lane_and_audits(self):
        ordered(swift, "func boundary(_ completed:", "if let guest = willow", "try checkpoint()",
                "try serveWillow(", "try checkpoint()", "return", "guard let chat = serviceChat(")
        ordered(swift, "func pairedB(", "try enter(owner)", "defer { lane.unlock() }",
                "serviceChat: nil, willow: guest", "guest.event != nil && guest.child == nil")
        ordered(serve, "child.lane.unlock()", "child.generateLocked(", "usage.sharedTokens == 0",
                "turn.event(child, child.owner, 2, false, 0)", "child.reset(scope: child.owner)",
                "try verifyBoth()", "child.branches.isEmpty", "guest.event = event")
        ordered(worker, "try await Willow(", "b = Turn(item, now())", "reader.pairedB(",
                "b.event(reader, scope, 1, auto, donor.sharedBytes)", "Witness(lease, seed).digest(reader)",
                "parent.allocatedBytes + PairPlan.protection")
        self.assertIn("u.cacheSHA256 == audit.cacheSHA256", swift)

    def test_mutable_backend(self):
        engine = raw["Sources/OscillaEngine/Engine.cpp"]
        metal = raw["Sources/OscillaEngine/Metal/MetalBackend.mm"]
        for marker in (b"m->projectDecoding = true", b"model->projectDecoding = false", b"PROT_READ, MAP_SHARED"):
            self.assertIn(marker, engine)
        for marker in (b"projectCache.push_back", b"projectCache.clear()", b"commands[s] = cb",
                       b"results.contents", b"defaults.prefix =", b"newBufferWithBytesNoCopy"):
            self.assertIn(marker, metal)


if __name__ == "__main__":
    unittest.main()
