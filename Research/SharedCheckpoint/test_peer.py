"""Source-only tests. No compiler, C API, checkpoint or dispatch."""
from hashlib import sha256
from pathlib import Path
import runpy
import unittest

HERE = Path(__file__).resolve().parent
root = HERE.parents[1]
api = runpy.run_path(str(HERE/"stage.py"))
raw = api["inputs"](root)
generated = api["stage"](raw)
prompt = generated["PromptReader.swift"].decode()
swift = generated["ProjectReader.swift"].decode()
service = swift.split("private func serveWillow(", 1)[1].split("// Standalone synthetic worker", 1)[0]
worker = swift.split("@main private struct PrefixWorker", 1)[1].split("final class CheckpointPeerPermit", 1)[0]


def ordered(text, *anchors):
    pos = 0
    for anchor in anchors:
        pos = text.index(anchor, pos) + len(anchor)


class Peer(unittest.TestCase):
    def test_inventory(self):
        self.assertEqual({name: sha256(data).hexdigest() for name, data in generated.items()}, {
            "PromptReader.swift": "f738c4541ef9e78a4dba8d19876746b4e1e3c409d799bf40bf9986de794b8076",
            "ProjectReader.swift": "a7aba2b279de2030a548db55838304d2f15325248bc39c5dd11975f2bdae00b2"})
        self.assertEqual(api["stage"](raw), generated)
        for name in raw:
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    api["stage"]({**raw, name: raw[name]+b"\n"})
                with self.assertRaises(ValueError):
                    api["stage"]({k:v for k,v in raw.items() if k != name})
        with self.assertRaises(ValueError):
            api["stage"]({**raw, "extra": b""})

    def test_disabled(self):
        self.assertTrue(swift.startswith("#if !OS_PROJECT_PROBE || !OS_SHARED_CHECKPOINT"))
        self.assertEqual(swift.count("@main"), 1)
        self.assertEqual(prompt.count("func activeDigest("), 1)
        self.assertNotIn("OS_WILLOW_PAIR", swift)
        ordered(worker, '"OS_CORE_QUEUE","OS_LOCAL_M5_QUEUE","OS_REQUIRE_POWER"',
                'try send(["ready":slot], ack: 71)', '== fixturePin', 'try manifest.checkPair()',
                'CheckpointLease(', 'agentAccess = try accessRecord(', 'manifest.input(',
                'reader = try await ProjectReader(',
                'let guest = try await Willow(', 'let b = Turn(', 'try reader.pairedB(',
                'try b.event(', 'Witness(lease, seed).digest(reader)', 'try lease.validate()',
                'try watermarks()', 'try send(result, ack: 65)')
        ordered(swift, 'extension Registry', '("agent_b", "orchard", "agent_b", 8192, 6144)',
                '("chat_short", "willow", "chat", 128, 0)', 'entries.count == 1',
                'entries[0].project == scope', 'entries[0].session == session',
                'entries[0].path ==', 'entries[0].length == length', 'entries[0].project_tokens == grant')

    def test_permit_and_owners(self):
        self.assertEqual(swift.count("CheckpointPeerPermit(handle)"), 1)
        ordered(swift, 'final class CheckpointPeerPermit', 'fileprivate init(', 'func consume()',
                'guard let native = parent', 'parent = nil', 'return native')
        ordered(swift, 'private func verifyLeases(', 'try verifyPairOwner(parent, "orchard", pin)',
                'project: "willow"', 'hex(pin) == modelPin', 'parent !== auth',
                'auth.scope == expected.scope', 'auth.scope != owner', 'auth.directory == parent.directory',
                'auth.shards == parent.shards', 'branches.isEmpty', 'held.owner === handle',
                'auth.requireActive(owner: expected.scope)', 'auth.archiveBinding() == expected.binding',
                'parent.requireActive(owner: owner)')
        ordered(swift, 'private func preparedPeer(', 'try enter(owner)', 'defer { lane.unlock() }',
                'MLX.Stream.gpu.synchronize()', 'try verifyLeases(', 'NativeHandle(peer:',
                'osc_prepare_project(peer.value)', 'try verifyLeases(', 'return peer')
        ordered(prompt, 'init(peer permit: CheckpointPeerPermit)', 'permit.consume()',
                'osc_project_peer(parent.value, KernelSource.all)', 'peer != parent.value',
                'config = osc_config(peer)', 'deinit { osc_close(value) }')
        self.assertEqual(prompt.count("osc_open("), 1)
        self.assertNotIn("osc_open(", swift)

    def test_separate_setup(self):
        ordered(swift, 'fileprivate init(peerOf', 'host.preparedPeer(', 'self.owner = willow.scope',
                'self.authorization = willow', 'self.handle = native', 'willow.validate()',
                'AutoTokenizer.from(', 'parent.validate()', 'willow.validate()',
                'native.promptModel(directory)', 'model is Qwen3Model', 'host.finishPeer(')
        ordered(prompt, 'func promptModel(', 'createModel(', 'YarnRoPE(', 'osc_set_yarn(value',
                'osc_shard(value, index)', 'MLXArray(rawPointer:', 'model.prepare()', 'eval(model)')
        ordered(swift, 'private func finishPeer(', 'verifyLeases(', 'child.verifyPairOwner(auth, "willow"',
                'child.project == nil', 'verifiedCharge(child, auto)')

    def test_accounting(self):
        ordered(swift, 'private func verifiedCharge(', 'handle.value != child.handle.value',
                'osc_project_peer_verified(handle.value, child.handle.value)',
                'osc_shard_count(handle.value) == 2', 'osc_shard_count(child.handle.value) == 2',
                'getpagesize() == 16384', 'osc_shard(handle.value, index)', 'osc_shard(child.handle.value, index)',
                'a.data != nil', 'a.data == b.data', 'a.bytes == b.bytes', 'a.bytes == Int(span)',
                'mapped += span', 'mapped + UInt64(PairPlan.donor + PairPlan.tail(auto) + PairPlan.protection)',
                'guard charge < (UInt64(12) << 30)', 'return charge')
        for slot, expected in [(0,9110077440),(1,8826961920),(2,8826961920),(3,9110077440),(7,8826961920)]:
            old = api["base"]["budget"](slot)
            self.assertTrue(old["refused"])
            self.assertEqual(expected, old["charged"]-old["mapped"]//2)

    def test_boundary(self):
        ordered(service, 'child !== self', 'guest.child = nil', 'defer { guest.lease.revoke() }',
                'func verifyBoth()', 'try verifyLeases(', 'verifiedCharge(child, guest.auto)',
                'child.verifyPairOwner(guest.lease, "willow"', 'charged = paused + UInt64(held.allocated)',
                'child.enter(guest.lease.scope)', 'try verifyBoth()', 'ticket[0].project == "willow"',
                'osc_project_admit_chat(child.handle.value, child.owner, guest.lease.scope',
                'child.admit(OSC_KV_CHAT', 'paused: charged', 'try verifyBoth()', 'authorized = now()',
                'guest.manifest.input(', 'try verifyBoth()', 'child.generateLocked(ids, scope: child.owner',
                'shareable: 0', 'reuse: false, audit: true', 'serviceChat: nil', 'paused: charged',
                'usage.reused == 0', 'try verifyBoth()', 'turn.event(child, child.owner, 2, false, 0)',
                'child.reset(', 'try verifyBoth()', 'child.branches.isEmpty', 'verifiedCharge(child, guest.auto)',
                '"peer_verified": true', 'guest.event = event')
        self.assertNotIn('catch', service)
        self.assertEqual(swift.count('input(guest.root, 8192, "chat_short")'), 1)

    def test_complete(self):
        ordered(swift, "let audit = try reader.auditBranch(", "u.cacheSHA256 == audit.cacheSHA256",
                "u.activeTokens == audit.activeTokens", "ids.last == 151643 || ids.last == 151645",
                "!ids.dropLast().contains", "visibleCount < times.count", "times[visibleCount-1] <= visible",
                "visible <= times[visibleCount]", "last <= end", "u.activeTokens == entry.length + ids.count - 1",
                "u.activeBytes == u.activeTokens * 46080", "u.privateTokens + u.prefixUsed == u.activeTokens",
                "u.processed + u.reused == entry.length", 'throw EngineError("Incomplete turn")')


if __name__ == "__main__":
    unittest.main()
