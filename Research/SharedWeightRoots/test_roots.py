"""Source composition and guard tests only. No Swift or GPU execution."""
from hashlib import sha256
from pathlib import Path
import json
import runpy
import unittest

HERE = Path(__file__).resolve().parent
root = HERE.parents[1]
api = runpy.run_path(str(HERE/"stage.py"))
raw = api["inputs"](root)
generated = api["stage"](raw)
swift = generated["ProjectReader.swift"].decode()
prompt = generated["PromptReader.swift"].decode()
loader = swift.split("fileprivate func rootedPromptModel",1)[1]
pair = swift.split("private final class FrozenWeightRoots",1)[1].split("private func weightGate",1)[0]


def ordered(text, *anchors):
    pos = 0
    for anchor in anchors:
        pos = text.index(anchor, pos)+len(anchor)


class Check(unittest.TestCase):
    def test_identity(self):
        self.assertEqual(sha256(generated["ProjectReader.swift"]).hexdigest(),
                         "ce22a8c04cd4f74e0aeea3434f6e1524d17bd7d90b2d4b1066ab400ec1f480f6")
        self.assertEqual(generated["PromptReader.swift"], raw["PromptReader.swift"])
        self.assertTrue(swift.startswith("#if !OS_SHARED_WEIGHT_ROOTS || !OS_PROJECT_PROBE || !OS_SHARED_CHECKPOINT"))
        for key in raw:
            with self.subTest(key=key), self.assertRaises(ValueError):
                api["stage"]({**raw,key:raw[key]+b"\n"})
        with self.assertRaises(ValueError):
            api["stage"]({**raw,"extra":b""})

    def test_evidence(self):
        data = (HERE/"dependencies.json").read_bytes()
        self.assertEqual(sha256(data).hexdigest(),"f2019ada5db1e316a2461428df7132f7cc819e54dd739876276a6d4364f40a8b")
        deps = json.loads(data)
        locked = {v["identity"]:v["state"]["revision"] for v in json.loads(raw[api["PACKAGE"]])["pins"]}
        for key in ("mlx-swift","mlx-swift-lm"):
            self.assertEqual(deps[key]["commit"], locked[key])
        self.assertEqual(sum(len(x["files"]) for x in deps.values()),14)

    def test_single_wrapper_site(self):
        self.assertEqual(swift.count("try FrozenWeightRoots("),1)
        self.assertEqual(pair.count("MLXArray(rawPointer:"),1)
        self.assertEqual(swift.count("try await native.rootedPromptModel(directory, roots)"),2)
        self.assertNotIn(".promptModel(directory)",swift)
        self.assertNotIn("rawPointer:",loader)
        self.assertNotIn("FrozenWeightRoots",prompt)
        self.assertNotIn("[self]",pair)
        ordered(pair,"private let roots: [MaterializedArray]", "auth.shards.map", "osc_shard_count(native.value) == 2",
                "for (i, file) in auth.shards.enumerated()", "osc_project_matches_source(",
                "MLXArray(rawPointer:", "[native] in", "withExtendedLifetime(native)", "array.materialized()",
                "roots = arrays", "try verify(native)", "try auth.validate()")

    def test_ownership(self):
        ordered(swift,"fileprivate init(peerOf", "host.preparedPeer(", "willow.validate()",
                "AutoTokenizer.from(", "host.peerRoots(", "self.weightRoots = roots", "native.rootedPromptModel(",
                "host.finishPeer(")
        ordered(swift,"private func peerRoots(", "try enter(owner)", "verifyLeases(", "osc_project_peer_verified(",
                "osc_project_matches_source(", "weightRoots.verify(peer)", "try verifyLeases(", "return weightRoots")
        ordered(swift,"private func verifiedCharge(", "osc_project_peer_verified(", "child.weightRoots === weightRoots",
                "left !== right", "weightRoots.verify(child.handle)")
        ordered(swift,"private func finishPeer(", "verifiedCharge(child, auto)", "ObjectIdentifier($0.1)",
                "child.model.parameters().flattened()", "!own.contains(")

    def test_addresses(self):
        ordered(pair,".asData(access: .noCopy)", "view.data.count == bytes",
                "p.baseAddress == UnsafeRawPointer(address)", "roots.count == 2", "roots[0] !== roots[1]",
                "mapped.data == source.data", "mapped.bytes == source.bytes", "addingReportingOverflow",
                "overlaps(", "checkPointer(root, address", "func slice(", "count <= words-start",
                "func verifyParameters(", "param !== view", "checkPointer(param, address.advanced(by: t.byte_offset)",
                "seen == Set(expected.keys)")

    def test_pinned_loader(self):
        ordered(loader, "createModel(", "YarnRoPE(", "osc_set_yarn(", "guard model is Qwen3Model",
                "try roots.verify(self)", "try roots.slice(t, count)", "array.reshaped(shape)",
                "model.prepareCheckpoint(", "quantize(model: model)", "model.update(parameters:",
                "model.prepare()", "eval(model)", "MLX.Stream.gpu.synchronize()", "roots.verifyParameters(")
        untouched = prompt[prompt.index("        let checkpoint = try model.prepareCheckpoint("):
                           prompt.index("        return model")]
        self.assertIn(untouched,loader)
        self.assertNotIn("roots[",loader)
        self.assertNotIn("_updateInternal",swift)

    def test_barriers(self):
        ordered(swift,'try send(["ready":slot]', 'weightObservation("before", slot, 80)',
                "try await Willow(", 'weightObservation("after", slot, 87)', 'result["weight_setup"]',
                "let b = Turn(", "reader.pairedB(", "try send(result, ack: 65)")
        ordered(swift,"private func weightObservation(", "let memory = try watermarks()",
                'try send(["weights_phase"', "try weightGate(memory)", "try Task.checkCancellation()")
        ordered(swift,"private func serveWillow(", "try verifyBoth()", "try weightGate(watermarks())",
                'accessRecord(guest.lease, "willow"', 'guest.manifest.input(')
        self.assertIn("n.int64Value < (Int64(12) << 30)",swift)
        self.assertNotIn("resetPeak",swift)
        self.assertNotIn("Memory.peakMemory =",swift)


if __name__ == "__main__":
    unittest.main()
