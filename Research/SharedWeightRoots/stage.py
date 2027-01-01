"""Disabled composition. Read public sources and return bytes. No compiler or dispatch."""
from hashlib import sha256
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
BASE = "Research/SharedCheckpoint"
PACKAGE = "Apps/BaselineBench/Package.resolved"
PINS = {
    "stage.py": "1f8679a52b8ff43b4eafccc023d385bddbb54a3b5e7a554cc5fc182841e5b652",
    "native.py": "c9e5cc2335fb826a3584cba4bdfac334cc43b82c563819e019e4ffc953747510",
    PACKAGE: "817ce4b7c85deb7ba149aebac1d50ca2184ac5985d2ce96b5b7ecedf54013e29",
    "Roots.swift.in": "bb58763c835c3494b13af7791dc5dad0fe8561e648afec9cff9c0fda0e0f90ff",
    "PromptReader.swift": "f738c4541ef9e78a4dba8d19876746b4e1e3c409d799bf40bf9986de794b8076",
    "ProjectReader.swift": "a7aba2b279de2030a548db55838304d2f15325248bc39c5dd11975f2bdae00b2",
}


def check(ok, key):
    if not ok:
        raise ValueError(key)


def inputs(root):
    root = Path(root).resolve(strict=True)
    data = {PACKAGE:(root/PACKAGE).read_bytes(), "Roots.swift.in":(HERE/"Roots.swift.in").read_bytes()}
    for name in ("native.py", "stage.py"):
        script = root/BASE/name
        data[name] = script.read_bytes()
        check(script.resolve() == script and sha256(data[name]).hexdigest() == PINS[name], name)
        driver = runpy.run_path(str(script))
        generated = driver["stage"](driver["inputs"](root))
        if name == "stage.py":
            data.update(generated)
    return data


def once(text, old, new):
    check(old and text.count(old) == 1, "source anchor")
    return text.replace(old,new)


def loader(prompt):
    # Preserve the complete registered Qwen code path including quantization and YaRN.
    start = prompt.index("    func promptModel(")
    end = prompt.index("\n}", start)
    function = once(prompt[start:end], "func promptModel(_ directory: URL)",
                    "fileprivate func rootedPromptModel(_ directory: URL, _ roots: FrozenWeightRoots)")
    start = function.index("        let files =")
    end = function.index("        var views:",start)
    function = once(function,function[start:end],"""        guard model is Qwen3Model else { throw ProjectAccessError.mismatched }
        try roots.verify(self)
""")
    function = once(function,"let start = t.byte_offset / 4, count =", "let count =")
    function = once(function,"files[t.shard][start ..< start + count]", "try roots.slice(t, count)")
    function = once(function,"        return model",
                    "        try roots.verifyParameters(self, model, weights)\n        return model")
    return "extension NativeHandle {\n"+function+"\n}\n"


def stage(raw):
    check(raw.keys() == PINS.keys(), "inventory")
    for name,digest in PINS.items():
        check(sha256(raw[name]).hexdigest() == digest, name)
    swift = raw["ProjectReader.swift"].decode()
    swift = once(swift,"#if !OS_PROJECT_PROBE", "#if !OS_SHARED_WEIGHT_ROOTS || !OS_PROJECT_PROBE")
    swift = once(swift,"import MLXLLM","import MLXLLM\nimport MLXNN")
    anchor = "    private let model: any LanguageModel"
    swift = once(swift,anchor,anchor+"\n    private let weightRoots: FrozenWeightRoots")
    anchor = """        tokenizer = try await AutoTokenizer.from(modelFolder: directory)
        model = try await native.promptModel(directory)"""
    swift = once(swift,anchor,"""        tokenizer = try await AutoTokenizer.from(modelFolder: directory)
        guard let lease = authorization as? CheckpointLease else { throw ProjectAccessError.mismatched }
        try lease.requireActive(owner: scope)
        let roots = try FrozenWeightRoots(native, lease)
        self.weightRoots = roots
        model = try await native.rootedPromptModel(directory, roots)""")
    swift = once(swift,"        model = try await native.promptModel(directory)", """        let roots = try host.peerRoots(parent, willow, native, pin)
        self.weightRoots = roots
        model = try await native.rootedPromptModel(directory, roots)""")
    anchor = "    private func finishPeer("
    swift = once(swift,anchor,"""    private func peerRoots(_ parent: CheckpointLease, _ auth: CheckpointLease,
                           _ peer: NativeHandle, _ pin: Data) throws -> FrozenWeightRoots {
        try enter(owner)
        defer { lane.unlock() }
        try verifyLeases(parent, auth, pin)
        guard peer.value != handle.value, osc_project_peer_verified(handle.value, peer.value)
        else { throw ProjectAccessError.mismatched }
        for (i, file) in auth.shards.enumerated() {
            try require(osc_project_matches_source(peer.value, i, file.device, file.inode, file.bytes))
        }
        try weightRoots.verify(peer)
        try verifyLeases(parent, auth, pin)
        return weightRoots
    }

"""+anchor)
    anchor = "        var mapped: UInt64 = 0"
    swift = once(swift,anchor,"""        guard child.weightRoots === weightRoots,
              let left = model as? Qwen3Model, let right = child.model as? Qwen3Model, left !== right
        else { throw ProjectAccessError.mismatched }
        try weightRoots.verify(child.handle)
"""+anchor)
    anchor = "        _ = try verifiedCharge(child, auto)"
    swift = once(swift,anchor,anchor+"""
        let own = Set(model.parameters().flattened().map { ObjectIdentifier($0.1) })
        guard !own.isEmpty, child.model.parameters().flattened().allSatisfy({
            !own.contains(ObjectIdentifier($0.1))
        }) else { throw ProjectAccessError.mismatched }""")
    anchor = "            let guest = try await Willow(manifest, root, directory, lease, modelBytes, auto, reader)"
    swift = once(swift,anchor,"""            let before = try weightObservation("before", slot, 80)
"""+anchor+"""
            let after = try weightObservation("after", slot, 87)
            result["weight_setup"] = ["before": before, "after": after]""")
    anchor = '            guest.access = try accessRecord(guest.lease, "willow", guest.model)'
    swift = once(swift,anchor,"            try weightGate(watermarks())\n"+anchor)
    swift += "\n" + raw["Roots.swift.in"].decode() + "\n" + loader(raw["PromptReader.swift"].decode())
    return {"PromptReader.swift":raw["PromptReader.swift"],"ProjectReader.swift":swift.encode()}


def check_dependencies(checkouts):
    """Independent source check against an existing dependency tree. No fetch or build."""
    import json
    data = (HERE/"dependencies.json").read_bytes()
    check(sha256(data).hexdigest() == "f2019ada5db1e316a2461428df7132f7cc819e54dd739876276a6d4364f40a8b",
          "dependency record")
    count = 0
    for record in json.loads(data).values():
        folder = Path(checkouts)/record["package_path"]
        for name, info in record["files"].items():
            check(sha256((folder/name).read_bytes()).hexdigest() == info["sha256"], name)
            count += 1
    return count
