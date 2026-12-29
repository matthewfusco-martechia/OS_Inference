"""Compose the pinned 32K receiver and packed projections, without staging by default."""
import argparse
import json
import os
from pathlib import Path
import runpy

from hashlib import sha256


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RECEIVER = "79abb2ffbbbfa0b838d33a3f2e2c0e6f420441fe3f1649ac88c5a826223fa1e3"
PARENT = "01db7d9cdaa3f29243a66cac0973d48a26e60f163683504e58665ab27892bc38"
HOLDOUT = "0c31c576c31e2136f26ed516258a10a08a49a8d3bf1666d71d8f348e61187b82"
BRIDGE = "beb23dcb7296d7bff7b61348ca75625b6158a38bec6fc04392146a31fac0aabd"
COPY = ("M5Packed.swift", "M5PackedSource.swift", "M5UnifiedFusion.swift",
        "M5UnifiedFusionSource.swift", "M5UnifiedPair.swift")
SOURCE = COPY + ("M5Unified.swift", "M5Attention.swift")
CSV = "naxlocal64,naxlocal64,naxlocal64,naxlocal64,nax64,naxlocal64,naxlocal64"


def trusted(path, pin):
    if path.resolve() != path or not path.is_file():
        raise ValueError("redirected or missing source " + path.name)
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != pin:
        raise ValueError("changed source " + path.name)
    return raw


parent = HERE.parent / "ProjectSharedReceiver/stage.py"
trusted(parent, RECEIVER)
R = runpy.run_path(str(parent))
G = R["G"]
read, digest, encode, once, require = (R[k] for k in ("read", "digest", "encode", "once", "require"))
KIT, READER, CONTRACT = G["KIT"], R["READER"], R["CONTRACT"]
PROMPT = KIT + "/PromptReader.swift"
commands = R["commands"]


def pins():
    plan = json.loads(trusted(ROOT / "docs/prefill/metal-core/holdout/plan.json", HOLDOUT))
    require(plan["settings"] == {"32704": "resident-fused"}, "different source route")
    return {k: plan["hashes"]["sourcem5attnl/" + k] for k in SOURCE}


def section(s, start, stop):
    require(s.count(start) == 1, "missing or ambiguous fragment")
    index = s.index(start)
    return s[index:s.index(stop, index + len(start))]


def bridge(m5):
    # Transplant the verified Qwen block graph, not its full-reader cache or scheduler.
    profile = m5["M5Attention.swift"].decode()
    host = section(profile, "    static let supportedHost", "    private static let kernel")
    u = m5["M5Unified.swift"].decode()
    blocks = section(u, "    private static let scale", "    private let attentionPath")
    blocks = once(blocks, section(blocks, "    // Verified settings", "    private static let long"), "")
    require(f'private static let long = "{CSV}"' in blocks, "wrong modes")
    blocks += '    private static let modes = long.components(separatedBy: ",")\n'
    init = section(u, "    private let embedding:", "    private struct Counts")
    init = once(init, section(init, "        let paths =", "              osc_shard_count"), """        guard SharedPackedProfile.enabled, model is Qwen3Model,
              Self.modes.count == 7, Self.modes.allSatisfy({ M5Packed.modes.contains($0) }),
              MLX.Device.defaultDevice().deviceType == .gpu,
              let device = MTLCreateSystemDefaultDevice(), device.maxThreadsPerThreadgroup.width >= 128,
              device.maxThreadgroupMemoryLength >= 2 * 64 * 72 * 2,
""")
    init = once(init, "M5Attention.matchesProfile", "SharedHost.matchesProfile")
    init = once(init, "        attentionPath = paths[0]\n        matrixPath = paths[1]\n", "")
    fwd = section(u, "    private struct Counts", "    // A nil return is possible")
    for old, new in (
        ("[ChunkKVCache]", "[ProjectLayer]"),
        ("_ counts: inout Counts) {", "_ counts: inout Counts) throws {"),
        ("var hidden = embedding(tokens)", """var hidden = embedding(tokens)
        let mask = createAttentionMask(h: hidden, cache: layers[0])"""),
        ("_ input: MLXArray) -> MLXArray", "_ input: MLXArray) throws -> MLXArray"),
        ("guard index < 39, i >=", "if index == 39 { return p(input) }\n                guard i >="),
        ("let biases = p.biases else { return p(input) }",
         'let biases = p.biases else { throw EngineError("Invalid packed input") }'),
        ("let query = index", "let query = try index"),
        ("let key = project", "let key = try project"),
        ("let value = project", "let value = try project"),
        ("cache.appendOnly(keys:", "_ = cache.update(keys:"),
        ("scale: Self.scale, mask: .causal", "scale: Self.scale, mask: mask"),
        ("let residual = hidden +", "let residual = try hidden +"),
        ("let result = activation(", "let result = M5UnifiedFusion.run("),
        (section(fwd, "                // A miss uses", "            }\n            hidden ="),
         '                throw EngineError("Fused gate/up unavailable")\n'),
        ("hidden = residual +", "hidden = try residual +"),
    ):
        fwd = once(fwd, old, new)
    text = trusted(HERE / "Bridge.swift.in", BRIDGE).decode()
    for key, value in (("HOST", host), ("BLOCKS", blocks), ("INITIALIZER", init), ("FORWARD", fwd)):
        text = once(text, "@@" + key + "@@", value.rstrip())
    return text


def reader(s, adapter):
    s = once(s, "import CryptoKit", "import CryptoKit\nimport Darwin\nimport Metal\nimport MLXNN")
    s = once(s, "package final class ProjectReader {", """package final class ProjectReader {
    private var projectionForward: SharedForward?
    private var projectionReads = [SharedAttempt]()""")
    start = '        guard model is Qwen3Model else { throw EngineError("Expected extended Qwen3-14B") }'
    s = once(s, start, start + """
        if SharedPackedProfile.enabled {
            guard authorization != nil, cacheBudget == 2560 << 20,
                  let forward = SharedForward(model, native, directory)
            else { throw EngineError("Unqualified packed profile") }
            projectionForward = forward
        }""")
    s = once(s, "        var mapping = matched", """        guard limit == 64, audit, authorization != nil, cacheBudget == 2560 << 20
        else { throw EngineError("Expected authorized receiver trial") }
        let read = try registerRead(agent, spec, prompt.count, matched, creating, reuse)
        var mapping = matched""")
    for part, depth in (("part", 20), ("tail", 24), ("tail", 20)):
        old = (f"withPreparedCache({part}.layers, lengths: input.text.sequenceLengths) {{\n" +
               " " * (depth + 4) + f"_ = model(input.text[.newAxis, range], cache: {part}.layers, state: nil)")
        new = ("try " + old.split("_ = model(")[0] +
               f"try read.issue(input.text[.newAxis, range], range, {part}, model, projectionForward)")
        s = once(s, old, new)
    s = once(s, "\n                autoreleasepool {\n                    try withPreparedCache(tail.layers,",
             "\n                try autoreleasepool {\n                    try withPreparedCache(tail.layers,")
    marker = "        let output = withPreparedCache(tail.layers, lengths: rem.sequenceLengths)"
    return once(s, marker, """        try read.check()
        guard agent == 2 || rem.tokens.size == 1 else { throw EngineError("Expected final prompt row") }
""" + marker) + adapter


def compose(combined, pbench):
    files, base = R["compose"](combined)
    require(digest(encode(base)) == PARENT and base["files"] == G["hashes"](files), "receiver changed")
    p = pins()
    folder = Path(pbench).resolve(strict=True) / "sourcem5attnl"
    m5 = {name: trusted(folder / name, pin) for name, pin in p.items()}
    files[READER] = reader(files[READER].decode(), bridge(m5)).encode()
    prompt = once(files[PROMPT].decode(), "final class NativeHandle {", """final class NativeHandle {
    private(set) var promptYarn: YarnRoPE?""")
    files[PROMPT] = once(prompt, "            guard let table = rope.innerState()",
                         """            if SharedPackedProfile.enabled { promptYarn = rope }
            guard let table = rope.innerState()""").encode()
    contract = once(files[CONTRACT].decode(), '    let receipt = env["OS_PROJECT_COMBINED_ACK"]',
                    """    let execution = try SharedPackedProfile.execution(profile)
    let receipt = env["OS_PROJECT_COMBINED_ACK"]""")
    require(contract.count("execution: profile)") == 2, "lease / owner pair")
    contract = contract.replace("execution: profile)", "execution: execution)")
    files[CONTRACT] = once(contract, "    try trial.report(emit)", r"""    try trial.report(emit)
    try reader.projectionReceipt(run: p.run, execution: execution, slots: cases.map(\.slot))""").encode()
    for name in COPY:
        files[KIT + "/" + name] = m5[name]
    source_arg = '"$kit/ProjectReader.swift"'
    files["build.sh"] = once(files["build.sh"].decode(), source_arg,
                             source_arg + " " + " ".join(f'"$kit/{k}"' for k in COPY)).encode()
    manifest = dict(base, parent_stage=PARENT, parent_commands=list(range(5)), holdout=HOLDOUT, sources=p,
                    packed_execution=base["execution"] + "-m5-projections-fused-v1", projection_modes=CSV,
                    switch="OS_SHARED_PACKED", helpers={"stage.py": digest(read(HERE / "stage.py")),
                    "ProjectSharedReceiver/stage.py": RECEIVER, "Bridge.swift.in": BRIDGE}, files=G["hashes"](files))
    return files, manifest


def check(combined, pbench, out):
    files, manifest = compose(combined, pbench)
    out = Path(out).absolute()
    require(out.resolve() == out and read(out / "stage.json") == encode(manifest), "different registration")
    for sub in (G["HOST"], "Sources/OscillaEngine", KIT):
        require(all(not f.is_symlink() and (f.is_dir() or str(f.relative_to(out)) in files)
                    for f in (out / sub).rglob("*")), "extraneous staged source")
    require(G["inventory"](out) == {k: v for k, v in files.items() if k != "build.sh"}
            and read(out / "build.sh") == files["build.sh"], "changed staged input")
    return manifest


def stage(combined, pbench, out):
    out = Path(out).absolute()
    require(out.resolve() == out and ".build" in out.parent.parts, "new private .build directory required")
    files, manifest = compose(combined, pbench)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name, raw in {**files, "stage.json": encode(manifest)}.items():
        path = out / name
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(raw)
    return check(combined, pbench, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combined", type=Path, required=True)
    parser.add_argument("--pbench", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    opt = parser.parse_args()
    require(not opt.check or opt.out, "--check requires --out")
    require(not opt.dry_run or not opt.out, "--dry-run cannot write")
    os.umask(0o077)
    if opt.out:
        manifest = (check if opt.check else stage)(opt.combined, opt.pbench, opt.out)
    else:
        _, manifest = compose(opt.combined, opt.pbench)
    print(digest(encode(manifest)))
