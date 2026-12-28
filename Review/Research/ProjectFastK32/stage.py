"""Stage the fresh K32/V64 reader with a strict, opt-in M5 resident-fused arm."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SELECT = "43ea27c8a71e2edf73c74a49b2d10134117f1a8cf31752bfea274c3fcdcf9883"
K32 = "82da699b311446c61e414d65218d9aff48cb74c454df8350c0c539bda2427637"
M5 = "0c31c576c31e2136f26ed516258a10a08a49a8d3bf1666d71d8f348e61187b82"
AUDITS = {
    "ProjectActiveKV/ActiveKV.swift": "bb3efb2a30ea031a8942b0f6a7543b95b5ed4a9774dcf4cd67594439c1b0f8d6",
    "ProjectFastAudit/FastAudit.swift": "cf36f5724f188e32b99f15d6454750cd519e8edd2a1dd7537497d624ee6922d5",
}
CASES = ("agent_a", "agent_b", "archive_logbook", "archive_dictionary")
PASSTHROUGH = ("M5AttentionNextSource.swift", "M5Packed.swift", "M5PackedSource.swift",
               "M5UnifiedFusion.swift", "M5UnifiedFusionSource.swift", "M5UnifiedPair.swift")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(raw):
    return sha256(raw).hexdigest()


def read(path, pin):
    check(path.resolve() == path and path.is_file(), "missing or redirected " + path.name)
    raw = path.read_bytes()
    check(digest(raw) == pin, "changed " + path.name)
    return raw


def replace(text, before, after):
    check(text.count(before) == 1, "missing or duplicated anchor " + before[:55])
    return text.replace(before, after)


def section(text, start, stop):
    check(text.count(start) == 1, "section start " + start[:55])
    a = text.index(start)
    return text[a:text.index(stop, a + len(start))]


def parents(pbench):
    source = HERE.parent / "ProjectSelective/stage.py"
    read(source, SELECT)
    select = runpy.run_path(str(source))
    host, _ = select["source"]()
    files, raw = select["render"]("k32")
    check(digest(raw) == K32, "K32 stage changed")
    plan = json.loads(read(ROOT / "docs/prefill/metal-core/holdout/plan.json", M5))
    pins = {k: v for k, v in plan["hashes"].items() if k.startswith("sourcem5attnl/")}
    check(len(pins) == 15 and plan["settings"] == {"32704": "resident-fused"}, "M5 study changed")
    m5 = {Path(k).name: read(pbench.resolve() / k, v) for k, v in pins.items()}
    return host, files, json.loads(raw), pins, m5


def attention(text):
    # Each affine4 code word contains eight channels. A two-word segment
    # cannot straddle a 32- or 64-channel coefficient boundary. The 32K
    # sealed geometry here is the full reader's capacity, not a prefix slice.
    text = replace(text, section(text, "    // Prior single-pass converter.", "    // Decode two"), "")
    text = replace(text, "uint x, uint row, uint past, uint capacity) {",
                   "uint x, uint row, uint past, uint capacity, uint shift) {")
    text = replace(text, "s = scales[src >> 3], b = biases[src >> 3]",
                   "s = scales[src >> shift], b = biases[src >> shift]")
    for role, shift in (("denseK", 2), ("denseV", 3)):
        text = replace(text, f"{role}, x, row, past, capacity);",
                       f"{role}, x, row, past, capacity, {shift}u);")
    text = replace(text, '"oscilla_kv16_split" : "oscilla_kv16_joint"',
                   '"oscilla_k32_v64_split" : "oscilla_k32_v64_joint"')
    text = replace(text, "guard modes.contains(mode),",
                   'guard mode == "resident", modes.contains(mode),')
    text = replace(text, """guard [2048, 2047, 2044, 2043].contains(m), keys.shape == [1, 8, m, 128],
              keys.shape == values.shape, start > 0, start <= capacity - m,
              capacity <= 131072 else { return nil }""",
                   """guard capacity == 33792, start >= 2044, start <= 30660, start % 2044 == 0,
              m == (start == 30660 ? 2043 : 2044), start <= capacity - m,
              keys.shape == [1, 8, m, 128], keys.shape == values.shape else { return nil }""")
    text = replace(text, "capacity, codes ? 16 : 2", "capacity, codes ? 16 : (i < 3 ? 4 : 2)")
    return replace(text, '        case "token": kernel = token; threads = 128\n', "")


def unified(text):
    text = replace(text, section(text, "    static let request =", "    private static let scale"),
                   """    private(set) var completed: FastCounts?
    private static let request = "resident-fused"
""")
    text = replace(text, section(text, "        switch mode {", "\n    }"),
                   """        guard mode == "resident" else { return nil }
        return M5AttentionNext.run(mode, q, state, keys, values, start, scale)""")
    text = replace(text, section(text, "        switch matrixPath {", "\n    }"),
                   """        guard matrixPath == "fused" else { return nil }
        return M5UnifiedFusion.run(x, gate, up)""")
    text = replace(text, section(text, "        guard paths.count == 2", "              CommandLine.arguments"),
                   """        guard FastK32.native, paths == ["resident", "fused"],
              M5AttentionNext.modes.contains(paths[0]),
""")
    text = replace(text, "limit == 64, n == 8192 || n == 32704,",
                   "limit == 64, n == 32704, completed == nil,")
    text = replace(text, section(text, "            let note =", '            throw EngineError("Incomplete M5 unified schedule'),
                   """            completed = FastCounts(projections: calls, tails: tails, histories: history,
                                   historyTails: historyTails, fused: counts.fused)
        } else {
""")
    return text


def cache(control, original):
    # Retain the Selective writer and stock reading exactly once in this class.
    # QuantizedKVCache serves only as a container. Its shared groupSize cannot
    # express the two widths, so updateQuantized must never be used here.
    begin = "private final class ChunkKVCache:"
    stop = "/// The Apple adapter"
    old = section(control, begin, stop)
    write = section(old, "        let planes = packed.innerState()", "        guard let (k, v)")
    dequant = section(old, "        if start == 0 { return (keys, values) }", "\n    }\n}")
    state = section(original, "    func acceptsUnified", "    private let packed: QuantizedKVCache")
    state = replace(state, "guard rows >= n + 64, rows <= 131072", "guard n == 32704, rows == 33792")
    state = replace(state, "rows, codes ? 16 : 2", "rows, codes ? 16 : (i < 3 ? 4 : 2)")
    state = replace(state, """        _ = packed.updateQuantized(keys: keys, values: values)
        offset = packed.offset""",
                    """        let start = offset
        let width = appends < 15 ? 2044 : (appends == 15 ? 2043 : 1)
        precondition(appends < 17 && start == min(appends * 2044, 32703))
        precondition(keys.shape == [1, 8, width, 128] && values.shape == keys.shape)
        precondition(keys.dtype == .bfloat16 && values.dtype == .bfloat16)
""" + write + "        appends += 1")
    state = replace(state, """        let (k, v) = packed.updateQuantized(keys: keys, values: values)
        offset = packed.offset""", "        appendOnly(keys: keys, values: values)")
    state = replace(state, "        return native(originalInputs(k, v, keys, values, start))",
                    "        return native(originalInputs(keys, values, start))")
    adapter = """final class ChunkKVCache: BaseKVCache, KVCacheAttentionProtocol {
    private let packed: QuantizedKVCache
    private(set) var appends = 0

    init(_ packed: QuantizedKVCache) {
        self.packed = packed
        super.init()
        offset = packed.offset
    }

    override func innerState() -> [MLXArray] { packed.innerState() }

""" + state + """    override func update(keys: MLXArray, values: MLXArray) -> (MLXArray, MLXArray) {
        let start = offset
        appendOnly(keys: keys, values: values)
        return originalInputs(keys, values, start)
    }

    private func originalInputs(_ keys: MLXArray, _ values: MLXArray, _ start: Int) -> (MLXArray, MLXArray) {
        guard let (k, v) = packed.getQuantizedState() else { preconditionFailure("Missing planes") }
""" + dequant + """
    }
}

"""
    check("updateQuantized" not in adapter and adapter.count(write) == adapter.count(dequant) == 1,
          "mixed-width cache drift")
    return replace(control, old, adapter)


def reader(text, original):
    text = cache(text, original)
    text = replace(text, "final class NativeHandle {", """final class NativeHandle {
    private(set) var promptYarn: YarnRoPE?""")
    text = replace(text, "            guard let table = rope.innerState()",
                   """            if FastK32.native { promptYarn = rope }
            guard let table = rope.innerState()""")
    text = replace(text, "final class PromptReader {", """final class PromptReader {
    let fastK32 = FastK32()
    private let unified: M5Unified?

    func confirmsCursor(_ ids: [UInt32]) -> Bool {
        ids.count == 32768 && osc_reusable(handle.value, ids, ids.count) == 32767
    }""")
    text = replace(text, """        model = try await native.promptModel(directory, densePrefill: densePrefill, split: splitCount)""",
                   """        guard kvBits == 4, !densePrefill, splitCount == nil, native.config.yarn_factor == 4
        else { throw EngineError("Only fresh K32 YaRN 4x") }
        let loaded = try await native.promptModel(directory, densePrefill: densePrefill, split: splitCount)
        model = loaded
        unified = FastK32.native ? M5Unified(loaded, native, directory) : nil
        guard (unified != nil) == FastK32.native else { throw EngineError("M5 K32 profile rejected") }""")
    text = replace(text, "        if reused == 0, let splitCount, !splitCount.layers.isEmpty, let width, width >= 1536," +
                   section(text, "\n           total >= 6144,", "            guard case .tokens(let tail)"),
                   """        guard prompt.count == 32704, total == 32703, limit == 64, capacity == 33792,
              width == 2044, let layers = promptCache as? [ChunkKVCache],
              layers.allSatisfy({ $0.acceptsUnified(prompt.count) })
        else { throw EngineError("Unexpected K32 chunk plan") }
        if let unified {
            guard let tail = try unified.prepare(input, promptCache, prefill,
                                                  reused: reused, kvBits: kvBits, limit: limit)
            else { throw EngineError("Requested M5 K32 route unavailable") }
            rem = tail
        } else {
""")
    text = replace(text, "        let rows = layout", """        try fastK32.check(promptCache, unified)
        let rows = layout""")
    text = replace(text, "        let ok = withExtendedLifetime((tensors, sink)) {",
                   """        let audit = try FastAudit.begin(enabled: FastK32.audit, prompt: prompt,
            capacity: capacity, reused: reused, independent: independent, limit: limit,
            buffers: buffers, tensors: tensors)
        let ok = withExtendedLifetime((tensors, sink)) {""")
    return replace(text, "        guard ok else { throw EngineError() }\n        priorChunks = nil",
                   """        guard ok else { throw EngineError() }
        try withExtendedLifetime(tensors) {
            try fastK32.accept(audit?.finish(buffers: buffers, tensors: tensors))
        }
        priorChunks = nil""")


def session(text):
    anchor = "    package var kvAllocatedBytes: Int"
    text = replace(text, anchor, "    var fastK32: FastK32 { reader.fastK32 }\n" + anchor)
    anchor = "        if !pending.isEmpty { onText(tokenizer.decode(tokens: pending, skipSpecialTokens: true)) }"
    return replace(text, anchor, """        guard fixed, !independent, generated.count == 64, reader.confirmsCursor(prompt + generated)
        else { throw ActiveKV.Failure.history }
""" + anchor)


def command(text, prior, prompts):
    def lines(pins):
        return "\n".join(f'        "{v}": {k.split("/")[0]},' for k, v in sorted(pins.items()))
    text = replace(text, lines(prior), lines(prompts))
    text = replace(text, "        let ids = try JSONDecoder().decode(",
                   "        try FastK32.validate()\n        let ids = try JSONDecoder().decode(")
    return replace(text, "        try FileHandle.standardOutput.write(contentsOf: json)",
                   """        try session.fastK32.emit(promptSHA: sha256(data))
        try FileHandle.standardOutput.write(contentsOf: json)""")


def render(pbench):
    host, files, base, pins, m5 = parents(pbench)
    kit, prompt, cli = host["KIT"], host["PROMPT"], host["COMMAND"]
    prompts = {"32704/" + name: base["prompts"]["32704/" + name] for name in CASES}
    files[cli] = command(files[cli].decode(), base["prompts"], prompts).encode()
    files[prompt] = reader(files[prompt].decode(), m5["PromptReader.swift"].decode()).encode()
    files[kit + "Oscilla.swift"] = session(files[kit + "Oscilla.swift"].decode()).encode()

    # No token/vector fallback and no alternative matrix path in a registered arm.
    profile = m5["M5Attention.swift"].decode().split("    private static let kernel =", 1)[0] + "}\n"
    extras = {name: m5[name] for name in PASSTHROUGH}
    extras["M5Attention.swift"] = profile.encode()
    extras["M5AttentionNext.swift"] = attention(m5["M5AttentionNext.swift"].decode()).encode()
    extras["M5Unified.swift"] = unified(m5["M5Unified.swift"].decode()).encode()
    extras["FastK32.swift"] = (HERE / "FastK32.swift").read_bytes()
    for filename, pin in AUDITS.items():
        extras[Path(filename).name] = read(HERE.parent / filename, pin)
    for name, raw in extras.items():
        check(kit + name not in files, "unexpected duplicate source")
        files[kit + name] = raw
    names = " ".join('"$kit/' + name + '"' for name in sorted(extras))
    files["build.sh"] = replace(files["build.sh"].decode(), '"$kit/Oscilla.swift"',
                                names + ' "$kit/Oscilla.swift"').encode()
    changed = {k for k, v in base["output"].items() if digest(files[k]) != v}
    check(changed == {kit + "Oscilla.swift", prompt, cli, "build.sh"}, "unexpected engine change")
    manifest = dict(base, profile="fast-k32", prompts=prompts, parent_stage=K32, m5_parent=M5,
                    m5_sources=pins, audit_format="oscilla-kv-v1", output=host["hashes"](files),
                    generator={**base["generator"], **AUDITS,
                               "ProjectFastK32/stage.py": digest(Path(__file__).read_bytes()),
                               "ProjectFastK32/FastK32.swift": digest(extras["FastK32.swift"])})
    return files, (json.dumps(manifest, sort_keys=True, separators=(",", ":")) + "\n").encode()


def stage(pbench, out=None):
    files, manifest = render(pbench)
    if out is not None:
        out = out.absolute()
        check(".build" in out.parent.parts and ".." not in out.parts and out.resolve() == out,
              "choose a fresh private folder below .build")
        out.mkdir(parents=True, mode=0o700)
        for name, raw in {**files, "stage.json": manifest}.items():
            dest = out / name
            dest.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
            with dest.open("xb") as f:
                os.fchmod(f.fileno(), 0o700 if name == "build.sh" else 0o600)
                f.write(raw)
    return digest(manifest)


if __name__ == "__main__":
    os.umask(0o077)
    p = ArgumentParser(description=__doc__)
    p.add_argument("--pbench", required=True, type=Path)
    p.add_argument("--out", type=Path, help="Omit for an in-memory dry run")
    opts = p.parse_args()
    print(stage(opts.pbench, opts.out))
