"""Stage the extended packed M5 Pro trial from pbench's original session sources.

In pbench, after m5_more.py has staged packedmore/, run

    python3 -I -B -S "$SRC/m5_extended.py" .
    bash buildm5extended.sh m5extended
    bash buildm5extendeddiag.sh m5extendeddiag

Set OS_M5_EXTENDED to seven comma-separated modes in gate, up, down, Q, O, K,
V order. Gate and up use naxlocal64. Each remaining entry is packed (original
MLX), nax64, naxvec64 or naxlocal64. A fresh 8192 or 32704 token probe with
--kv-bits 4 --max-tokens 64 emits M5MORE followed by the CSV, calls and tails.
The diagnostic binary adds the original active-cache digest.
"""
from pathlib import Path
import runpy
import sys


base = runpy.run_path(str(Path(__file__).resolve().with_name("m5_speed.py")))
change = base["change"]


PROJECTIONS = r'''
// Serial session state. The wrappers retain their original packed weights.
fileprivate final class M5ExtendedState {
    var csv = ""
    var slots = 0
    var rows = 0
    var chunks = 0
    var counts = [Int]()
    var tails = [Int]()
    var unexpected = false

    func begin(_ length: Int) {
        counts = Array(repeating: 0, count: slots)
        tails = Array(repeating: 0, count: slots)
        unexpected = false
        chunks = length == 8192 ? 4 : 16
        rows = length == 8192 ? 2048 : 2044
    }

    func finish(_ remaining: Int) throws {
        rows = 0
        let total = counts.reduce(0, +), tailCount = tails.reduce(0, +)
        guard !unexpected, remaining == 1, slots > 0,
              counts.allSatisfy({ $0 == chunks }), tails.allSatisfy({ $0 == 1 }),
              total == slots * chunks, tailCount == slots else {
            throw EngineError("Unexpected M5 projection schedule \(total) \(tailCount)")
        }
        let tag = "M5MORE \(csv) \(total) \(tailCount)\n"
        FileHandle.standardError.write(Data(tag.utf8))
    }
}

private final class M5ExtendedProjection: QuantizedLinear {
    private var schedule: M5ExtendedState?
    private var slot = 0
    private var inputWidth = 0
    private var variant = ""

    override func callAsFunction(_ x: MLXArray) -> MLXArray {
        guard let schedule, schedule.rows > 0 else { return super.callAsFunction(x) }
        let last = schedule.counts[slot] == schedule.chunks - 1
        let m = schedule.rows - (last ? 1 : 0)
        guard x.dtype == .bfloat16, x.shape == [1, m, inputWidth], let offset = biases else {
            schedule.unexpected = true
            return super.callAsFunction(x)
        }
        schedule.counts[slot] += 1
        if last { schedule.tails[slot] += 1 }
        return M5Packed.run(variant, x, weight, scales, offset)
    }

    static func install(in model: any LanguageModel, schedule: M5ExtendedState, csv: String) throws {
        let roles = [
            ("mlp", "gate_proj", 5120, 17408), ("mlp", "up_proj", 5120, 17408),
            ("mlp", "down_proj", 17408, 5120),
            ("self_attn", "q_proj", 5120, 5120), ("self_attn", "o_proj", 5120, 5120),
            ("self_attn", "k_proj", 5120, 1024), ("self_attn", "v_proj", 5120, 1024)
        ]
        let modes = csv.components(separatedBy: ",")
        let allowed = ["packed", "nax64", "naxvec64", "naxlocal64"]
        guard modes.count == roles.count, modes[0] == "naxlocal64", modes[1] == "naxlocal64",
              modes.allSatisfy({ allowed.contains($0) && ($0 == "packed" || M5Packed.modes.contains($0)) })
        else { throw EngineError("Invalid OS_M5_EXTENDED modes") }

        let leaves = Dictionary(uniqueKeysWithValues: model.leafModules().flattened())
        var changes = [(String, Module)]()
        // Do not install a replacement in the final layer, even for K or V.
        for layer in 0..<39 {
            for (spec, variant) in zip(roles, modes) where variant != "packed" {
                let (block, role, k, n) = spec
                let name = "model.layers.\(layer).\(block).\(role)"
                guard let p = leaves[name] as? QuantizedLinear,
                      p.bits == 4, p.groupSize == 64, p.mode == .affine,
                      p.bias == nil, p.globalScale == nil,
                      p.weight.dtype == .uint32, p.weight.shape == [n, k / 8],
                      p.scales.dtype == .bfloat16, p.scales.shape == [n, k / 64],
                      let b = p.biases, b.dtype == .bfloat16, b.shape == p.scales.shape else {
                    throw EngineError("Unexpected affine4 Qwen projection \(name)")
                }
                let projection = M5ExtendedProjection(weight: p.weight, scales: p.scales,
                                                      biases: b, groupSize: 64, bits: 4)
                projection.schedule = schedule
                projection.slot = changes.count
                projection.inputWidth = k
                projection.variant = variant
                changes.append((name, projection))
            }
        }
        let slots = 39 * modes.filter { $0 != "packed" }.count
        guard changes.count == slots else { throw EngineError("Missing M5 projections") }
        try model.update(modules: ModuleChildren.unflattened(changes), verify: [.noUnusedKeys])
        schedule.slots = slots
        schedule.csv = csv
    }
}

'''


def stage(text):
    anchor = "/// Keeps both the C++ session"
    text = change(text, anchor, PROJECTIONS + anchor)
    text = change(text, "final class NativeHandle {", """final class NativeHandle {
    fileprivate let extended = M5ExtendedState()""")
    text = change(text, "        try model.prepare()\n", """        if CommandLine.arguments.dropFirst().first == "probe",
           let csv = ProcessInfo.processInfo.environment["OS_M5_EXTENDED"] {
            guard model is Qwen3Model, config.layers == 40, config.hidden == 5120,
                  config.intermediate == 17408, config.heads == 40, config.kv_heads == 8,
                  config.yarn_factor == 4 else { throw EngineError("Expected extended Qwen3-14B") }
            try M5ExtendedProjection.install(in: model, schedule: extended, csv: csv)
        }
        try model.prepare()
""")
    start = "        guard case .tokens(let rem) = try model.prepare("
    text = change(text, start, """        let schedule = handle.extended
        let active = !schedule.csv.isEmpty && kvBits == 4 && reused == 0 && limit == 64
            && (suffix.size == 8192 || suffix.size == 32704)
        if active { schedule.begin(suffix.size) }
        defer { schedule.rows = 0 }
""" + start)
    stop = "        let output = withPreparedCache(promptCache, lengths: rem.sequenceLengths) {"
    return change(text, stop, """        if active { try schedule.finish(rem.tokens.size) }
""" + stop)


def build(root):
    root = Path(root).resolve()
    original, more = root / "OscillaSessionKit", root / "packedmore"
    src = stage((original / "PromptReader.swift").read_text())
    audit = base["diagnostic"](src, (root / "fastnight2/audit.patch").read_text())
    script = (root / "build.sh").read_text()
    common = {"Oscilla.swift": (original / "Oscilla.swift").read_bytes(),
              "M5Packed.swift": (more / "M5Packed.swift").read_bytes(),
              "M5PackedSource.swift": (more / "M5PackedSource.swift").read_bytes()}
    if b"uint(codes_shape[0]) / 64u" not in common["M5Packed.swift"]:
        raise ValueError("Expected dynamic N/64 grid from m5_more.py")
    variants = []
    for name, code in (("m5extended", src), ("m5extendeddiag", audit)):
        folder, buildfile = root / ("source" + name), root / ("build" + name + ".sh")
        if any(p.exists() for p in (folder, buildfile, root / name)):
            raise FileExistsError("Use a fresh scratch directory for " + name)
        custom = change(script, "OscillaSessionKit/*.swift", folder.name + "/*.swift")
        custom = change(custom, "bin=$1\n", 'bin=$1\ntest "$bin" = "' + name + '"\n')
        variants.append((name, code, folder, buildfile, custom))
    for name, code, folder, buildfile, custom in variants:
        folder.mkdir()
        for filename, data in common.items():
            (folder / filename).write_bytes(data)
        (folder / "PromptReader.swift").write_text(code)
        buildfile.write_text(custom)
        print("bash", buildfile.name, name)


if __name__ == "__main__":
    build(sys.argv[1])
