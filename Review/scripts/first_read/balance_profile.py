"""Instrument the installed M5 routes in two disposable pbench copies.

    python3 -I -B -S "$SRC/balance_profile.py" .
    bash buildm5profs.sh m5profs
    bash buildm5profl.sh m5profl
    python3 -I -B -S "$SRC/balance_profile.py" --verify PROFILE.stderr

Use the same CSV as m5extended at 8192, or strict resident-fused as in
m5attnl at 32704. Keep the probe's --max-tokens 64 --kv-bits 4. Capture
stderr in a file. By default every layer before the cache-only layer is
profiled. Set BALANCE_SCOPE=sample for layers 0, 19 and 38 per chunk.

These are synchronized wall intervals on real inputs. The extra MLX
evaluations change scheduling, fusion opportunities and tensor lifetimes.
Use separate uninstrumented trials for TTFT, memory and output comparisons.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
BASE = HERE / "m5_low_stage.py"
if sha256(BASE.read_bytes()).hexdigest() != "68ac8d5b576efcccda81371a884e690409168b9252e4f6847ed6f1ffa749ac1d":
    raise ValueError("Changed parent definitions")
base = runpy.run_path(str(BASE))
PARENTS, BUILD, SHORT_READER, checked, change = (
    base[key] for key in ("PARENTS", "BUILD", "SHORT_READER", "checked", "change"))
CSV = {
    8192: "naxlocal64,naxlocal64,naxlocal64,nax64,naxlocal64,naxlocal64,naxlocal64",
    32704: "naxlocal64,naxlocal64,naxlocal64,naxlocal64,nax64,naxlocal64,naxlocal64",
}
STAGES = ("gap_ns", "qkv_ns", "attention_ns", "o_ns", "post_ns", "gate_up_ns", "activation_ns", "down_ns")


# Only the temporary diagnostic modules contain this recorder. No clocks,
# fences or buffers are added to the ordinary prompt, model or decode code.
METER = r'''import Foundation
import MLX
import MLXLMCommon

final class BalanceMeter {
    enum Step: Int { case gap, qkv, attention, output, post, gateUp, activation, down }
    private let n: Int
    private let width: Int
    private let cache: [BaseKVCache]
    private let scope: String
    private let selected: [Int]
    private let origin: UInt64
    private var previous: UInt64
    private var frame = [UInt64]()
    private var frames = [[UInt64]]()
    private var valid = true
    private var pending = [MLXArray]()

    init(_ n: Int, _ cache: [BaseKVCache], _ start: UInt64) throws {
        let mode = ProcessInfo.processInfo.environment["BALANCE_SCOPE"] ?? "full"
        guard (mode == "full" || mode == "sample"), cache.count == 40,
              MLX.Device.defaultDevice().deviceType == .gpu
        else { throw EngineError("Invalid balance profile") }
        self.n = n
        self.cache = cache
        scope = mode
        selected = mode == "sample" ? [0, 19, 38] : Array(0..<39)
        width = n == 8192 ? 2048 : 2044
        origin = start
        previous = start
        frames.reserveCapacity(selected.count * (n / width))
    }

    func sample(_ layer: Int) -> BalanceMeter? {
        layer < 39 && (scope == "full" || layer == 0 || layer == 19 || layer == 38) ? self : nil
    }

    func begin(_ layer: Int, _ chunk: Int, _ rows: Int, _ x: MLXArray) {
        guard frame.isEmpty, pending.isEmpty,
              chunk == frames.count / selected.count, layer == selected[frames.count % selected.count],
              rows == min(width, n - 1 - chunk * width), cache[layer].offset == chunk * width
        else { valid = false; return }
        frame = [UInt64(chunk), UInt64(layer), UInt64(rows)]
        mark(.gap, [x])
    }

    func mark(_ step: Step, _ arrays: [MLXArray]) {
        guard valid, step.rawValue + 3 == frame.count else { valid = false; return }
        if arrays.isEmpty {
            // Long prefill performs SwiGLU inside its gate/up kernel.
            guard n == 32704, step == .activation else { valid = false; return }
            frame.append(0)
        } else {
            eval(arrays)
            MLX.Stream.gpu.synchronize()
            let now = DispatchTime.now().uptimeNanoseconds
            frame.append(now - previous)
            previous = now
        }
        if step == .down {
            frames.append(frame)
            frame = []
        }
    }

    func attention(_ layer: Int, _ context: MLXArray) {
        guard valid, frame.count == 5, frame[1] == UInt64(layer),
              cache[layer].offset == Int(frame[0]) * width + Int(frame[2])
        else { valid = false; return }
        // Charge the physical cache write even for the first chunk, whose
        // SDPA uses the BF16 K/V without reading the new quantized rows.
        mark(.attention, [context] + cache[layer].innerState())
    }

    // m5extended installs slots in gate,up,down,q,o,k,v order. Preserve the
    // actual Qwen call order and evaluate each natural group just once.
    func before(_ slot: Int, _ chunk: Int, _ m: Int, _ x: MLXArray) {
        switch slot % 7 {
        case 3: begin(slot / 7, chunk, m, x)
        case 4: attention(slot / 7, x)
        case 0: mark(.post, [x])
        case 2: mark(.activation, [x])
        default: break
        }
    }

    func after(_ slot: Int, _ result: MLXArray) {
        guard valid else { return }
        switch slot % 7 {
        case 3, 5, 0: pending.append(result)
        case 6, 1:
            let qkv = slot % 7 == 6
            guard pending.count == (qkv ? 2 : 1) else { valid = false; return }
            pending.append(result)
            mark(qkv ? .qkv : .gateUp, pending)
            pending.removeAll(keepingCapacity: true)
        case 4: mark(.output, [result])
        case 2: mark(.down, [result])
        default: valid = false
        }
    }

    func emit(_ end: UInt64) throws {
        let keys = ["chunk", "layer", "m", "gap_ns", "qkv_ns", "attention_ns", "o_ns",
                    "post_ns", "gate_up_ns", "activation_ns", "down_ns"]
        guard valid, frame.isEmpty, pending.isEmpty, frames.count == selected.count * (n / width),
              frames.allSatisfy({ $0.count == keys.count }), end > previous
        else { throw EngineError("Incomplete balance profile") }
        let rows = frames.map { Dictionary(uniqueKeysWithValues: zip(keys, $0)) }
        let trace: [String: Any] = ["n": n, "scope": scope, "rows": rows,
                                   "tail_ns": end - previous, "total_ns": end - origin]
        var data = Data("BALANCE ".utf8)
        data.append(try JSONSerialization.data(withJSONObject: trace, options: [.sortedKeys]))
        data.append(10)
        FileHandle.standardError.write(data)
    }
}
'''


def reader(text, n):
    text = change(text, "        let native = handle.value, c = handle.config",
                  """        let profileStart = DispatchTime.now().uptimeNanoseconds
        let native = handle.value, c = handle.config""")
    text = change(text, "        let ok = withExtendedLifetime((tensors, sink)) {",
                  """        let profileEnd = DispatchTime.now().uptimeNanoseconds
        let ok = withExtendedLifetime((tensors, sink)) {""")
    text = change(text, "        success = true", """        try meter.emit(profileEnd)
        success = true""")
    if n == 32704:
        text = change(text, "        let input = LMInput(tokens: suffix)", """        guard suffix.size == 32704, M5Unified.strict, M5Unified.request == "resident-fused"
        else { throw EngineError("Expected the installed long profile") }
        let meter = try BalanceMeter(suffix.size, promptCache, profileStart)
        let input = LMInput(tokens: suffix)""")
        return change(text, "kvBits: kvBits, limit: limit) {", "kvBits: kvBits, limit: limit, meter: meter) {")
    text = change(text, "fileprivate final class M5ExtendedState {",
                  "fileprivate final class M5ExtendedState {\n    var meter: BalanceMeter?")
    text = change(text, "        if active { schedule.begin(suffix.size) }",
                  """        guard active, suffix.size == 8192, schedule.slots == 273, schedule.csv == "@CSV@"
        else { throw EngineError("Expected the installed short profile") }
        let meter = try BalanceMeter(suffix.size, promptCache, profileStart)
        schedule.meter = meter
        defer { schedule.meter = nil }
        schedule.begin(suffix.size)""".replace("@CSV@", CSV[n]))
    return change(text, "        return M5Packed.run(variant, x, weight, scales, offset)",
                  """        let meter = schedule.meter?.sample(slot / 7)
        meter?.before(slot, schedule.counts[slot] - 1, m, x)
        let result = M5Packed.run(variant, x, weight, scales, offset)
        meter?.after(slot, result)
        return result""")


def unified(text):
    text = change(text, "kvBits: Int, limit: Int) throws -> LMInput.Text?",
                  "kvBits: Int, limit: Int, meter: BalanceMeter) throws -> LMInput.Text?")
    text = change(text, "_ counts: inout Counts) {", "_ counts: inout Counts, _ meter: BalanceMeter) {")
    text = change(text, "span.count < width, &counts)", "span.count < width, &counts, meter)")
    text = change(text, "            let query = index == 39 ? nil : project(.query, x)",
                  """            let sample = meter.sample(index)
            sample?.begin(index, start / 2044, m, x)
            let query = index == 39 ? nil : project(.query, x)""")
    text = change(text, "            let value = project(.value, x)",
                  """            let value = project(.value, x)
            if let query { sample?.mark(.qkv, [query, key, value]) }""")
    text = change(text, """            let residual = hidden + project(.output, context)
            let post = block.post(residual)""",
                  """            sample?.attention(index, context)
            let projected = project(.output, context)
            sample?.mark(.output, [projected])
            let residual = hidden + projected
            let post = block.post(residual)
            sample?.mark(.post, [post])""")
    return change(text, "            hidden = residual + project(.down, active)",
                  """            sample?.mark(.gateUp, [active])
            sample?.mark(.activation, [])
            let reduced = project(.down, active)
            sample?.mark(.down, [reduced])
            hidden = residual + reduced""")


def stage(root):
    root = Path(root).resolve()
    results = root.parent / "results"
    short = json.loads(checked(results / "m5extended/plan.json", PARENTS["m5extended"]))
    long = json.loads(checked(results / "core/holdout/plan.json", PARENTS["m5attnl"]))
    if (short["settings"] != {str(n): csv for n, csv in CSV.items()}
            or long["settings"] != {"32704": "resident-fused"} or short["host"] != long["host"]):
        raise ValueError("Changed profile controls")
    outputs = {}
    large = {Path(k).name: v for k, v in long["hashes"].items() if Path(k).parent == Path("sourcem5attnl")}
    small = {k: short["hashes"][k] for k in ("M5Packed.swift", "M5PackedSource.swift")}
    if len(large) != 15 or any(large[k] != v for k, v in small.items()):
        raise ValueError("Different packed sources")
    small.update({"Oscilla.swift": large["Oscilla.swift"], "PromptReader.swift": SHORT_READER[""]})
    for parent, new, pins, n in (("m5extended", "m5profs", small, 8192), ("m5attnl", "m5profl", large, 32704)):
        src, dest = root / ("source" + parent), "source" + new
        if any((root / key).exists() for key in (dest, new, "build" + new + ".sh")):
            raise FileExistsError("Expected unused profile directory " + new)
        if {p.name for p in src.glob("*.swift")} != set(pins):
            raise ValueError("Changed source set " + parent)
        checked_binary = long["hashes"][parent + "/oscilla"]
        if sha256((root / parent / "oscilla").read_bytes()).hexdigest() != checked_binary:
            raise ValueError("Changed control " + parent)
        files = {k: checked(src / k, v) for k, v in pins.items()}
        files["BalanceMeter.swift"] = METER
        files["PromptReader.swift"] = reader(files["PromptReader.swift"], n)
        if n == 32704:
            files["M5Unified.swift"] = unified(files["M5Unified.swift"])
        outputs.update({dest + "/" + k: v for k, v in files.items()})
        script = checked(root / ("build" + parent + ".sh"), BUILD[parent])
        script = change(script, 'test "$bin" = "' + parent + '"', 'test "$bin" = "' + new + '"')
        outputs["build" + new + ".sh"] = change(script, "source" + parent + "/*.swift", dest + "/*.swift")
    for folder in ("sourcem5profs", "sourcem5profl"):
        (root / folder).mkdir()
    for key, source in outputs.items():
        with (root / key).open("xb") as f:
            f.write(source.encode())
    return dict(parents=PARENTS, staged={k: sha256(v.encode()).hexdigest() for k, v in outputs.items()})


def require(ok, label):
    if not ok:
        raise ValueError(label)


def unique(pairs):
    data = dict(pairs)
    require(len(data) == len(pairs), "Duplicate JSON field")
    return data


def validate(data, marker):
    require(type(data) is dict and set(data) == {"n", "scope", "rows", "tail_ns", "total_ns"},
            "Unexpected profile fields")
    n, scope, rows = data["n"], data["scope"], data["rows"]
    require(type(n) is int and n in CSV and scope in ("full", "sample"), "Wrong route or scope")
    expected = (["M5MORE", CSV[n], "1092", "273"] if n == 8192 else
                ["M5UNIFIED", "resident-fused", CSV[n], "3120", "195", "585", "39", "624"])
    require(marker == expected, "Wrong engine marker")
    width = 2048 if n == 8192 else 2044
    chunks = n // width
    layers = list(range(39)) if scope == "full" else [0, 19, 38]
    require(type(rows) is list and len(rows) == chunks * len(layers), "Wrong profile coverage")
    for key in ("tail_ns", "total_ns"):
        require(type(data[key]) is int and 0 < data[key] < 2**64, "Invalid " + key)
    for i, row in enumerate(rows):
        chunk, offset = divmod(i, len(layers))
        require(type(row) is dict and set(row) == {"chunk", "layer", "m", *STAGES}
                and all(type(v) is int for v in row.values()), "Malformed profile row")
        require((row["chunk"], row["layer"], row["m"]) ==
                (chunk, layers[offset], width - int(chunk == chunks-1)), "Wrong layer, chunk or tail")
        for key in STAGES:
            zero = n == 32704 and key == "activation_ns"
            require(row[key] == 0 if zero else row[key] > 0, "Invalid duration " + key)
    sums = {k: sum(r[k] for r in rows) for k in STAGES}
    sums["tail_ns"] = data["tail_ns"]
    require(sum(sums.values()) == data["total_ns"], "Intervals do not partition the measured window")
    return sums


def verify(path):
    lines = Path(path).read_text().splitlines()
    trace = [line for line in lines if line.startswith("BALANCE")]
    notes = [line.split() for line in lines if line.startswith(("M5", "WIDE", "state "))]
    require(len(trace) == len(notes) == 1 and trace[0].startswith("BALANCE "), "Incomplete profile")
    data = json.loads(trace[0][8:], object_pairs_hook=unique)
    sums = validate(data, notes[0])
    projection = ("qkv_ns", "o_ns", "gate_up_ns", "down_ns")
    buckets = {"projections_ns": sum(sums[k] for k in projection), "attention_ns": sums["attention_ns"],
               "residual_and_other_ns": sum(sums[k] for k in ("post_ns", "activation_ns", "gap_ns", "tail_ns"))}
    return dict(diagnostic=True, n=data["n"], scope=data["scope"], marker=notes[0],
                total_ns=data["total_ns"], sums=sums, buckets=buckets, rows=data["rows"],
                interpretation="Synchronized wall intervals include graph construction, launches and waits. "
                               "Attention includes Q/K norms, RoPE, cache writes and layout. "
                               "Long gate/up includes SwiGLU. Gaps include residuals, pre-norms and any unsampled layers. "
                               "The tail ends at native generation handoff. Added fences perturb scheduling and memory.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    print(json.dumps((verify if args.verify else stage)(args.path), indent=2, allow_nan=False))
