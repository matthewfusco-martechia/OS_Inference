// EXP-0022 / EXP-0025 probe jobs, shared by the Mac runner (BaselineBench --api probe) and the iPhone app
// (Apps/OscillaBenchiOS/gen_project.py compiles this same file into the app). Definitions:
// experiments/EXP-0022/HARNESS_NOTES.md. Keep the two in sync.
//
// Self-contained on purpose: no runner globals (opts, now, variant ...), no UIKit/AppKit. The host supplies
// device state (thermal, battery, footprint, available memory) and a sink for interim records through
// ProbeHost. Every function takes the job's trial object ([String: Any], decoded from JSON) and returns
// one JSON-able dictionary.
//
// Probe types ("type" field of a trial object):
//   width      EXP-0022 main arm: M-token forward on a C-position cache, logits of all M rows evaluated.
//   head       EXP-0022 added arm: the model's own output head on M rows of fixed pseudo-random hidden states.
//   stream     EXP-0025 P1: GPU read (sum) and read+write (x + 1) over large float32 buffers.
//   qmv        EXP-0025 P2: one-row (or M-row) quantized matmul over synthetic MLX-quantized matrices.
//   chain      EXP-0025 P3: the same quantized matvecs, independent vs a dependent chain.
//   sustained  EXP-0025 P4: back-to-back greedy generations for a fixed duration, a record every interval.
//   spec       EXP-0029: speculative decoding arms (SpecCore.swift).
import CryptoKit
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

let probeTypes: Set<String> = ["width", "head", "stream", "qmv", "chain", "sustained", "spec"]
let probeTypesNeedingModel: Set<String> = ["width", "head", "sustained", "spec"]
let probeCoreVersion = "probecore/1"

struct ProbeHost {
    /// thermal_state, low_power_mode, battery_level, battery_state, os_proc_available_memory, phys_footprint
    /// (and whatever else the host can read cheaply). Called at the start and end of every probe, and per
    /// interval by `sustained`.
    var state: () -> [String: Any]
    /// Bytes the process may still allocate (iOS os_proc_available_memory), nil where unknown (macOS).
    var availableMemory: () -> Int?
    /// Interim records (sustained intervals). The host persists them as they arrive.
    var emit: ([String: Any]) -> Void
    var log: (String) -> Void
    /// Called from a watchdog thread when a probe exceeds its wall-clock budget (stream only); the host writes the
    /// record and finishes the job, because the probe thread may stay blocked.
    var timedOut: ([String: Any]) -> Void = { _ in }
}

enum ProbeError: Error, CustomStringConvertible {
    case bad(String)
    var description: String { if case .bad(let s) = self { return s }; return "probe error" }
}

// MARK: - small helpers

@inline(__always) func probeNow() -> UInt64 { DispatchTime.now().uptimeNanoseconds }
func probeSecs(_ a: UInt64, _ b: UInt64) -> Double { Double(b &- a) / 1e9 }

func pInt(_ p: [String: Any], _ k: String, _ d: Int) -> Int { (p[k] as? NSNumber)?.intValue ?? d }
func pDouble(_ p: [String: Any], _ k: String, _ d: Double) -> Double { (p[k] as? NSNumber)?.doubleValue ?? d }
func pString(_ p: [String: Any], _ k: String, _ d: String) -> String { p[k] as? String ?? d }
func pBool(_ p: [String: Any], _ k: String, _ d: Bool) -> Bool { (p[k] as? NSNumber)?.boolValue ?? d }
func pInts(_ p: [String: Any], _ k: String, _ d: [Int]) -> [Int] {
    (p[k] as? [Any])?.compactMap { ($0 as? NSNumber)?.intValue } ?? d
}

func probeMedian(_ xs: [Double]) -> Double? {
    let v = xs.sorted()
    guard !v.isEmpty else { return nil }
    return v.count % 2 == 1 ? v[v.count / 2] : (v[v.count / 2 - 1] + v[v.count / 2]) / 2
}

func probeSHA256Ints(_ xs: [Int]) -> String {
    let s = xs.map(String.init).joined(separator: ",")
    return SHA256.hash(data: Data(s.utf8)).map { String(format: "%02x", $0) }.joined()
}

func probeSHA256(_ x: MLXArray) -> String {
    SHA256.hash(data: x.asData(access: .copy).data).map { String(format: "%02x", $0) }.joined()
}

/// Default prompt source shared with the iterator trials: token i = (i*7919+13) % 20000 + 1000.
func probeDefaultIds(_ n: Int) -> [Int32] { (0 ..< n).map { Int32(($0 * 7919 + 13) % 20000 + 1000) } }

func probeDTypeName(_ d: DType) -> String { "\(d)" }

func probeMLXEnv() -> [String: String] {
    ProcessInfo.processInfo.environment.filter { $0.key.hasPrefix("MLX_") }
}

/// Common header: type, the raw trial parameters, host state at start; `finish` adds state at end.
func probeHeader(_ type: String, _ p: [String: Any], _ host: ProbeHost) -> [String: Any] {
    [
        "probe": type, "probe_core": probeCoreVersion, "params": p, "state_start": host.state(),
        "mlx_env": probeMLXEnv(), "mlx_active_memory_start": Memory.activeMemory,
    ]
}

func probeFinish(_ r: inout [String: Any], _ host: ProbeHost) {
    r["state_end"] = host.state()
    r["mlx_active_memory_end"] = Memory.activeMemory
    r["mlx_peak_memory_end"] = Memory.peakMemory
    r["mlx_cache_memory_end"] = Memory.cacheMemory
}

func probeRun(
    _ p: [String: Any], model: ModelContext?, host: ProbeHost
) throws -> [String: Any] {
    let type = pString(p, "type", "")
    switch type {
    case "width": return try probeWidth(p, context: try need(model, type), host: host)
    case "head": return try probeHead(p, context: try need(model, type), host: host)
    case "stream": return try probeStream(p, host: host)
    case "qmv": return try probeQMV(p, host: host)
    case "chain": return try probeChain(p, host: host)
    case "sustained": return try probeSustained(p, context: try need(model, type), host: host)
    case "spec": return try probeSpec(p, context: try need(model, type), host: host)  // EXP-0029, SpecCore.swift
    default: throw ProbeError.bad("unknown probe type '\(type)'")
    }
}

private func need(_ m: ModelContext?, _ t: String) throws -> ModelContext {
    guard let m else { throw ProbeError.bad("probe \(t) needs a model") }
    return m
}

// MARK: - logits comparison (reference = one-row forwards)

/// ref, other: [M, V]. KL(softmax(ref) || softmax(other)) per row in nats, float32.
func probeCompareLogits(ref: MLXArray, other: MLXArray) -> [String: Any] {
    let a = ref.asType(.float32)
    let b = other.asType(.float32)
    let la = logSoftmax(a, axis: -1)
    let lb = logSoftmax(b, axis: -1)
    let kl = (exp(la) * (la - lb)).sum(axis: -1).asArray(Float.self)
    let maxAbsRow = MLX.abs(a - b).max(axis: -1).asArray(Float.self)
    let argA = a.argMax(axis: -1).asArray(Int32.self)
    let argB = b.argMax(axis: -1).asArray(Int32.self)
    let top2 = sorted(a, axis: -1)[0..., (-2)...].asArray(Float.self)
    var flips: [[String: Any]] = []
    var gaps: [Double] = []
    for i in 0 ..< argA.count {
        let gap = Double(top2[2 * i + 1] - top2[2 * i])
        gaps.append(gap)
        if argA[i] != argB[i] {
            flips.append([
                "row": i, "ref_top1": Int(argA[i]), "wide_top1": Int(argB[i]), "ref_top2_gap": gap,
            ])
        }
    }
    let refHash = probeSHA256(ref)
    let otherHash = probeSHA256(other)
    return [
        "bit_identical": refHash == otherHash && ref.dtype == other.dtype,
        "logits_dtype": probeDTypeName(ref.dtype),
        "max_abs_diff": Double(maxAbsRow.max() ?? 0),
        "max_abs_diff_per_row": maxAbsRow.map(Double.init),
        "kl_mean": Double(kl.reduce(0, +)) / Double(max(1, kl.count)),
        "kl_max": Double(kl.max() ?? 0),
        "kl_per_row": kl.map(Double.init),
        "top1_flips": flips.count,
        "flips": flips,
        "ref_top2_gap_per_row": gaps,
        "ref_sha256": refHash,
        "wide_sha256": otherHash,
    ]
}

// MARK: - width (EXP-0022)

func probeCacheOffsets(_ cache: [KVCache]) -> [Int] { cache.map { $0.offset } }

func probeTrim(_ cache: [KVCache], _ n: Int) throws {
    for c in cache {
        guard c.isTrimmable else { throw ProbeError.bad("cache \(type(of: c)) is not trimmable") }
        let t = c.trim(n)
        guard t == n else { throw ProbeError.bad("trim returned \(t), wanted \(n)") }
    }
}

/// Untimed base cache: forwards ids in chunks of `step` (eval(cache) after each), so the cache holds ids.count
/// positions. Chunks: ceil(C/step), the last one shorter.
func probeBuildBase(_ model: any LanguageModel, _ ids: [Int32], step: Int) throws -> ([KVCache], [Int]) {
    let cache = try model.newCache(parameters: nil)
    var chunks: [Int] = []
    var i = 0
    while i < ids.count {
        let j = min(ids.count, i + step)
        _ = model(LMInput.Text(tokens: MLXArray(Array(ids[i ..< j]))[.newAxis]), cache: cache, state: nil)
        eval(cache)
        chunks.append(j - i)
        i = j
    }
    return (cache, chunks)
}

/// One timed unit: forward ids (1 x M) into the cache, evaluate the logits of all M rows and the cache.
@inline(__always) func probeForward(_ model: any LanguageModel, _ ids: MLXArray, _ cache: [KVCache]) -> MLXArray {
    let logits = model(LMInput.Text(tokens: ids), cache: cache, state: nil).logits
    eval([logits] + cache.flatMap { $0.innerState() })
    return logits
}

func probeWidth(_ p: [String: Any], context: ModelContext, host: ProbeHost) throws -> [String: Any] {
    var r = probeHeader("width", p, host)
    let model = context.model
    let C = pInt(p, "cache_len", 512)
    let widths = pInts(p, "widths", [1, 2, 3, 4, 5, 6, 8, 10, 11, 12, 13, 16, 32, 33])
    let reps = pInt(p, "reps", 10)
    let warm = pInt(p, "warmup_reps", 3)
    let step = pInt(p, "prefill_step", 512)
    let correctness = pBool(p, "correctness", true)
    let clearPerM = pBool(p, "clear_cache_per_width", true)
    guard C >= 1, !widths.isEmpty, widths.allSatisfy({ $0 >= 1 }), reps >= 1, warm >= 0 else {
        throw ProbeError.bad("width: bad parameters")
    }
    let maxM = widths.max()!
    let ids = probeDefaultIds(C + maxM)
    let base = Array(ids[0 ..< C])
    host.log("width: building base cache of \(C)")
    Memory.clearCache()
    let (cache, chunks) = try probeBuildBase(model, base, step: step)
    let offsetBase = probeCacheOffsets(cache)
    guard Set(offsetBase) == [C] else { throw ProbeError.bad("base cache offsets \(Set(offsetBase)) != \(C)") }
    r["cache_len"] = C
    r["base_chunk_lengths"] = chunks
    r["base_ids_sha256"] = probeSHA256Ints(base.map(Int.init))
    r["prompt_source"] = "default:(i*7919+13)%20000+1000"
    r["cache_type"] = cache.first.map { "\(type(of: $0))" } ?? "none"
    r["cache_layers"] = cache.count
    r["reps"] = reps
    r["warmup_reps"] = warm
    r["clear_cache_per_width"] = clearPerM
    r["forward_call"] = "model(LMInput.Text(tokens: 1xM), cache:, state: nil).logits; eval([logits] + cache states)"
    r["memory_after_base"] = Memory.activeMemory

    var visits: [[String: Any]] = []
    var offsetViolations = 0
    for (vi, M) in widths.enumerated() {
        let fed = Array(ids[C ..< C + M])
        let fedArr = MLXArray(fed)[.newAxis]
        eval(fedArr)
        var v: [String: Any] = [
            "visit": vi, "M": M, "fed_ids_sha256": probeSHA256Ints((base + fed).map(Int.init)),
            "suffix_ids_sha256": probeSHA256Ints(fed.map(Int.init)),
        ]
        if clearPerM { Memory.clearCache() }
        var times: [Double] = []
        var warmTimes: [Double] = []
        for i in 0 ..< (warm + reps) {
            if i == warm { Memory.peakMemory = 0 }
            let before = probeCacheOffsets(cache)
            if Set(before) != [C] { offsetViolations += 1 }
            let t0 = probeNow()
            _ = probeForward(model, fedArr, cache)
            let t1 = probeNow()
            let after = probeCacheOffsets(cache)
            if Set(after) != [C + M] { offsetViolations += 1 }
            try probeTrim(cache, M)
            if Set(probeCacheOffsets(cache)) != [C] { offsetViolations += 1 }
            if i < warm { warmTimes.append(probeSecs(t0, t1)) } else { times.append(probeSecs(t0, t1)) }
        }
        v["wall_s"] = times
        v["warmup_wall_s"] = warmTimes
        v["wall_s_median"] = probeMedian(times) ?? NSNull()
        v["peak_mlx_memory"] = Memory.peakMemory
        v["phys_footprint_after"] = host.state()["phys_footprint"] ?? NSNull()
        if correctness {
            // Untimed: M-row logits vs M successive one-row forwards from the same base cache.
            let wide = probeForward(model, fedArr, cache)[0]  // [M, V]
            try probeTrim(cache, M)
            var rows: [MLXArray] = []
            for j in 0 ..< M {
                let l = probeForward(model, MLXArray([fed[j]])[.newAxis], cache)
                rows.append(l[0, 0])
            }
            if Set(probeCacheOffsets(cache)) != [C + M] { offsetViolations += 1 }
            try probeTrim(cache, M)
            if Set(probeCacheOffsets(cache)) != [C] { offsetViolations += 1 }
            let ref = stacked(rows, axis: 0)
            v["correctness"] = probeCompareLogits(ref: ref, other: wide)
        }
        visits.append(v)
        host.log("width: M=\(M) done")
    }
    r["visits"] = visits
    r["offset_violations"] = offsetViolations
    r["cache_offsets_end"] = Array(Set(probeCacheOffsets(cache)))
    probeFinish(&r, host)
    return r
}

// MARK: - head (EXP-0022 added arm)

/// The model's own output head: `lm_head` if present, else the (quantized) input embedding as a linear layer
/// (tied weights). Same call the model's `projectLogits` makes (Qwen3.swift:231-233 @ 0e4e170).
func probeOutputHead(_ model: any LanguageModel) throws -> (name: String, apply: (MLXArray) -> MLXArray, info: [String: Any]) {
    let m: Module = model
    let mods = Dictionary(m.namedModules(), uniquingKeysWith: { a, _ in a })
    func qinfo(_ x: Module) -> [String: Any] {
        var d: [String: Any] = ["class": "\(type(of: x))"]
        if let q = x as? any Quantized { d["bits"] = q.bits; d["group_size"] = q.groupSize; d["mode"] = "\(q.mode)" }
        for (k, a) in x.parameters().flattened() { d["param_\(k)_shape"] = a.shape; d["param_\(k)_dtype"] = "\(a.dtype)" }
        return d
    }
    if let head = mods["lm_head"] as? Linear {
        return ("lm_head", { head($0) }, qinfo(head))
    }
    if let emb = mods["model.embed_tokens"] as? Embedding {
        return ("model.embed_tokens.asLinear (tied)", { emb.asLinear($0) }, qinfo(emb))
    }
    throw ProbeError.bad("no lm_head or model.embed_tokens module")
}

func probeHead(_ p: [String: Any], context: ModelContext, host: ProbeHost) throws -> [String: Any] {
    var r = probeHeader("head", p, host)
    let rowsList = pInts(p, "rows", [1, 5, 6, 12, 13, 16])
    let reps = pInt(p, "reps", 20)
    let warm = pInt(p, "warmup_reps", 3)
    let seed = pInt(p, "seed", 22)
    let (name, apply, info) = try probeOutputHead(context.model)
    let m: Module = context.model
    guard let emb = Dictionary(m.namedModules(), uniquingKeysWith: { a, _ in a })["model.embed_tokens"] as? Embedding
    else { throw ProbeError.bad("no embedding to size the hidden state") }
    // Hidden size and activation dtype from the embedding (its scales for a quantized one).
    let hiddenDType: DType = (emb as? QuantizedEmbedding)?.scales.dtype ?? emb.weight.dtype
    let probe = emb(MLXArray([Int32(0)])[.newAxis])
    let H = probe.dim(-1)
    r["head"] = name
    r["head_info"] = info
    r["hidden_size"] = H
    r["hidden_dtype"] = probeDTypeName(hiddenDType)
    var visits: [[String: Any]] = []
    for (vi, M) in rowsList.enumerated() {
        // Fixed pseudo-random hidden states, scale like a post-norm activation; materialized before timing.
        let x = MLXRandom.normal([1, M, H], dtype: hiddenDType, key: MLXRandom.key(UInt64(seed)))
        eval(x)
        Memory.clearCache()
        var times: [Double] = []
        var warmTimes: [Double] = []
        var V = 0
        for i in 0 ..< (warm + reps) {
            if i == warm { Memory.peakMemory = 0 }
            let t0 = probeNow()
            let y = apply(x)
            eval(y)
            let t1 = probeNow()
            V = y.dim(-1)
            if i < warm { warmTimes.append(probeSecs(t0, t1)) } else { times.append(probeSecs(t0, t1)) }
        }
        let check = apply(x).asType(.float32)
        let finite = MLX.isNaN(check).any().item(Bool.self) == false
        visits.append([
            "visit": vi, "M": M, "vocab": V, "wall_s": times, "warmup_wall_s": warmTimes,
            "wall_s_median": probeMedian(times) ?? NSNull(), "peak_mlx_memory": Memory.peakMemory,
            "output_finite": finite, "output_sha256": probeSHA256(check),
        ])
        host.log("head: M=\(M) done")
    }
    r["visits"] = visits
    r["reps"] = reps
    r["warmup_reps"] = warm
    probeFinish(&r, host)
    return r
}

// MARK: - stream (EXP-0025 P1)

/// Fires `fire` once if `cancel()` was not called within `seconds` (runs on a global queue, so it still fires when the
/// probe thread is blocked inside eval). The probe itself cannot be interrupted; the host records and finishes.
final class ProbeWatchdog: @unchecked Sendable {
    private let lock = NSLock()
    private var done = false
    private(set) var fired = false
    private let fire: () -> Void
    init(seconds: Double, fire: @escaping () -> Void) {
        self.fire = fire
        DispatchQueue.global().asyncAfter(deadline: .now() + seconds) { [self] in
            lock.lock()
            let go = !done
            if go { fired = true; done = true }
            lock.unlock()
            if go { self.fire() }
        }
    }
    /// Returns false if the watchdog already fired (the caller must then not write a normal result).
    @discardableResult func cancel() -> Bool {
        lock.lock(); defer { lock.unlock() }
        if done { return !fired }
        done = true
        return true
    }
}

/// EXP-0025 P1, revision 2 (after the 1 GiB hang on the iPhone, experiments/EXP-0025 device notes):
/// - single buffers are at most `max_buffer_mb` (default 512 MiB); a size above that is measured read-only (sum)
///   over ceil(size / max_buffer_mb) distinct buffers evaluated together (`read_sum_multi`), no output buffer;
/// - read_write_add1 only for single-buffer sizes; its output is dropped and the MLX buffer cache cleared after every
///   repetition (outside the timed span), so at most input + one output exist;
/// - memory rule: every allocation step needs bytes <= `mem_fraction` (default 0.5) x os_proc_available_memory read
///   just before it (after Memory.clearCache()); otherwise that cell is skipped with the numbers;
/// - watchdog: each size has `watchdog_s` (default 120 s); if it expires the host's timedOut sink gets a record with
///   "timed_out": true and the partial results, and the probe returns that record if it ever unblocks.
func probeStream(_ p: [String: Any], host: ProbeHost) throws -> [String: Any] {
    var r = probeHeader("stream", p, host)
    let sizesMB = pInts(p, "sizes_mb", [64, 256, 512])
    let reps = pInt(p, "reps", 10)
    let warm = pInt(p, "warmup_reps", 2)
    let maxBufMB = pInt(p, "max_buffer_mb", 512)
    let memFraction = pDouble(p, "mem_fraction", 0.5)
    let watchdogS = pDouble(p, "watchdog_s", 120)
    let releaseOutput = pBool(p, "release_output_between_reps", true)
    r["stream_version"] = 2
    r["max_buffer_mb"] = maxBufMB
    r["mem_fraction"] = memFraction
    r["watchdog_s"] = watchdogS
    r["release_output_between_reps"] = releaseOutput
    final class Partial: @unchecked Sendable {
        let lock = NSLock()
        var sizes: [[String: Any]] = []
        func add(_ c: [String: Any]) { lock.lock(); sizes.append(c); lock.unlock() }
        var snapshot: [[String: Any]] { lock.lock(); defer { lock.unlock() }; return sizes }
    }
    let partial = Partial()
    let header = r
    func fits(_ bytes: Int) -> (Bool, Any) {
        guard let avail = host.availableMemory() else { return (true, NSNull()) }
        return (Double(bytes) <= memFraction * Double(avail), avail)
    }
    for mb in sizesMB {
        let bytes = mb * 1024 * 1024
        let nBuf = max(1, (mb + maxBufMB - 1) / maxBufMB)
        let perBuf = bytes / nBuf
        let n = perBuf / 4
        var cell: [String: Any] = [
            "size_mb": mb, "size_bytes": nBuf * perBuf, "buffers": nBuf, "elements_per_buffer": n, "dtype": "float32",
        ]
        Memory.clearCache()
        let (inOK, availIn) = fits(nBuf * perBuf)
        cell["available_before_alloc"] = availIn
        guard inOK else {
            cell["skipped"] = "input \(nBuf * perBuf) B > \(memFraction) x available \(availIn)"
            partial.add(cell)
            continue
        }
        let wd = ProbeWatchdog(seconds: watchdogS) {
            var t = header
            t["timed_out"] = true
            t["timed_out_size_mb"] = mb
            t["sizes"] = partial.snapshot
            t["state_at_timeout"] = host.state()
            host.timedOut(t)
        }
        // Inputs: float32 ones, materialized before any timing (Full writes every element).
        let bufs = (0 ..< nBuf).map { _ in MLXArray.ones([n], dtype: .float32) }
        eval(bufs)
        // read_sum (single buffer) or read_sum_multi (all buffers, one eval).
        var times: [Double] = []
        var ok = true
        for i in 0 ..< (warm + reps) {
            let t0 = probeNow()
            let sums = bufs.map { $0.sum() }
            eval(sums)
            let t1 = probeNow()
            if i >= warm { times.append(probeSecs(t0, t1)) }
            for s in sums where abs(Double(s.item(Float.self)) - Double(n)) > Double(n) * 1e-3 { ok = false }
        }
        let moved = Double(nBuf * perBuf)
        var med = probeMedian(times)
        cell[nBuf == 1 ? "read_sum" : "read_sum_multi"] = [
            "wall_s": times, "wall_s_median": med ?? NSNull(), "bytes_moved": Int(moved),
            "gb_per_s_median": med.map { moved / $0 / 1e9 } ?? NSNull(),
            "gb_per_s_per_rep": times.map { moved / $0 / 1e9 }, "verified": ok,
        ]
        // read_write_add1: single buffer only, with room for one output.
        if nBuf == 1 {
            let (outOK, availOut) = fits(perBuf)
            cell["available_before_output"] = availOut
            if outOK {
                times = []
                ok = true
                for i in 0 ..< (warm + reps) {
                    var y: MLXArray? = nil
                    let t0 = probeNow()
                    y = bufs[0] + 1
                    eval(y!)
                    let t1 = probeNow()
                    if i >= warm { times.append(probeSecs(t0, t1)) }
                    let idx = MLXArray([Int32(0), Int32(n / 2), Int32(n - 1)])
                    if y![idx].asArray(Float.self) != [2, 2, 2] { ok = false }
                    y = nil
                    if releaseOutput { Memory.clearCache() }
                }
                med = probeMedian(times)
                cell["read_write_add1"] = [
                    "wall_s": times, "wall_s_median": med ?? NSNull(), "bytes_moved": Int(2 * moved),
                    "gb_per_s_median": med.map { 2 * moved / $0 / 1e9 } ?? NSNull(),
                    "gb_per_s_per_rep": times.map { 2 * moved / $0 / 1e9 }, "verified": ok,
                ]
            } else {
                cell["read_write_add1"] = ["skipped": "output \(perBuf) B > \(memFraction) x available \(availOut)"]
            }
        } else {
            cell["read_write_add1"] = ["skipped": "multi-buffer size: read only"]
        }
        cell["peak_mlx_memory"] = Memory.peakMemory
        cell["phys_footprint_after"] = host.state()["phys_footprint"] ?? NSNull()
        let inTime = wd.cancel()
        partial.add(cell)
        if !inTime {
            var t = r
            t["timed_out"] = true
            t["timed_out_size_mb"] = mb
            t["sizes"] = partial.snapshot
            probeFinish(&t, host)
            return t
        }
        host.log("stream: \(mb) MB done")
    }
    Memory.clearCache()
    r["sizes"] = partial.snapshot
    r["timed_out"] = false
    r["gb_definition"] = "1e9 bytes; read_sum(_multi) moves the input bytes once, read_write_add1 moves 2 x size bytes"
    probeFinish(&r, host)
    return r
}

// MARK: - qmv / chain (EXP-0025 P2, P3)

struct ProbeQMatrix {
    let wq: MLXArray
    let scales: MLXArray
    let biases: MLXArray?
    var packedBytes: Int { wq.nbytes + scales.nbytes + (biases?.nbytes ?? 0) }
}

func probeParseShape(_ s: String) throws -> (Int, Int) {
    let parts = s.replacingOccurrences(of: "->", with: "x").split(separator: "x").compactMap { Int($0) }
    guard parts.count == 2 else { throw ProbeError.bad("bad shape '\(s)' (want IN->OUT)") }
    return (parts[0], parts[1])
}

/// One float matrix [out, in] quantized with MLX, then `count` distinct copies (wq + i wraps in uint32;
/// scales and biases shifted by a tiny i-dependent amount) so every copy is its own buffer.
func probeMakeMatrices(
    inDim: Int, outDim: Int, bits: Int, group: Int, count: Int, dtype: DType, seed: Int
) -> (mats: [ProbeQMatrix], dequantMaxAbs: Double) {
    let w = MLXRandom.normal([outDim, inDim], dtype: dtype, scale: 0.02, key: MLXRandom.key(UInt64(seed)))
    let (wq0, s0, b0) = quantized(w, groupSize: group, bits: bits)
    eval(wq0, s0)
    if let b0 { eval(b0) }
    // Quantization sanity (untimed): dequantize and compare with the float matrix.
    let deq = dequantized(wq0, scales: s0, biases: b0, groupSize: group, bits: bits)
    let err = Double(MLX.abs(deq.asType(.float32) - w.asType(.float32)).max().item(Float.self))
    var mats = [ProbeQMatrix(wq: wq0, scales: s0, biases: b0)]
    for i in 1 ..< max(1, count) {
        let wq = wq0 + MLXArray(UInt32(i &* 2_654_435_761 & 0xffff_ffff))
        let eps = MLXArray(Float(i) * 1e-6).asType(s0.dtype)
        let s = s0 + eps
        let b = b0.map { $0 + eps }
        eval(wq, s)
        if let b { eval(b) }
        mats.append(ProbeQMatrix(wq: wq, scales: s, biases: b))
    }
    return (mats, err)
}

func probeQMV(_ p: [String: Any], host: ProbeHost) throws -> [String: Any] {
    var r = probeHeader("qmv", p, host)
    let shapes = (p["shapes"] as? [String]) ?? ["1024->3072", "3072->1024", "2048->6144", "1024->151936"]
    let configs = (p["configs"] as? [[String: Any]])
        ?? [[2, 64], [3, 64], [4, 64], [8, 64], [4, 128]].map { ["bits": $0[0], "group_size": $0[1]] }
    let targetMB = pInt(p, "target_mb", 512)
    let memFraction = pDouble(p, "max_memory_fraction", 0.5)
    let rows = pInt(p, "rows", 1)
    let reps = pInt(p, "reps", 10)
    let warm = pInt(p, "warmup_reps", 2)
    let dtype: DType = pString(p, "dtype", "bfloat16") == "float16" ? .float16 : .bfloat16
    var cells: [[String: Any]] = []
    for shape in shapes {
        let (inDim, outDim) = try probeParseShape(shape)
        for cfg in configs {
            let bits = pInt(cfg, "bits", 4)
            let group = pInt(cfg, "group_size", 64)
            Memory.clearCache()
            // Bytes per matrix from the packed layout: out*in*bits/8 + 2 * out*(in/group) * sizeof(dtype).
            let perMatrix = outDim * inDim * bits / 8 + 2 * outDim * (inDim / group) * dtype.size
            var count = max(1, (targetMB * 1024 * 1024 + perMatrix - 1) / perMatrix)
            var limitedBy = "target_mb"
            if let avail = host.availableMemory() {
                // Float source matrix for quantization is transient: count it once.
                let budget = Int(Double(avail) * memFraction) - outDim * inDim * dtype.size
                let fit = max(1, budget / perMatrix)
                if fit < count { count = fit; limitedBy = "available_memory" }
            }
            let (mats, deqErr) = probeMakeMatrices(
                inDim: inDim, outDim: outDim, bits: bits, group: group, count: count, dtype: dtype,
                seed: 1000 + inDim + outDim)
            let x = MLXRandom.normal([rows, inDim], dtype: dtype, key: MLXRandom.key(7))
            eval(x)
            let packed = mats.reduce(0) { $0 + $1.packedBytes }
            Memory.peakMemory = 0
            var times: [Double] = []
            var checksum: Double = .nan
            for i in 0 ..< (warm + reps) {
                let t0 = probeNow()
                let ys = mats.map {
                    quantizedMM(x, $0.wq, scales: $0.scales, biases: $0.biases, transpose: true,
                                    groupSize: group, bits: bits)
                }
                eval(ys)
                let t1 = probeNow()
                if i >= warm { times.append(probeSecs(t0, t1)) }
                if i == warm + reps - 1 {
                    checksum = Double(ys.map { $0.asType(.float32).sum() }.reduce(MLXArray(Float(0)), +).item(Float.self))
                }
            }
            // Correctness (untimed): first matrix vs dequantize + matmul.
            let ref = matmul(x, dequantized(mats[0].wq, scales: mats[0].scales, biases: mats[0].biases,
                                            groupSize: group, bits: bits).T)
            let got = quantizedMM(x, mats[0].wq, scales: mats[0].scales, biases: mats[0].biases,
                                      transpose: true, groupSize: group, bits: bits)
            let relErr = Double((MLX.abs(ref.asType(.float32) - got.asType(.float32)).max()
                / (MLX.abs(ref.asType(.float32)).max() + 1e-12)).item(Float.self))
            let params = Double(mats.count) * Double(inDim) * Double(outDim)
            let med = probeMedian(times)
            cells.append([
                "shape": shape, "in": inDim, "out": outDim, "bits": bits, "group_size": group, "rows": rows,
                "dtype": probeDTypeName(dtype), "matrices": mats.count, "matrices_limited_by": limitedBy,
                "packed_bytes_per_matrix": mats[0].packedBytes, "packed_bytes_touched": packed,
                "parameters_touched": Int(params), "wall_s": times, "wall_s_median": med ?? NSNull(),
                "gb_per_s_median": med.map { Double(packed) / $0 / 1e9 } ?? NSNull(),
                "ns_per_param_median": med.map { $0 / params * 1e9 } ?? NSNull(),
                "ms_per_gb_4bit_equiv_median": med.map { $0 * 1e3 / (params * 0.5 / 1e9) } ?? NSNull(),
                "output_checksum": checksum.isFinite ? checksum : NSNull(),
                "quantize_dequant_max_abs_err": deqErr, "qmm_vs_dequant_matmul_rel_err": relErr,
                "peak_mlx_memory": Memory.peakMemory,
            ])
            host.log("qmv: \(shape) b\(bits) g\(group) x\(mats.count) done")
        }
    }
    Memory.clearCache()
    r["cells"] = cells
    r["reps"] = reps
    r["warmup_reps"] = warm
    probeFinish(&r, host)
    return r
}

func probeChain(_ p: [String: Any], host: ProbeHost) throws -> [String: Any] {
    var r = probeHeader("chain", p, host)
    // Alternating up/down projections so each output has the next matrix's input size.
    let shapes = (p["shapes"] as? [String]) ?? ["1024->3072", "3072->1024"]
    let calls = pInt(p, "calls", 112)
    let bits = pInt(p, "bits", 4)
    let group = pInt(p, "group_size", 64)
    let reps = pInt(p, "reps", 20)
    let warm = pInt(p, "warmup_reps", 3)
    let dtype: DType = pString(p, "dtype", "bfloat16") == "float16" ? .float16 : .bfloat16
    let dims = try shapes.map(probeParseShape)
    for i in dims.indices where dims[i].1 != dims[(i + 1) % dims.count].0 {
        throw ProbeError.bad("chain: shapes must close a cycle (out of one = in of the next)")
    }
    guard calls % dims.count == 0 else { throw ProbeError.bad("chain: calls must be a multiple of shapes") }
    Memory.clearCache()
    var mats: [ProbeQMatrix] = []
    var callDims: [(Int, Int)] = []
    for c in 0 ..< calls {
        let (i, o) = dims[c % dims.count]
        mats.append(probeMakeMatrices(inDim: i, outDim: o, bits: bits, group: group, count: 1, dtype: dtype,
                                      seed: 5000 + c).mats[0])
        callDims.append((i, o))
    }
    let inputs = dims.map { MLXRandom.normal([1, $0.0], dtype: dtype, key: MLXRandom.key(UInt64(9 + $0.0))) }
    eval(inputs)
    func qmm(_ x: MLXArray, _ m: ProbeQMatrix) -> MLXArray {
        quantizedMM(x, m.wq, scales: m.scales, biases: m.biases, transpose: true, groupSize: group, bits: bits)
    }
    // Both arms: one quantized matmul + one tanh per call (the "cheap shape-preserving step"), one eval at the end.
    func independent() -> MLXArray {
        let outs = (0 ..< calls).map { tanh(qmm(inputs[$0 % dims.count], mats[$0])) }
        let y = concatenated(outs.map { $0.reshaped(-1) })
        eval(y)
        return y
    }
    func dependent() -> MLXArray {
        var x = inputs[0]
        for c in 0 ..< calls { x = tanh(qmm(x, mats[c])) }
        eval(x)
        return x
    }
    var ind: [Double] = []
    var dep: [Double] = []
    for i in 0 ..< (warm + reps) {
        // Alternate which arm goes first (ABBA within the launch).
        let order = i % 2 == 0 ? ["independent", "dependent"] : ["dependent", "independent"]
        for a in order {
            let t0 = probeNow()
            _ = a == "independent" ? independent() : dependent()
            let t1 = probeNow()
            if i >= warm { if a == "independent" { ind.append(probeSecs(t0, t1)) } else { dep.append(probeSecs(t0, t1)) } }
        }
    }
    let dOut = dependent().asType(.float32)
    let iOut = independent().asType(.float32)
    let mi = probeMedian(ind)
    let md = probeMedian(dep)
    r["calls"] = calls
    r["shapes"] = shapes
    r["bits"] = bits
    r["group_size"] = group
    r["dtype"] = probeDTypeName(dtype)
    r["packed_bytes_touched"] = mats.reduce(0) { $0 + $1.packedBytes }
    r["independent_wall_s"] = ind
    r["dependent_wall_s"] = dep
    r["independent_wall_s_median"] = mi ?? NSNull()
    r["dependent_wall_s_median"] = md ?? NSNull()
    r["dependent_minus_independent_us_per_call_median"] =
        (mi != nil && md != nil) ? (md! - mi!) / Double(calls) * 1e6 : NSNull()
    r["dependent_output_finite"] = !MLX.isNaN(dOut).any().item(Bool.self)
    r["independent_output_finite"] = !MLX.isNaN(iOut).any().item(Bool.self)
    r["dispatches_per_call"] = 2
    Memory.clearCache()
    probeFinish(&r, host)
    return r
}

// MARK: - sustained (EXP-0025 P4)

func probeSustained(_ p: [String: Any], context: ModelContext, host: ProbeHost) throws -> [String: Any] {
    var r = probeHeader("sustained", p, host)
    let duration = pDouble(p, "duration_s", 600)
    let interval = pDouble(p, "interval_s", 10)
    let promptLen = pInt(p, "prompt_len", 512)
    let genLen = pInt(p, "gen_len", 256)
    let step = pInt(p, "prefill_step", 512)
    let prompt = probeDefaultIds(promptLen)
    let tStart = probeNow()
    var tIntervalStart = tStart
    var tokensInInterval = 0
    var firstTokensInInterval = 0
    var generations = 0
    var totalTokens = 0
    var intervals: [[String: Any]] = []
    var outHashes: Set<String> = []
    func flush(_ tEnd: UInt64) {
        let dt = probeSecs(tIntervalStart, tEnd)
        var rec: [String: Any] = [
            "probe": "sustained", "interval_index": intervals.count,
            "t_start_s": probeSecs(tStart, tIntervalStart), "t_end_s": probeSecs(tStart, tEnd),
            "interval_s": dt, "tokens": tokensInInterval, "tok_per_s": Double(tokensInInterval) / dt,
            "first_tokens_in_interval": firstTokensInInterval, "generations_started_total": generations,
        ]
        for (k, v) in host.state() { rec[k] = v }
        intervals.append(rec)
        host.emit(rec)
        tIntervalStart = tEnd
        tokensInInterval = 0
        firstTokensInInterval = 0
    }
    // EXP-0026/0027: optional "kv_scheme" ("stock" or an upstream kvScheme name). Absent = the original
    // iterator init (plan disabled), unchanged. Present = TokenIterator(parameters:), the path a kvScheme user takes.
    let kvScheme = p["kv_scheme"] as? String
    var kvFirst: [String: Any]? = nil
    var genDetail: [[String: Any]] = []
    outer: while probeSecs(tStart, probeNow()) < duration {
        generations += 1
        var ids: [Int] = []
        let tGen0 = probeNow()
        var it: TokenIterator
        if let kvScheme {
            it = try TokenIterator(
                input: LMInput(tokens: MLXArray(prompt)), model: context.model, cache: nil,
                parameters: try kvParameters(
                    scheme: kvScheme, maxTokens: genLen,
                    prefill: PrefillParameters(stepSize: step, chunking: .balanced)))
        } else {
            it = try TokenIterator(
                input: LMInput(tokens: MLXArray(prompt)), model: context.model, cache: nil, processor: nil,
                sampler: ArgMaxSampler(), prefill: PrefillParameters(stepSize: step, chunking: .balanced),
                maxTokens: genLen)
        }
        var tFirst: UInt64? = nil
        defer {
            genDetail.append([
                "generation": generations - 1, "t_start_s": probeSecs(tStart, tGen0),
                "ttft_s": tFirst.map { probeSecs(tGen0, $0) as Any } ?? NSNull(),
                "end_to_end_s": probeSecs(tGen0, probeNow()), "tokens": ids.count,
                "complete": ids.count == genLen, "output_tokens_sha256": probeSHA256Ints(ids),
            ])
        }
        while let tok = it.next() {
            if tFirst == nil { tFirst = probeNow() }
            if kvScheme != nil && kvFirst == nil && ids.count == 1 {
                kvFirst = kvIteratorCache(it).map(kvReadback)  // after the first decode step (compressed if lazy)
            }
            ids.append(tok)
            tokensInInterval += 1
            totalTokens += 1
            if ids.count == 1 { firstTokensInInterval += 1 }
            let t = probeNow()
            if probeSecs(tIntervalStart, t) >= interval { flush(t) }
            if probeSecs(tStart, t) >= duration { break outer }
        }
        outHashes.insert(probeSHA256Ints(ids))
    }
    if tokensInInterval > 0 { flush(probeNow()) }
    r["generations_detail"] = genDetail
    r["kv_scheme_requested"] = kvScheme ?? NSNull()
    if let kvFirst {
        r["kv_cache_first_generation"] = kvFirst
        r["kv_scheme_in_effect"] = kvSchemeInEffect(kvFirst)
        r["traffic_weight_bytes"] = kvWeightBytes(context.model)
    }
    r["duration_s"] = duration
    r["interval_s"] = interval
    r["prompt_len"] = promptLen
    r["gen_len"] = genLen
    r["prefill_step"] = step
    r["prefill_chunking"] = "balanced"
    r["sampler"] = "ArgMaxSampler"
    r["generations"] = generations
    r["tokens_total"] = totalTokens
    r["intervals"] = intervals
    // Greedy from the same prompt: every complete generation must give the same tokens.
    r["distinct_output_hashes"] = outHashes.count
    r["tok_per_s_definition"] =
        "all tokens produced in the interval / interval wall time; includes prefill of generations started in it"
    probeFinish(&r, host)
    return r
}

/// Non-finite doubles become null (JSONSerialization raises on NaN/inf); recurses into arrays and objects.
func probeJSONSafe(_ x: Any) -> Any {
    switch x {
    case let n as NSNumber: return n.doubleValue.isFinite ? n : NSNull()  // Bool, Int, Double alike
    case let a as [Any]: return a.map(probeJSONSafe)
    case let o as [String: Any]: return o.mapValues(probeJSONSafe)
    default: return x
    }
}
