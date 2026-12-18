// EXP-0016: --api prefill. Measures prefill only (and a suffix prefill onto a built cache).
// Definitions are in experiments/EXP-0016/HARNESS_NOTES.md; keep the two in sync.
//
// Per repetition (fresh cache, Memory.clearCache, peak reset):
//   full mode   (--suffix-len 0, default): ids = first --prompt-len ids of the prompt source.
//     t0 -> upstream `model.prepare(ids, prefill:)` (LLMModel.swift:25-60 @ 0e4e170: chunks ids[0..<L-1],
//           asyncEval(cache) per chunk, one eval(cache)) -> if prepare left r > 1 tokens (.remainder / .unchunked /
//           L <= step) the runner forwards the first r-1 of them in ONE forward and eval(cache)
//     t1 = prefill_s end: cache holds exactly L-1 positions, all evaluated.
//     then nextTokenLogits on the last token, argmax, .item()  -> t2. ttft_s = t2 - t0.
//   suffix mode (--suffix-len n > 0): untimed: prefill ids[0..<base] (base = --suffix-base, default 4096) with the
//     same prepare call + 1-token forward, eval. Timed: one forward of ids[base..<base+n] into the cache, eval(cache)
//     (logits of that forward are never evaluated, so the LM head does not run) -> suffix_s.
//   Separately per repetition (full mode only): ttft_iterator_s = upstream TokenIterator(init..first next()), the
//     same definition as --api iterator's ttft_s, on a fresh cache.
// Untimed per process: sha256 of the cache contents (keys/values trimmed to offset, as float32) after the first
// measured repetition, and greedy output tokens (--gen-len) continued from that repetition.
import CryptoKit
import Foundation
import MLX
import MLXLLM
import MLXLMCommon

final class ChunkRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private var marks: [Int] = []
    func add(_ processed: Int) { lock.lock(); marks.append(processed); lock.unlock() }
    func reset() { lock.lock(); marks = []; lock.unlock() }
    var processedMarks: [Int] { lock.lock(); defer { lock.unlock() }; return marks }
}

struct PrefillModeOptions {
    var reps = 5
    var warmupReps = 1
    var suffixLen = 0
    var suffixBase = 4096
    var kvStep: Int? = nil  // diagnostic: KVCacheSimple.step (upstream 256)
    var iteratorTTFT = true

    init(_ raw: [String: String]) {
        func int(_ k: String) -> Int? { raw[k].map { Int($0) ?? { usage() }() } }
        reps = int("--reps") ?? reps
        warmupReps = int("--warmup-reps") ?? warmupReps
        suffixLen = int("--suffix-len") ?? suffixLen
        suffixBase = int("--suffix-base") ?? suffixBase
        kvStep = int("--kv-step")
        if let v = raw["--iterator-ttft"] { iteratorTTFT = v == "on" }
        if reps < 1 || warmupReps < 0 || suffixLen < 0 || suffixBase < 2 || (kvStep ?? 1) < 1 { usage() }
    }
}

func sha256Ints(_ xs: [Int]) -> String {
    sha256Hex(xs.map(String.init).joined(separator: ","))
}

/// sha256 over every layer's keys then values, trimmed to offset, as contiguous float32 (bf16 -> f32 is exact).
/// Same byte stream as bench/oscilla_bench.py `cache_sha256`.
func cacheSHA256(_ cache: [KVCache]) -> String {
    var h = SHA256()
    for c in cache {
        for a in c.state {
            let f = a.asType(.float32).asArray(Float.self)
            f.withUnsafeBytes { h.update(bufferPointer: $0) }
        }
    }
    return h.finalize().map { String(format: "%02x", $0) }.joined()
}

func cacheCapacity(_ cache: [KVCache]) -> Int? {
    (cache.first?.innerState().first).map { $0.dim(2) }
}

func runPrefillTrial(
    context: ModelContext, prompt allIds: [Int32], loadS: Double
) throws -> [String: Any] {
    let po = PrefillModeOptions(opts.prefillOpts)
    let model = context.model
    let suffix = po.suffixLen > 0
    let needed = suffix ? po.suffixBase + po.suffixLen : opts.promptLen
    guard allIds.count >= needed else {
        return ["error": "prompt source has \(allIds.count) ids, need \(needed)"]
    }
    // Full mode feeds ids[0..<L]; suffix mode feeds base ids then suffix ids. fed_ids_sha256 covers exactly those.
    let fed = Array(allIds[0 ..< needed])
    let rec = ChunkRecorder()
    let prefill = PrefillParameters(
        stepSize: opts.prefillStep, chunking: chunking, progress: { p, _ in rec.add(p) })

    func newCache() throws -> [KVCache] {
        let c = try model.newCache(parameters: nil)
        if let s = po.kvStep { for x in c { (x as? KVCacheSimple)?.step = s } }
        return c
    }
    func forward(_ ids: ArraySlice<Int32>, _ cache: [KVCache]) {
        let t = LMInput.Text(tokens: MLXArray(Array(ids))[.newAxis])
        _ = model(t, cache: cache, state: nil)
    }
    /// Upstream prepare on ids, then the runner completes ids[0..<n-1] into the cache. Returns chunk lengths:
    /// upstream chunks, plus the runner tail forward (if any) as the last entry.
    func prefillAllButLast(_ ids: ArraySlice<Int32>, _ cache: [KVCache]) throws -> (
        chunks: [Int], tail: Int
    ) {
        rec.reset()
        let res = try model.prepare(
            LMInput(tokens: MLXArray(Array(ids))), cache: cache, state: nil, prefill: prefill)
        guard case .tokens(let left) = res else { fatalError("prepare returned logits; unsupported model") }
        let r = left.tokens.size
        let marks = rec.processedMarks.filter { $0 < ids.count }
        var chunks: [Int] = []
        var prev = 0
        for m in marks { chunks.append(m - prev); prev = m }
        precondition(prev == ids.count - r, "chunk record \(prev) != processed \(ids.count - r)")
        var tail = 0
        if r > 1 {
            forward(ids[(ids.endIndex - r) ..< (ids.endIndex - 1)], cache)
            tail = r - 1
        }
        eval(cache)  // no-op work if prepare already evaluated; the sync point either way
        return (chunks, tail)
    }

    var reps: [[String: Any]] = []
    var cacheHash: Any = NSNull()
    var outTokens: [Int] = []
    for i in 0 ..< (po.warmupReps + po.reps) {
        let warm = i < po.warmupReps
        Memory.clearCache()
        var r: [String: Any] = ["warmup": warm]
        if suffix {
            let cache = try newCache()
            let base = fed[0 ..< po.suffixBase]
            let (bc, bt) = try prefillAllButLast(base, cache)
            forward(base[(base.endIndex - 1)...], cache)
            eval(cache)
            let capBefore = cacheCapacity(cache)
            Memory.clearCache()
            Memory.peakMemory = 0
            let t0 = now()
            forward(fed[po.suffixBase ..< needed], cache)
            eval(cache)
            let t1 = now()
            r["suffix_s"] = secs(t0, t1)
            r["suffix_ms_per_token"] = secs(t0, t1) * 1e3 / Double(po.suffixLen)
            r["peak_mem_prefill"] = Memory.peakMemory
            r["base_chunk_lengths"] = bc
            r["base_runner_tail"] = bt
            r["cache_capacity_before"] = capBefore ?? NSNull()
            r["cache_capacity_after"] = cacheCapacity(cache) ?? NSNull()
            r["cache_offset_after"] = cache.first?.offset ?? -1
            // Numerical identity across arms: hash of the cache after the suffix (untimed).
            if !warm && reps.filter({ ($0["warmup"] as? Bool) == false }).isEmpty {
                cacheHash = cacheSHA256(cache)
            }
        } else {
            let cache = try newCache()
            Memory.peakMemory = 0
            let t0 = now()
            let (chunks, tail) = try prefillAllButLast(fed[...], cache)
            let t1 = now()
            let peak = Memory.peakMemory
            let out = model.nextTokenLogits(
                LMInput.Text(tokens: MLXArray([fed[fed.count - 1]])[.newAxis]), cache: cache, state: nil)
            let logits = out.logits[0, -1]
            let tok = logits.argMax().item(Int.self)
            let t2 = now()
            r["prefill_s"] = secs(t0, t1)
            r["ttft_s"] = secs(t0, t2)
            r["peak_mem_prefill"] = peak
            r["peak_mem_ttft"] = Memory.peakMemory
            r["chunk_lengths"] = chunks
            r["runner_tail_forward"] = tail
            r["cache_capacity_after_prefill"] = cacheCapacity(cache) ?? NSNull()
            r["first_token"] = tok
            r["first_token_logits_sha256"] = sha256OfLogits(logits)
            if !warm && reps.filter({ ($0["warmup"] as? Bool) == false }).isEmpty {
                // untimed: cache after the sampling forward holds L positions; hash it, then decode greedily.
                cacheHash = cacheSHA256(cache)
                outTokens = [tok]
                var y = tok
                while outTokens.count < opts.genLen {
                    let o = model.nextTokenLogits(
                        LMInput.Text(tokens: MLXArray([Int32(y)])[.newAxis]), cache: cache, state: nil)
                    y = o.logits[0, -1].argMax().item(Int.self)
                    outTokens.append(y)
                }
            }
            if po.iteratorTTFT {
                Memory.clearCache()
                let ts = now()
                var it = try TokenIterator(
                    input: LMInput(tokens: MLXArray(fed)), model: model, cache: try newCache(),
                    processor: nil, sampler: ArgMaxSampler(), prefill: PrefillParameters(
                        stepSize: opts.prefillStep, chunking: chunking), maxTokens: 1)
                let first = it.next()
                r["ttft_iterator_s"] = secs(ts, now())
                r["iterator_first_token"] = first ?? -1
            }
        }
        reps.append(r)
    }
    let meas = reps.filter { ($0["warmup"] as? Bool) == false }
    func median(_ k: String) -> Any {
        let v = meas.compactMap { $0[k] as? Double }.sorted()
        guard !v.isEmpty else { return NSNull() }
        return v.count % 2 == 1 ? v[v.count / 2] : (v[v.count / 2 - 1] + v[v.count / 2]) / 2
    }
    let first = meas[0]
    var res: [String: Any] = [
        "runtime": "mlx-swift-lm",
        "api": "prefill",
        "mode": suffix ? "suffix" : "full",
        "variant": variant,
        "mlx_swift_lm_commit": mlxSwiftLMCommit,
        "mlx_swift_version": mlxSwiftVersion,
        "mlx_swift_revision": mlxSwiftRevision,
        "model_dir": opts.modelDir,
        "prompt_source": opts.promptIdsFile ?? "default:(i*7919+13)%20000+1000",
        "prompt_len": suffix ? po.suffixBase : opts.promptLen,
        "suffix_len": po.suffixLen,
        "suffix_base": suffix ? po.suffixBase : NSNull(),
        "fed_ids_count": fed.count,
        "fed_ids_sha256": sha256Ints(fed.map(Int.init)),
        "prefill_step": opts.prefillStep,
        "prefill_chunking": opts.chunking,
        "kv_step": po.kvStep ?? 256,
        "wired_limit_bytes": wiredLimit.map { $0 as Any } ?? NSNull(),
        "sampler": "argmax",
        "reps": po.reps,
        "warmup_reps": po.warmupReps,
        "load_s": loadS,
        "cache_sha256": cacheHash,
        "repetitions": reps,
        "mlx_env": ProcessInfo.processInfo.environment.filter { $0.key.hasPrefix("MLX_") },
    ]
    if suffix {
        res["suffix_s_median"] = median("suffix_s")
        res["chunk_count"] = 1
        res["chunk_lengths"] = [po.suffixLen]
        for k in ["base_chunk_lengths", "base_runner_tail", "cache_capacity_before", "cache_capacity_after"] {
            res[k] = first[k]
        }
    } else {
        res["prefill_s_median"] = median("prefill_s")
        res["ttft_s_median"] = median("ttft_s")
        res["ttft_iterator_s_median"] = median("ttft_iterator_s")
        let ch = first["chunk_lengths"] as? [Int] ?? []
        let tail = first["runner_tail_forward"] as? Int ?? 0
        res["chunk_lengths"] = ch
        res["runner_tail_forward"] = tail
        res["chunk_count"] = ch.count + (tail > 0 ? 1 : 0)
        res["first_token_logits_sha256"] = first["first_token_logits_sha256"]
        res["output_tokens"] = outTokens
        res["output_tokens_hash"] = sha256Ints(outTokens)
        res["gen_len"] = outTokens.count
    }
    let peaks = meas.compactMap { $0["peak_mem_prefill"] as? Int }
    res["peak_mem_prefill_max"] = peaks.max() ?? NSNull()
    return res
}
