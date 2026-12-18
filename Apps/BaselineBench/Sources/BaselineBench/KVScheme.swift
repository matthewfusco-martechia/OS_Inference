// EXP-0026: KV cache scheme selection and read-back, shared by the Mac runner and the iPhone app (compiled into
// the app by Apps/OscillaBenchiOS/gen_project.py, SHARED_SOURCES). Definitions: experiments/EXP-0026/HARNESS_NOTES.md.
//
// Scheme strings are upstream's legacy `GenerateParameters.kvScheme` names (resolveTurboScheme,
// TurboQuantKVCache.swift:1740-1760 @ 0e4e170), plus "stock": GenerateParameters without kvScheme (the cache is
// whatever the model makes by default, KVCacheSimple for Qwen3). The timed generation is upstream's
// `TokenIterator(input:model:cache:parameters:)`, so the cache plan converts and compresses exactly as it does for
// any upstream caller: prefill into KVCacheSimple, conversion to TurboQuantKVCache after the prompt's last forward
// (plan.apply in TokenIterator.step), compression of the raw history on the first one-token step.
//
// The iterator's cache is internal; the runner reads it with Mirror (stored properties `cacheStorage.cache`),
// read-only, so the record reports the cache objects actually in use, not the requested string.
import CryptoKit
import Darwin
import Foundation
import MLX
import MLXLLM
import MLXLMCommon
import MLXNN

let kvStockNames: Set<String> = ["stock", "bf16", "none"]

func kvIsStock(_ s: String) -> Bool { kvStockNames.contains(s) }

func kvPhysFootprint() -> Int? {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    return kr == KERN_SUCCESS ? Int(info.phys_footprint) : nil
}

/// Generate parameters for a scheme: greedy, given prefill, kvScheme unless stock. Validated by upstream
/// (`kvCachePlan()` throws on an unknown scheme).
func kvParameters(scheme: String, maxTokens: Int, prefill: PrefillParameters) throws -> GenerateParameters {
    var p = GenerateParameters(maxTokens: maxTokens, temperature: 0)
    p.prefill = prefill
    if !kvIsStock(scheme) { p.kvScheme = scheme }
    _ = try p.kvCachePlanCheck()
    return p
}

extension GenerateParameters {
    /// Public check that the scheme resolves (newCache validates the request the same way).
    func kvCachePlanCheck() throws -> Bool {
        if let s = kvScheme, resolveTurboScheme(s) == nil, resolveAffineScheme(s) == nil {
            throw ProbeError.bad("unknown kv scheme '\(s)' at this mlx-swift-lm commit")
        }
        return true
    }
}

/// The live cache of a TokenIterator (read-only reflection of internal stored properties).
func kvIteratorCache(_ it: TokenIterator) -> [KVCache]? {
    for c in Mirror(reflecting: it).children where c.label == "cacheStorage" {
        for d in Mirror(reflecting: c.value).children where d.label == "cache" {
            return d.value as? [KVCache]
        }
    }
    return nil
}

/// What the cache really is: per-layer class histogram, TurboQuant parameters, state shapes/dtypes, bytes.
/// `attention_input_bytes` = bytes of the arrays `state` returns (sliced to the live offset): for KVCacheSimple
/// keys+values; for TurboQuantKVCache what its attention reads (raw-K mode compressed: raw keys, packed values,
/// value norms). `allocated_bytes` = innerState (capacity, incl. growth slack and any not-yet-freed raw buffers).
func kvReadback(_ cache: [KVCache]) -> [String: Any] {
    var classes: [String: Int] = [:]
    var turbo: [String: Int] = [:]
    var compressedLayers = 0
    var stateBytes = 0
    var allocBytes = 0
    var offsets = Set<Int>()
    var layer0: [String: Any] = [:]
    for (i, c) in cache.enumerated() {
        classes["\(type(of: c))", default: 0] += 1
        offsets.insert(c.offset)
        let st = c.state
        stateBytes += st.reduce(0) { $0 + $1.nbytes }
        allocBytes += c.innerState().reduce(0) { $0 + $1.nbytes }
        if let t = c as? TurboQuantKVCache {
            let key = "keyBits=\(t.keyBits) valueBits=\(t.valueBits) bits=\(t.bits) rawKeyMode=\(t.rawKeyMode) "
                + "affineKeyMode=\(t.affineKeyMode) keyGroupSize=\(t.keyGroupSize)"
            turbo[key, default: 0] += 1
            if t.isCompressed { compressedLayers += 1 }
        }
        if let q = c as? QuantizedKVCache {
            turbo["QuantizedKVCache bits=\(q.bits) groupSize=\(q.groupSize)", default: 0] += 1
        }
        if i == 0 {
            layer0 = [
                "class": "\(type(of: c))", "offset": c.offset,
                "state_shapes": st.map { $0.shape }, "state_dtypes": st.map { "\($0.dtype)" },
                "inner_state_shapes": c.innerState().map { $0.shape },
            ]
        }
    }
    let off = offsets.count == 1 ? offsets.first! : -1
    return [
        "layers": cache.count, "classes": classes, "parameters": turbo, "compressed_layers": compressedLayers,
        "offsets": Array(offsets).sorted(), "attention_input_bytes": stateBytes, "allocated_bytes": allocBytes,
        "attention_input_bytes_per_position": off > 0 ? Double(stateBytes) / Double(off) : NSNull(),
        "layer0": layer0,
    ]
}

/// One-line summary of the scheme in effect, e.g. "TurboQuantKVCache x28 keyBits=0 valueBits=4 ... compressed 28/28".
func kvSchemeInEffect(_ rb: [String: Any]) -> String {
    let classes = (rb["classes"] as? [String: Int] ?? [:]).sorted { $0.key < $1.key }.map { "\($0.key) x\($0.value)" }
    let params = (rb["parameters"] as? [String: Int] ?? [:]).keys.sorted()
    return (classes + params).joined(separator: "; ") + "; compressed \(rb["compressed_layers"] ?? 0)/\(rb["layers"] ?? 0)"
}

func kvWeightBytes(_ model: any LanguageModel) -> Int {
    let m: Module = model
    return m.parameters().flattened().reduce(0) { $0 + $1.1.nbytes }
}

/// Instrumented upstream iterator trial for an explicit scheme (including "stock"). Same timing fields as the plain
/// iterator trial (ttft_s, decode_tps, token_times_ms, token_ids), plus the kv_* block. The extra work per token is
/// an array append and, for the first 8 tokens only, a reflection read of the cache objects and their Bool flag.
func kvSchemeIteratorTrial(
    model: any LanguageModel, prompt: [Int32], genLen: Int, prefillStep: Int,
    chunking: PrefillParameters.Chunking = .balanced, scheme: String
) throws -> [String: Any] {
    let params = try kvParameters(
        scheme: scheme, maxTokens: genLen, prefill: PrefillParameters(stepSize: prefillStep, chunking: chunking))
    var stamps: [UInt64] = []
    var ids: [Int] = []
    stamps.reserveCapacity(genLen)
    ids.reserveCapacity(genLen)
    Memory.peakMemory = 0
    let footBefore = kvPhysFootprint()
    let tStart = probeNow()
    var it = try TokenIterator(input: LMInput(tokens: MLXArray(prompt)), model: model, cache: nil, parameters: params)
    let tInit = probeNow()
    let peakPrefill = Memory.peakMemory
    let footAfterPrefill = kvPhysFootprint()
    let rbPrefill = kvIteratorCache(it).map(kvReadback) ?? ["error": "cache not readable"]
    Memory.peakMemory = 0
    var compressedAt: Any = NSNull()
    var peakAroundCompression: Any = NSNull()
    var footAroundCompression: Any = NSNull()
    var compressedSeen = (rbPrefill["compressed_layers"] as? Int ?? 0) > 0
    while let tok = it.next() {
        ids.append(tok)
        stamps.append(probeNow())
        if !compressedSeen && ids.count <= 8 {
            let c = kvIteratorCache(it) ?? []
            if c.contains(where: { ($0 as? TurboQuantKVCache)?.isCompressed == true }) {
                compressedSeen = true
                compressedAt = ids.count - 1  // index of the next() call during which the cache compressed
                peakAroundCompression = Memory.peakMemory
                footAroundCompression = kvPhysFootprint() ?? NSNull()
            }
        }
    }
    guard ids.count == genLen else { return ["error": "iterator stopped early at \(ids.count)"] }
    let peakDecode = Memory.peakMemory
    let rbEnd = kvIteratorCache(it).map(kvReadback) ?? ["error": "cache not readable"]
    let ttft = probeSecs(tStart, stamps[0])
    let decodeSpan = probeSecs(stamps[0], stamps[stamps.count - 1])
    // Derived traffic (shapes, not counters): decode step s (s = 1..genLen-1) attends over prompt+s positions.
    let perPos = rbEnd["attention_input_bytes_per_position"] as? Double
    let meanPositions = Double(prompt.count) + Double(genLen) / 2
    let weights = kvWeightBytes(model)
    var r: [String: Any] = [
        "runtime": "mlx-swift-lm", "api": "iterator", "iterator_init": "parameters",
        "prompt_len": prompt.count, "gen_len": genLen, "prefill_step": prefillStep,
        "sampler": "ArgMaxSampler (GenerateParameters temperature 0)", "eos_ignored": true,
        "ttft_s": ttft, "prefill_tps": Double(prompt.count) / ttft,
        "decode_tps": genLen > 1 ? Double(genLen - 1) / decodeSpan : NSNull(),
        "iterator_init_s": probeSecs(tStart, tInit),
        "iterator_prompt_prefill_time_s": it.promptPrefillTime,
        "first_next_call_s": probeSecs(tInit, stamps[0]),
        "second_token_interval_s": stamps.count > 1 ? probeSecs(stamps[0], stamps[1]) : NSNull(),
        "token_times_ms": stamps.map { Double($0 &- tStart) / 1e6 },
        "token_ids": ids, "output_tokens_sha256": probeSHA256Ints(ids),
        "peak_mem_bytes": max(peakPrefill, peakDecode), "active_mem_bytes_end": Memory.activeMemory,
        "cache_mem_bytes_end": Memory.cacheMemory,
        "kv_scheme_requested": scheme,
        "kv_scheme_in_effect": kvSchemeInEffect(rbEnd),
        "kv_cache_after_prefill": rbPrefill,
        "kv_cache_end": rbEnd,
        "kv_compressed_at_next_call": compressedAt,
        "kv_peak_mem_prefill": peakPrefill,
        "kv_peak_mem_until_compression": peakAroundCompression,
        "kv_peak_mem_decode": peakDecode,
        "kv_phys_footprint_before": footBefore ?? NSNull(),
        "kv_phys_footprint_after_prefill": footAfterPrefill ?? NSNull(),
        "kv_phys_footprint_at_compression": footAroundCompression,
        "kv_phys_footprint_end": kvPhysFootprint() ?? NSNull(),
        "traffic_weight_bytes": weights,
        "traffic_kv_bytes_per_position": perPos ?? NSNull(),
        "traffic_kv_bytes_per_decode_step_mean": perPos.map { $0 * meanPositions } ?? NSNull(),
        "traffic_bytes_per_emitted_token_derived": perPos.map { Double(weights) + $0 * meanPositions } ?? NSNull(),
        "traffic_definition": "derived from array shapes/dtypes of the cache state at the end of the run "
            + "(bytes per position x mean attended positions prompt+gen/2) plus all model parameter bytes; "
            + "no hardware counters",
    ]
    return r
}

/// Untimed diagnostic: does trim work on the scheme's cache? Prefill `prompt` + decode `extra` tokens with a cache
/// the runner owns (converted with upstream's public maybeQuantizeKVCache, the same plan the iterator applies),
/// record the logits of the last `n` one-token steps, trim n, re-feed the same n tokens, compare.
func kvTrimCheck(model: any LanguageModel, prompt: [Int32], extra: [Int32], n: Int, scheme: String, prefillStep: Int)
    throws -> [String: Any]
{
    let params = try kvParameters(scheme: scheme, maxTokens: 1, prefill: .init(stepSize: prefillStep))
    var cache = try model.newCache(parameters: params)
    guard case .tokens(let remText) = try model.prepare(
        LMInput(tokens: MLXArray(prompt)), cache: cache, state: nil, prefill: params.prefill)
    else { return ["error": "prepare returned logits"] }
    _ = model.nextTokenLogits(LMInput.Text(tokens: remText.tokens.reshaped(1, -1)), cache: cache, state: nil)
    func convert() { if !kvIsStock(scheme) { maybeQuantizeKVCache(cache: &cache, kvBits: nil, kvScheme: scheme) } }
    convert()
    eval(cache.flatMap { $0.innerState() })
    var before: [MLXArray] = []
    for (i, t) in extra.enumerated() {
        let l = model.nextTokenLogits(.init(tokens: MLXArray([t])[.newAxis]), cache: cache, state: nil).logits
        convert()
        eval(l)
        if i >= extra.count - n { before.append(l[0, -1].asType(.float32)) }
    }
    let rbBefore = kvReadback(cache)
    var trimmed: [Int] = []
    var trimError: Any = NSNull()
    for c in cache {
        if !c.isTrimmable { trimError = "\(type(of: c)) reports isTrimmable == false"; break }
        trimmed.append(c.trim(n))
    }
    let rbTrimmed = kvReadback(cache)
    var after: [MLXArray] = []
    if trimError is NSNull {
        for t in extra.suffix(n) {
            let l = model.nextTokenLogits(.init(tokens: MLXArray([t])[.newAxis]), cache: cache, state: nil).logits
            convert()
            eval(l)
            after.append(l[0, -1].asType(.float32))
        }
    }
    var cmp: Any = NSNull()
    if after.count == before.count, !after.isEmpty {
        let a = stacked(before)
        let b = stacked(after)
        cmp = [
            "bit_identical": probeSHA256(a) == probeSHA256(b),
            "max_abs_diff": Double(MLX.abs(a - b).max().item(Float.self)),
            "argmax_equal": a.argMax(axis: -1).asArray(Int32.self) == b.argMax(axis: -1).asArray(Int32.self),
        ]
    }
    return [
        "scheme": scheme, "n": n, "trim_returned": Array(Set(trimmed)).sorted(), "trim_error": trimError,
        "cache_before_trim": rbBefore, "cache_after_trim": rbTrimmed, "cache_after_refeed": kvReadback(cache),
        "refeed_vs_original_logits": cmp,
    ]
}
