// EXP-0031: MLX prefill -> native decode handoff, shared by the iOS bench app (NativeJob.swift), BaselineBench --api
// native and the Mac pin check (Apps/NativeParityMac, which links this file through a symlink). Stock MLX prefill via
// LanguageModel.prepare (the call TokenIterator makes, balanced chunking), cache evaluated, each layer's K/V copied
// ONCE into the native position-major cache, then the native static plan decodes greedily. Generated position 0 is
// MLX's (see below).
// EXP-0033: the copy is done on the GPU by default (path "gpu-copy"): MLX's KVCacheSimple storage is wrapped as
// MTLBuffers without a copy (MLXArray.asMTLBuffer(noCopy: true)) and the bit-exact copy kernel moves positions
// 0 ..< n into the native layout in one native command buffer (NativeQwen3.commitPrefillCopy). The EXP-0031 host path
// (per-layer MLX transpose + asData(.copy) + memcpy) is kept: env OSCILLA_HANDOFF=host selects it, and it is used
// automatically when the cache is not plain KVCacheSimple bf16 storage or Metal refuses the no-copy wrap
// (facts: handoff_path, handoff_fallback_reason). Every step is an os_signpost interval (StageTimes).
// EXP-0033 part 4 (zero-copy KV): for an engine created with kvMode .inPlace (BaselineBench / native-parity default;
// env OSCILLA_KV=copy selects the copy path above) MLX's KVCacheSimple storage is pre-sized to the engine's max
// context before the prefill (public API: state = [zeros, zeros], trim(capacity); offset 0), and after the prefill the
// evaluated storage is wrapped without a copy and attached to the engine (handoff_path "in-place"): native decode
// reads and appends K/V there, head-major. If the storage cannot be attached (fact kv_in_place_fallback_reason), the
// request falls back to the GPU copy into an engine arena allocated on demand.
import Foundation
import MLX
import MLXLMCommon
import Metal
#if !OSCILLA_APP_SINGLE_MODULE
import OscillaCore
import OscillaKernels
#endif

/// Stock MLX prefill of the whole prompt exactly as TokenIterator does it (prepare + ONE call over the remainder;
/// first token = argmax of the last position's logits, as ArgMaxSampler), cache evaluated. Returns the first token
/// (on the CPU), the evaluated cache and the number of tokens prepare left for that call.
func nativeMLXPrefill(
    model: any LanguageModel, prompt: [Int32], prefillStep: Int, stages: StageTimes, engine: NativeQwen3? = nil
) throws -> (first: Int, cache: [KVCache], remaining: Int) {
    // EXP-0033 part 4: release the previous request's attached MLX storage first (never two requests' caches alive).
    if let e = engine, e.kvMode == .inPlace { e.detachKV() }
    let iPrepare = stages.begin("mlx_prepare")
    var cache = try model.newCache(parameters: nil)
    if let e = engine, e.kvMode == .inPlace, fileKVRequested(), cache.allSatisfy({ $0 is KVCacheSimple }) {
        cache = try makeFileKVCaches(engine: e)  // EXP-0077 amendment 4
    } else if let e = engine, e.kvMode == .inPlace {
        // Pre-size each KVCacheSimple to the engine's max context (the storage native decode will append to). The
        // prefill's K/V values, masks (offset-based) and attention routing do not depend on the capacity; MLX's
        // attention reads the [..< offset] view through its strides. bf16 is the engine's (and the model's) KV dtype;
        // a model producing another dtype would be converted by the slice update, which the handoff's dtype check
        // cannot see: the parity gate covers it for this model.
        let iPre = stages.begin("mlx_cache_presize")
        let shape = [1, e.config.num_key_value_heads, e.maxContext, e.config.head_dim]
        for c in cache {
            guard let s = c as? KVCacheSimple else { continue }
            s.state = [MLXArray.zeros(shape, dtype: .bfloat16), MLXArray.zeros(shape, dtype: .bfloat16)]
            s.trim(e.maxContext)
        }
        stages.end(iPre)
    }
    guard case .tokens(let rem) = try model.prepare(
        LMInput(tokens: MLXArray(prompt)), cache: cache, state: nil,
        prefill: PrefillParameters(stepSize: prefillStep, chunking: .balanced))
    else { throw NSError(domain: "native", code: 3, userInfo: [NSLocalizedDescriptionKey: "prepare returned logits"]) }
    stages.end(iPrepare)
    // The prompt remainder is evaluated exactly as TokenIterator.step(previous:) does it: ONE call over all remaining
    // tokens (prepare may leave more than one; at mlx-swift-lm f718469 a 512-token prompt with step 512 is left whole).
    // So generated position 0 comes from MLX and native decode starts at position len(prompt) with that token: every
    // KV entry the native path reads is MLX's.
    let iFirst = stages.begin("mlx_first_token")
    let remCount = rem.tokens.size
    let out = withPreparedCache(cache, lengths: rem.sequenceLengths) {
        model.nextTokenLogits(rem[text: .newAxis], cache: cache, state: nil)
    }
    let firstTok = argMax(out.logits[0, -1], axis: -1)
    eval(firstTok)
    stages.end(iFirst)
    let iCache = stages.begin("cache_eval")
    eval(cache.flatMap { $0.innerState() })
    stages.end(iCache)
    return (firstTok.item(Int.self), cache, remCount)
}

/// Copies the evaluated MLX cache (positions 0 ..< expected) into the engine and sets its position. Waits until the
/// copy is complete. Returns facts (handoff_bytes, handoff_positions, handoff_path, ...).
func nativeHandoffCache(
    _ cache: [KVCache], engine e: NativeQwen3, expected: Int, stages: StageTimes
) throws -> [String: Any] {
    let iHandoff = stages.begin("handoff")
    var facts: [String: Any] = [:]
    var reason = ProcessInfo.processInfo.environment["OSCILLA_HANDOFF"] == "host" ? "OSCILLA_HANDOFF=host" : ""
    facts["kv_mode"] = e.kvMode.rawValue
    let wantSHA = ProcessInfo.processInfo.environment["OSCILLA_KV_SHA"] == "1"
    func sha(_ s: NativeQwen3.KVStorage) -> String {
        liveKVSHA256(s, heads: e.config.num_key_value_heads, headDim: e.config.head_dim, positions: expected)
    }
    if let (storage, store) = try fileKVStorage(cache, engine: e, expected: expected) {  // EXP-0077 amendment 4
        e.attachKV(storage, position: expected, holder: store)
        stages.end(iHandoff)
        facts["handoff_path"] = "file"
        facts["handoff_bytes"] = 0
        facts["handoff_positions"] = expected
        facts["kv_storage"] = storage.label
        facts["kv_capacity"] = storage.capacity
        if wantSHA { facts["kv_live_sha256"] = sha(storage) }
        return facts
    }
    if e.kvMode == .inPlace && reason.isEmpty {
        let iWrap = stages.begin("handoff_wrap")
        let attached = mlxInPlaceStorage(cache, engine: e, expected: expected)
        stages.end(iWrap)
        switch attached {
        case .success(let (storage, hold)):
            e.attachKV(storage, position: expected, holder: hold)
            stages.end(iHandoff)
            facts["handoff_path"] = "in-place"
            facts["handoff_bytes"] = 0
            facts["handoff_positions"] = expected
            facts["kv_storage"] = storage.label
            facts["kv_capacity"] = storage.capacity
            if wantSHA { facts["kv_live_sha256"] = sha(storage) }
            return facts
        case .failure(let err):
            facts["kv_in_place_fallback_reason"] = err.message
        }
    }
    var keys: [NativeQwen3.HandoffSource] = [], values: [NativeQwen3.HandoffSource] = []
    var hold: [MLXArray] = []
    var cap = -1, n = -1, noCopy = true
    if reason.isEmpty {
        let iWrap = stages.begin("handoff_wrap")
        for (l, c) in cache.enumerated() {
            let inner = c.innerState()
            guard c is KVCacheSimple, inner.count == 2, inner[0].dtype == .bfloat16, inner[1].dtype == .bfloat16,
                inner[0].shape == inner[1].shape, inner[0].ndim == 4, inner[0].dim(0) == 1,
                inner[0].dim(1) == e.config.num_key_value_heads, inner[0].dim(3) == e.config.head_dim,
                cap < 0 || inner[0].dim(2) == cap, n < 0 || c.offset == n
            else { reason = "layer \(l): not KVCacheSimple bf16 [1, kvHeads, cap, headDim] storage"; break }
            cap = inner[0].dim(2)
            n = c.offset
            var pair: [NativeQwen3.HandoffSource] = []
            for a in inner {
                if let s = mlxHandoffSourceNoCopy(a, device: e.ctx.device) {
                    pair.append(s)
                } else if let b = a.asMTLBuffer(device: e.ctx.device, noCopy: false) {
                    // Correct but slower: a contiguous [1, kvHeads, cap, headDim] copy made by mlx-swift.
                    noCopy = false
                    pair.append(.init(BufferRef(b), headStride: cap * e.config.head_dim, posStride: e.config.head_dim))
                }
            }
            guard pair.count == 2 else { reason = "layer \(l): Metal refused the buffer wrap"; break }
            keys.append(pair[0])
            values.append(pair[1])
            hold += inner
        }
        stages.end(iWrap)
    }
    if reason.isEmpty && n != expected { reason = "cache holds \(n) of \(expected)" }
    if reason.isEmpty {
        let iCopy = stages.begin("handoff_gpu_copy")
        let cb = try e.commitPrefillCopy(n: n, keys: keys, values: values)
        cb.waitUntilCompleted()
        stages.end(iCopy)
        if let err = cb.error { throw err }
        withExtendedLifetime(hold) { }
        if cb.gpuEndTime > cb.gpuStartTime { facts["handoff_gpu_s"] = cb.gpuEndTime - cb.gpuStartTime }
        facts["handoff_path"] = "gpu-copy"
        facts["handoff_source_no_copy"] = noCopy
        facts["handoff_bytes"] = 2 * n * e.kvStride * 2 * e.layers.count
    } else {
        // EXP-0031 host path.
        var tAsData: UInt64 = 0, tMemcpy: UInt64 = 0
        var copied = 0
        n = -1
        try e.useOwnedKV()
        for (l, c) in cache.enumerated() {
            let st = c.state
            guard st.count == 2, st[0].dtype == .bfloat16, st[0].ndim == 4, st[0].dim(1) == 8, st[0].dim(3) == 128 else {
                throw NSError(domain: "native", code: 4, userInfo: [NSLocalizedDescriptionKey:
                    "unexpected cache state at layer \(l): \(st.map { "\($0.shape) \($0.dtype)" })"])
            }
            if n < 0 { n = st[0].dim(2) }
            let a0 = DispatchTime.now().uptimeNanoseconds
            // Position-major [n, 8, 128] on the host: one contiguous copy per tensor (MLX), then one memcpy (native).
            let k = st[0][0].transposed(1, 0, 2).asData(access: .copy).data
            let v = st[1][0].transposed(1, 0, 2).asData(access: .copy).data
            let a1 = DispatchTime.now().uptimeNanoseconds
            k.withUnsafeBytes { kb in v.withUnsafeBytes { vb in
                e.loadPrefillLayer(l, n: n, keys: kb.baseAddress!, values: vb.baseAddress!)
            } }
            tAsData += a1 - a0
            tMemcpy += DispatchTime.now().uptimeNanoseconds - a1
            copied += k.count + v.count
        }
        guard n == expected else {
            throw NSError(domain: "native", code: 5, userInfo: [NSLocalizedDescriptionKey: "cache holds \(n) of \(expected)"])
        }
        e.setPosition(n)
        stages.record("handoff_mlx_transpose_asdata", Double(tAsData) / 1e9)
        stages.record("handoff_memcpy", Double(tMemcpy) / 1e9)
        facts["handoff_path"] = "host"
        facts["handoff_fallback_reason"] = reason
        facts["handoff_bytes"] = copied
    }
    stages.end(iHandoff)
    facts["handoff_positions"] = n
    facts["kv_storage"] = e.kv.label
    return facts
}

struct InPlaceKVError: Error {
    let message: String
}

/// EXP-0033 part 4: MLX's evaluated cache (positions 0 ..< expected) as the engine's KV storage, without a copy. Every
/// layer must be KVCacheSimple with bf16 storage [1, kvHeads, capacity, headDim], capacity >= the engine's max context
/// (pre-sized by nativeMLXPrefill), contiguous (head stride capacity * headDim, position stride headDim), and Metal must
/// accept the no-copy wrap (mlxHandoffSourceNoCopy). Returns the storage and the arrays to keep alive.
func mlxInPlaceStorage(_ cache: [KVCache], engine e: NativeQwen3, expected: Int)
    -> Result<(NativeQwen3.KVStorage, [Any]), InPlaceKVError>
{
    let nkv = e.config.num_key_value_heads, hd = e.config.head_dim
    var keys: [BufferRef] = [], values: [BufferRef] = []
    var hold: [Any] = [cache]
    var cap = -1
    guard cache.count == e.layers.count else { return .failure(.init(message: "\(cache.count) cache layers")) }
    for (l, c) in cache.enumerated() {
        let inner = c.innerState()
        guard c is KVCacheSimple, inner.count == 2, inner[0].dtype == .bfloat16, inner[1].dtype == .bfloat16,
            inner[0].shape == inner[1].shape, inner[0].ndim == 4, inner[0].dim(0) == 1, inner[0].dim(1) == nkv,
            inner[0].dim(3) == hd, cap < 0 || inner[0].dim(2) == cap
        else { return .failure(.init(message: "layer \(l): not KVCacheSimple bf16 [1, kvHeads, cap, headDim] storage")) }
        cap = inner[0].dim(2)
        guard cap >= e.maxContext else {
            return .failure(.init(message: "layer \(l): capacity \(cap) < max context \(e.maxContext) (not pre-sized)"))
        }
        guard c.offset == expected else { return .failure(.init(message: "layer \(l): cache holds \(c.offset) of \(expected)")) }
        var pair: [BufferRef] = []
        for a in inner {
            guard let src = mlxHandoffSourceNoCopy(a, device: e.ctx.device), src.headStride == cap * hd, src.posStride == hd
            else { return .failure(.init(message: "layer \(l): storage not contiguous / not wrappable without a copy")) }
            pair.append(src.ref)
        }
        keys.append(pair[0])
        values.append(pair[1])
        hold += inner
    }
    return .success((
        NativeQwen3.KVStorage(
            keys: keys, values: values, headStride: cap * hd, posStride: hd, capacity: cap, label: "mlx-in-place"),
        hold
    ))
}

/// EXP-0033: an MLX array [1, heads, positions, headDim] bf16 as a GPU handoff source WITHOUT a copy: its storage
/// (possibly a strided view, e.g. the position-major projection output a single-chunk prefill leaves in the cache) is
/// wrapped with makeBuffer(bytesNoCopy:). Requires the storage to start on a page boundary and span whole pages (MLX
/// allocates buffers above one page page-aligned and rounded up to whole pages: mlx backend/metal/allocator.cpp
/// "Align up memory"), headDim contiguous and the other strides multiples of 8 elements, and every element read
/// inside the storage. Returns nil otherwise (the caller then uses a copy).
func mlxHandoffSourceNoCopy(_ a: MLXArray, device: MTLDevice) -> NativeQwen3.HandoffSource? {
    let d = a.asData(access: .noCopy)
    guard d.shape.count == 4, d.shape[0] == 1, d.strides.count == 4, d.strides[3] == 1, d.strides[1] % 8 == 0,
        d.strides[2] % 8 == 0
    else { return nil }
    let page = Int(getpagesize())
    return d.data.withUnsafeBytes { raw -> NativeQwen3.HandoffSource? in
        guard let p = raw.baseAddress, Int(bitPattern: p) % page == 0, raw.count % page == 0 else { return nil }
        let lastElement = (d.shape[1] - 1) * d.strides[1] + (d.shape[2] - 1) * d.strides[2] + d.shape[3]
        guard lastElement * 2 <= raw.count,
            let b = device.makeBuffer(
                bytesNoCopy: UnsafeMutableRawPointer(mutating: p), length: raw.count, options: .storageModeShared,
                deallocator: nil)
        else { return nil }
        return NativeQwen3.HandoffSource(BufferRef(b), headStride: d.strides[1], posStride: d.strides[2])
    }
}

/// MLX prefill + handoff (BaselineBench --api native, NativeSpec). Returns MLX's first token and facts, including the
/// per-request stage split as "stage_<name>_s".
public func nativePrefillHandoff(
    model: any LanguageModel, engine e: NativeQwen3, prompt: [Int32], prefillStep: Int
) throws -> (first: Int, facts: [String: Any]) {
    let stages = StageTimes()
    let (first, cache, remCount) = try nativeMLXPrefill(
        model: model, prompt: prompt, prefillStep: prefillStep, stages: stages, engine: e)
    var facts = try nativeHandoffCache(cache, engine: e, expected: prompt.count, stages: stages)
    facts["prepare_remaining_tokens"] = remCount
    facts["first_token_from"] = "mlx (TokenIterator's first step, one call over the prompt remainder)"
    for (name, s) in stages.totals { facts["stage_" + name + "_s"] = s }
    return (first, facts)
}

/// MLX prefill + handoff + native decode of one generation (iOS NativeJob, native-parity). Returns ids, per-token
/// stamps (host read times; stamps[0] = MLX's first token on the CPU, BEFORE the handoff, as in EXP-0031), and facts.
public func nativeGenerate(
    model: any LanguageModel, engine e: NativeQwen3, runner: PlanRunner, prompt: [Int32], genLen: Int,
    prefillStep: Int, tStart: UInt64
) throws -> (ids: [Int], stamps: [UInt64], facts: [String: Any]) {
    let stages = StageTimes()
    let (first, cache, remCount) = try nativeMLXPrefill(
        model: model, prompt: prompt, prefillStep: prefillStep, stages: stages, engine: e)
    let tFirst = DispatchTime.now().uptimeNanoseconds
    let tPrefill = DispatchTime.now().uptimeNanoseconds
    var facts = try nativeHandoffCache(cache, engine: e, expected: prompt.count, stages: stages)
    let tHandoff = DispatchTime.now().uptimeNanoseconds
    var ids: [Int] = [first]
    var stamps: [UInt64] = [tFirst]
    ids.reserveCapacity(genLen)
    stamps.reserveCapacity(genLen)
    if genLen > 1 {
        try runner.run(
            first: UInt32(first), steps: genLen - 1, forced: { _ in nil },
            onResult: { _, tok, _ in
                ids.append(Int(tok))
                stamps.append(DispatchTime.now().uptimeNanoseconds)
                return true
            })
    }
    facts["mlx_prefill_s"] = Double(tPrefill &- tStart) / 1e9
    facts["handoff_s"] = Double(tHandoff - tPrefill) / 1e9
    facts["prepare_remaining_tokens"] = remCount
    facts["first_token_from"] = "mlx (TokenIterator's first step, one call over the prompt remainder)"
    facts["native_command_buffers_total"] = runner.commandBuffers
    for (name, s) in stages.totals { facts["stage_" + name + "_s"] = s }
    return (ids, stamps, facts)
}
