// EXP-0031: native Metal forward of Qwen3 dense (Qwen3-0.6B-4bit), one token per step (DESIGN.md s2, s3, s8).
// Round 1: one command buffer per step, encoded on the CPU every step; the host writes the token, waits, and reads
// the argmax. Weights are a no-copy view of the mmapped safetensors; arena and KV cache are allocated once.
import Foundation
import Metal
#if !OSCILLA_APP_SINGLE_MODULE  // the iOS bench app compiles these sources into one module
import OscillaKernels
#endif

public struct Qwen3Config: Decodable, Sendable {
    public let hidden_size: Int
    public let intermediate_size: Int
    public let num_hidden_layers: Int
    public let num_attention_heads: Int
    public let num_key_value_heads: Int
    public let head_dim: Int
    public let vocab_size: Int
    public let rms_norm_eps: Float
    public let rope_theta: Float
    public let tie_word_embeddings: Bool
    public struct Quant: Decodable, Sendable {
        public let group_size: Int
        public let bits: Int
    }
    public let quantization: Quant
}

public enum NativeError: Error, CustomStringConvertible {
    case unsupported(String)
    case contextFull(Int)
    public var description: String {
        switch self {
        case .unsupported(let s): "unsupported: \(s)"
        case .contextFull(let n): "KV cache full at \(n) positions"
        }
    }
}

/// Carries Metal objects to the residency warm-up's background queue.
struct ResidencyWarmBox: @unchecked Sendable {
    let ctx: MetalContext
    let buffers: [MTLBuffer]
}

public final class NativeQwen3: @unchecked Sendable {
    public struct Layer: @unchecked Sendable {
        public let inputNorm, postNorm, qNorm, kNorm: BufferRef
        public let q, k, v, o, gate, up, down: QuantizedMatrix
    }

    /// Fixed activation buffers, reused by every layer and step (bf16 unless noted).
    public struct Arena: @unchecked Sendable {
        public let x, h, xn, hn, q, k, qn, kn, qr, ao, r1, r2, g, u, a, xf, logits: MTLBuffer
        public let token, next: MTLBuffer  // u32
        /// Two-pass attention scratch: partials bf16 [qHeads][maxBlocks][headDim], sums / maxs f32 [qHeads][maxBlocks].
        public let partials, sums, maxs: MTLBuffer
    }
    public static let maxAttentionBlocks = 1024

    public let config: Qwen3Config
    public let ctx: MetalContext
    public let kernels: Kernels
    public let weights: SafeTensorsFile
    public let layers: [Layer]
    public let embed: QuantizedMatrix
    public let finalNorm: BufferRef
    public let arena: Arena
    /// [layer][maxContext][kvHead][headDim] bf16 (position-major: one position's K or V row is contiguous): the
    /// engine-owned KV arena. EXP-0033 part 4: in kvMode .inPlace it is not allocated at creation (16-byte
    /// placeholders) and only allocated if a request falls back to the copy handoff (ensureKVArena).
    public private(set) var kCache, vCache: MTLBuffer
    public private(set) var ownsKVArena: Bool
    public let maxContext: Int
    public private(set) var position = 0

    /// EXP-0033 part 4: where decode reads and appends K/V. bf16 element (kv head h, position p, j) of layer l's K at
    /// keys[l] + 2 * (h * headStride + p * posStride + j) (strides in elements); V likewise. The engine-owned arena is
    /// position-major (headStride = headDim, posStride = kvHeads * headDim); MLX's KVCacheSimple storage
    /// [1, kvHeads, capacity, headDim] is head-major (headStride = capacity * headDim, posStride = headDim).
    public struct KVStorage: @unchecked Sendable {
        public let keys: [BufferRef]
        public let values: [BufferRef]
        public let headStride: Int
        public let posStride: Int
        public let capacity: Int
        public let label: String
        public init(keys: [BufferRef], values: [BufferRef], headStride: Int, posStride: Int, capacity: Int, label: String) {
            self.keys = keys
            self.values = values
            self.headStride = headStride
            self.posStride = posStride
            self.capacity = capacity
            self.label = label
        }
    }

    /// EXP-0033 part 4. .owned: the engine allocates its position-major KV arena at creation and every request's
    /// prefill KV is copied into it (parts 1-3). .inPlace: no arena; the caller attaches MLX's pre-sized cache storage
    /// per request (attachKV) and decode reads and appends there; a request whose storage cannot be attached falls back
    /// to the copy (the arena is then allocated on demand).
    public enum KVMode: String, Sendable {
        case owned = "copy"
        case inPlace = "in-place"
        /// OSCILLA_KV=copy selects .owned; anything else (default) .inPlace.
        public static func fromEnvironment() -> KVMode {
            ProcessInfo.processInfo.environment["OSCILLA_KV"] == "copy" ? .owned : .inPlace
        }
    }
    public let kvMode: KVMode
    /// The storage decode uses now; plans re-bind when kvGeneration changes.
    public private(set) var kv: KVStorage
    public private(set) var kvGeneration = 0
    /// Keeps attached external storage (MLX arrays) alive while decode uses it.
    private var kvHolder: Any?
    /// EXP-0042: grows the attached external storage to at least `minCapacity` positions. Supplied by the storage's
    /// owner (BaselineBench: MLX's KVCacheSimple arrays); must return storage whose positions 0 ..< `position` hold
    /// exactly what the old storage held there (rows at and above `position` are dead and need not be copied), and what
    /// keeps it alive. Called only by ensureKVCapacity, i.e. with no command buffer of this engine in flight.
    public typealias KVGrowHandler = (_ minCapacity: Int, _ position: Int) throws -> (storage: KVStorage, holder: Any?)
    private var kvGrow: KVGrowHandler?
    /// Called after every storage change (plans re-bind at once, so no plan keeps a no-copy alias of a released MLX
    /// buffer). Single-threaded use: never change the storage while a plan has steps in flight.
    private var kvListeners: [() -> Void] = []
    public func addKVListener(_ f: @escaping () -> Void) { kvListeners.append(f) }
    private func kvChanged() {
        kvGeneration += 1
        for f in kvListeners { f() }
    }

    let baseLog2: Float
    let scale: Float
    /// Last character of the GPU architecture name; selects the attention kernel as MLX does (AttentionPolicy).
    public let gpuClass: Character

    /// The local Hugging Face snapshot (macOS only; the iOS app passes its own Documents/models directory).
    public static func defaultModelDirectory() -> URL? {
        #if os(macOS)
        let snaps = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache/huggingface/hub/models--mlx-community--Qwen3-0.6B-4bit/snapshots")
        guard let d = try? FileManager.default.contentsOfDirectory(atPath: snaps.path).sorted().first else { return nil }
        return snaps.appendingPathComponent(d)
        #else
        return nil
        #endif
    }

    public init(modelDirectory: URL, maxContext: Int, context: MetalContext? = nil, kvMode: KVMode = .owned) throws {
        let tCfg = DispatchTime.now().uptimeNanoseconds  // EXP-0033 stage timing
        let cfg = try JSONDecoder().decode(
            Qwen3Config.self, from: Data(contentsOf: modelDirectory.appendingPathComponent("config.json")))
        guard cfg.quantization.bits == 4, cfg.quantization.group_size == 64, cfg.head_dim == 128,
            cfg.tie_word_embeddings, cfg.hidden_size % 512 == 0, cfg.intermediate_size % 512 == 0
        else { throw NativeError.unsupported("config (needs 4-bit g64, head_dim 128, tied embeddings)") }
        config = cfg
        let cfgSeconds = Double(DispatchTime.now().uptimeNanoseconds - tCfg) / 1e9
        ctx = try context ?? MetalContext()
        kernels = Kernels(ctx)
        let dev = ctx.device
        let stages = ctx.stages  // EXP-0033 stage timing
        stages.record("engine_config", cfgSeconds)
        let stWeights = stages.begin("engine_weights_map")
        let weights = try SafeTensorsFile(
            url: modelDirectory.appendingPathComponent("model.safetensors"), device: dev)
        self.weights = weights
        embed = try weights.quantized("model.embed_tokens")
        finalNorm = try weights.ref("model.norm.weight")
        layers = try (0 ..< cfg.num_hidden_layers).map { l in
            let p = "model.layers.\(l)."
            return Layer(
                inputNorm: try weights.ref(p + "input_layernorm.weight"),
                postNorm: try weights.ref(p + "post_attention_layernorm.weight"),
                qNorm: try weights.ref(p + "self_attn.q_norm.weight"),
                kNorm: try weights.ref(p + "self_attn.k_norm.weight"),
                q: try weights.quantized(p + "self_attn.q_proj"), k: try weights.quantized(p + "self_attn.k_proj"),
                v: try weights.quantized(p + "self_attn.v_proj"), o: try weights.quantized(p + "self_attn.o_proj"),
                gate: try weights.quantized(p + "mlp.gate_proj"), up: try weights.quantized(p + "mlp.up_proj"),
                down: try weights.quantized(p + "mlp.down_proj"))
        }
        stages.end(stWeights)
        self.maxContext = maxContext
        let stArena = stages.begin("engine_arena_alloc")
        func buf(_ n: Int, _ bytes: Int = 2) -> MTLBuffer {
            dev.makeBuffer(length: max(n * bytes, 16), options: .storageModeShared)!
        }
        let D = cfg.hidden_size, I = cfg.intermediate_size
        let qd = cfg.num_attention_heads * cfg.head_dim, kd = cfg.num_key_value_heads * cfg.head_dim
        arena = Arena(
            x: buf(D), h: buf(D), xn: buf(D), hn: buf(D), q: buf(qd), k: buf(kd), qn: buf(qd), kn: buf(kd),
            qr: buf(qd), ao: buf(qd), r1: buf(D), r2: buf(D), g: buf(I), u: buf(I), a: buf(I), xf: buf(D),
            logits: buf(cfg.vocab_size), token: buf(1, 4), next: buf(1, 4),
            partials: buf(cfg.num_attention_heads * Self.maxAttentionBlocks * cfg.head_dim),
            sums: buf(cfg.num_attention_heads * Self.maxAttentionBlocks, 4),
            maxs: buf(cfg.num_attention_heads * Self.maxAttentionBlocks, 4))
        stages.end(stArena)
        gpuClass = dev.architecture.name.last ?? "?"
        self.kvMode = kvMode
        let stKV = stages.begin("engine_kv_alloc")
        if kvMode == .owned {
            (kCache, vCache) = try Self.allocateKVArena(dev, bytes: cfg.num_hidden_layers * kd * maxContext * 2)
            ownsKVArena = true
        } else {
            kCache = buf(8)
            vCache = buf(8)
            ownsKVArena = false
        }
        stages.end(stKV)
        baseLog2 = log2(cfg.rope_theta)
        scale = 1.0 / Float(cfg.head_dim).squareRoot()
        kv = KVStorage(keys: [], values: [], headStride: cfg.head_dim, posStride: kd, capacity: 0, label: "none")
        if ownsKVArena { kv = ownedKVStorage }
        let a = arena
        warmResidencyAsync(
            [weights.buffer, kCache, vCache, a.x, a.h, a.xn, a.hn, a.q, a.k, a.qn, a.kn, a.qr, a.ao, a.r1, a.r2, a.g, a.u,
                a.a, a.xf, a.logits, a.token, a.next, a.partials, a.sums, a.maxs],
            stage: "residency_warm_engine")
    }

    static func allocateKVArena(_ dev: MTLDevice, bytes: Int) throws -> (MTLBuffer, MTLBuffer) {
        guard let kc = dev.makeBuffer(length: bytes, options: .storageModeShared),
            let vc = dev.makeBuffer(length: bytes, options: .storageModeShared)
        else { throw NativeError.unsupported("KV cache allocation of \(bytes) bytes x2") }
        return (kc, vc)
    }

    /// The engine-owned arena as a storage description (position-major).
    var ownedKVStorage: KVStorage {
        KVStorage(
            keys: (0 ..< layers.count).map { BufferRef(kCache, offset: $0 * layerCacheBytes) },
            values: (0 ..< layers.count).map { BufferRef(vCache, offset: $0 * layerCacheBytes) },
            headStride: config.head_dim, posStride: kvStride, capacity: maxContext, label: "native-position-major")
    }

    /// EXP-0033 part 4: decode from here on uses the engine-owned position-major arena (allocated now if this
    /// .inPlace engine has none yet; a fallback request). Drops any attached external storage.
    public func useOwnedKV() throws {
        if !ownsKVArena {
            (kCache, vCache) = try Self.allocateKVArena(
                ctx.device, bytes: config.num_hidden_layers * kvStride * maxContext * 2)
            ownsKVArena = true
        }
        kvHolder = nil
        kvGrow = nil
        if kv.label != "native-position-major" {
            kv = ownedKVStorage
            kvChanged()
        }
    }

    /// EXP-0033 part 4: decode from position `position` on reads and appends K/V in `storage` (e.g. MLX's evaluated,
    /// pre-sized KVCacheSimple storage wrapped without a copy). `holder` is kept alive until the next attach / detach.
    /// The caller guarantees nothing else reads or writes the storage while this engine decodes.
    public func attachKV(_ storage: KVStorage, position: Int, holder: Any?) {
        Self.checkAttachable(storage, layers: layers.count, position: position)
        kv = storage
        kvHolder = holder
        kvGrow = nil
        self.position = position
        kvChanged()
    }

    static func checkAttachable(_ storage: KVStorage, layers: Int, position: Int) {
        precondition(storage.keys.count == layers && storage.values.count == layers)
        precondition(position <= storage.capacity && storage.headStride >= 0 && storage.posStride > 0)
        precondition(storage.headStride % 8 == 0 && storage.posStride % 8 == 0, "16-byte aligned rows")
    }

    /// EXP-0042: the grow handler of the currently attached external storage (cleared by the next attach, detach or
    /// useOwnedKV). Without one, ensureKVCapacity past the capacity throws contextFull, as decode does.
    public func setKVGrowHandler(_ h: KVGrowHandler?) {
        precondition(h == nil || kvHolder != nil, "a grow handler belongs to attached external storage")
        kvGrow = h
    }

    /// EXP-0042: number of storage growths since creation (diagnostics).
    public private(set) var kvGrowCount = 0

    /// EXP-0042: makes the current KV storage hold at least `n` positions. No-op when it already does. Otherwise the
    /// attached storage's grow handler replaces it by a larger one with positions 0 ..< position unchanged, the engine
    /// re-attaches at the same position, and every plan / verifier re-binds (kvGeneration). Without a handler: throws
    /// contextFull (the engine-owned arena has a fixed capacity, maxContext). Never call with a command buffer of this
    /// engine in flight (PlanRunner.run, VerifyRunner.forward and SpecDecoder.generate return with none).
    public func ensureKVCapacity(_ n: Int) throws {
        guard n > kv.capacity else { return }
        guard let grow = kvGrow else { throw NativeError.contextFull(kv.capacity) }
        let (s, h) = try grow(n, position)
        Self.checkAttachable(s, layers: layers.count, position: position)
        guard s.capacity >= n else {
            throw NativeError.unsupported("KV grow handler returned capacity \(s.capacity) < \(n)")
        }
        kv = s
        kvHolder = h
        kvGrowCount += 1
        kvChanged()
    }

    /// Releases attached external storage (before the next request's MLX prefill, so two requests' caches are never
    /// alive together). The engine-owned arena, if any, stays the storage.
    public func detachKV() {
        guard kvHolder != nil else { return }
        kvHolder = nil
        kvGrow = nil
        if ownsKVArena {
            kv = ownedKVStorage
        } else {
            kv = KVStorage(
                keys: [], values: [], headStride: config.head_dim, posStride: kvStride, capacity: 0, label: "none")
        }
        position = 0
        kvChanged()
    }

    /// EXP-0033: Metal makes an allocation resident when the first submitted command buffer uses it; for the mmapped
    /// weights that first use costs about 30 ms (diagnostic OSCILLA_DIAG_PREWARM in BaselineBench), paid by the first
    /// decode step. This starts that work on a background queue (one blit command buffer that reads 16 bytes of each
    /// buffer into a scratch buffer, committed on ctx.queue and waited for there), so it overlaps with what the caller
    /// does next (the MLX prefill). No result depends on it: the blit writes only its own scratch buffer, and every
    /// later command buffer is ordered by Metal's hazard tracking as before. OSCILLA_RESIDENCY_WARM=off disables it.
    /// The background duration is recorded as `stage` (not on the caller's path).
    public func warmResidencyAsync(_ buffers: [MTLBuffer], stage: StaticString) {
        if ProcessInfo.processInfo.environment["OSCILLA_RESIDENCY_WARM"] == "off" { return }
        let box = ResidencyWarmBox(ctx: ctx, buffers: buffers)
        DispatchQueue.global(qos: .userInitiated).async {
            box.ctx.stages.measure(stage) {
                autoreleasepool {
                    guard let cb = box.ctx.queue.makeCommandBuffer(), let blit = cb.makeBlitCommandEncoder(),
                        let scratch = box.ctx.device.makeBuffer(length: 16, options: .storageModeShared)
                    else { return }
                    for b in box.buffers { blit.copy(from: b, sourceOffset: 0, to: scratch, destinationOffset: 0, size: 16) }
                    blit.endEncoding()
                    cb.commit()
                    cb.waitUntilCompleted()
                }
            }
        }
    }

    /// Bytes of one layer's K (or V) cache region.
    public var layerCacheBytes: Int { maxContext * kvStride * 2 }
    /// Elements per cached position (all KV heads).
    public var kvStride: Int { config.num_key_value_heads * config.head_dim }

    public func reset() { position = 0 }

    /// Capacity (positions) of the current KV storage.
    public var kvCapacity: Int { kv.capacity }

    /// Overwrite the position counter (tests that preload MLX's cache contents).
    public func setPosition(_ p: Int) { position = p }

    /// Encodes one transformer layer for the token at position `pos`: reads arena.x, writes arena.x.
    public func encodeLayer(_ enc: MTLComputeCommandEncoder, layer l: Int, pos: Int) {
        let c = config, L = layers[l], a = arena, K = kernels
        let D = c.hidden_size, hd = c.head_dim, nq = c.num_attention_heads, nkv = c.num_key_value_heads
        func r(_ b: MTLBuffer) -> BufferRef { BufferRef(b) }
        let s = kv  // EXP-0033 part 4: the current KV storage (engine-owned position-major or MLX's head-major)
        let kLayer = s.keys[l]
        let vLayer = s.values[l]
        let slot = pos * s.posStride * 2  // byte offset of position `pos`, head 0, in this layer's cache

        K.rmsNorm(enc, x: r(a.x), w: L.inputNorm, out: r(a.xn), rows: 1, d: D, eps: c.rms_norm_eps)
        K.qmv(enc, L.q, x: r(a.xn), y: r(a.q))
        K.qmv(enc, L.k, x: r(a.xn), y: r(a.k))
        // v_proj writes straight into this position's V-cache slot (the KV append). Heads adjacent (position-major):
        // one qmv; otherwise one qmv per head over that head's rows (the same per-row arithmetic).
        if s.headStride == hd {
            K.qmv(enc, L.v, x: r(a.xn), y: vLayer.advanced(by: slot))
        } else {
            for h in 0 ..< nkv {
                K.qmv(enc, L.v.rows(h * hd, hd), x: r(a.xn), y: vLayer.advanced(by: slot + h * s.headStride * 2))
            }
        }
        K.rmsNorm(enc, x: r(a.q), w: L.qNorm, out: r(a.qn), rows: nq, d: hd, eps: c.rms_norm_eps)
        K.rmsNorm(enc, x: r(a.k), w: L.kNorm, out: r(a.kn), rows: nkv, d: hd, eps: c.rms_norm_eps)
        K.rope(
            enc, x: r(a.qn), out: r(a.qr), heads: nq, d: hd, offset: pos, baseLog2: baseLog2, outHeadStride: hd)
        K.rope(
            enc, x: r(a.kn), out: kLayer.advanced(by: slot), heads: nkv, d: hd, offset: pos, baseLog2: baseLog2,
            outHeadStride: s.headStride)
        switch AttentionPolicy.choose(gpuClass: gpuClass, keys: pos + 1, qHeads: nq, kvHeads: nkv) {
        case .onePass:
            K.attention(
                enc, q: r(a.qr), kCache: kLayer, vCache: vLayer, out: r(a.ao), qHeads: nq, kvHeads: nkv, n: pos + 1,
                kvHeadStride: s.headStride, seqStride: s.posStride, scale: scale)
        case .twoPass(let blocks):
            K.attentionTwoPass(
                enc, q: r(a.qr), kCache: kLayer, vCache: vLayer, out: r(a.ao), partials: r(a.partials),
                sums: r(a.sums), maxs: r(a.maxs), qHeads: nq, kvHeads: nkv, n: pos + 1, blocks: blocks,
                kvHeadStride: s.headStride, seqStride: s.posStride, scale: scale)
        }
        K.qmv(enc, L.o, x: r(a.ao), y: r(a.r1))
        K.add(enc, a: r(a.x), b: r(a.r1), out: r(a.h), n: D)
        K.rmsNorm(enc, x: r(a.h), w: L.postNorm, out: r(a.hn), rows: 1, d: D, eps: c.rms_norm_eps)
        K.qmv(enc, L.gate, x: r(a.hn), y: r(a.g))
        K.qmv(enc, L.up, x: r(a.hn), y: r(a.u))
        K.swiglu(enc, gate: r(a.g), up: r(a.u), out: r(a.a), n: c.intermediate_size)
        K.qmv(enc, L.down, x: r(a.a), y: r(a.r2))
        K.add(enc, a: r(a.h), b: r(a.r2), out: r(a.x), n: D)
    }

    /// Encodes the tail: final norm, tied head, argmax into arena.next.
    public func encodeHead(_ enc: MTLComputeCommandEncoder) {
        let a = arena
        kernels.rmsNorm(
            enc, x: BufferRef(a.x), w: finalNorm, out: BufferRef(a.xf), rows: 1, d: config.hidden_size,
            eps: config.rms_norm_eps)
        kernels.qmv(enc, embed, x: BufferRef(a.xf), y: BufferRef(a.logits))
        kernels.argmax(enc, x: BufferRef(a.logits), n: config.vocab_size, result: BufferRef(a.next))
    }

    /// One decode step: token at the current position in, greedy next token out. Advances the position.
    @discardableResult
    public func step(token: UInt32) throws -> UInt32 {
        guard position < kv.capacity else { throw NativeError.contextFull(kv.capacity) }
        arena.token.contents().storeBytes(of: token, as: UInt32.self)
        let cb = ctx.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder(dispatchType: .serial)!
        kernels.embed(enc, table: embed, token: BufferRef(arena.token), out: BufferRef(arena.x))
        for l in 0 ..< layers.count {
            encodeLayer(enc, layer: l, pos: position)
        }
        encodeHead(enc)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let e = cb.error { throw e }
        position += 1
        return arena.next.contents().load(as: UInt32.self)
    }

    /// Prefill handoff (round 2): copy a KV cache computed elsewhere (stock MLX prefill) for positions 0..<n into the
    /// preallocated position-major cache, once, then continue decoding natively at position n.
    /// Source layout per layer: `k.<l>` and `v.<l>` bf16 [n, kvHeads, headDim] (position-major), any alignment.
    /// Cost: one host memcpy of n * layers * 2 * kvHeads * headDim * 2 bytes (114,688 B per position for
    /// Qwen3-0.6B) into shared memory; no per-token copies afterwards.
    /// Returns the number of bytes copied.
    @discardableResult
    public func loadPrefill(
        n: Int, keys: (Int) throws -> UnsafeRawPointer, values: (Int) throws -> UnsafeRawPointer
    ) throws -> Int {
        guard n <= maxContext else { throw NativeError.contextFull(maxContext) }
        try useOwnedKV()
        let bytes = n * kvStride * 2
        for l in 0 ..< layers.count {
            memcpy(kCache.contents() + l * layerCacheBytes, try keys(l), bytes)
            memcpy(vCache.contents() + l * layerCacheBytes, try values(l), bytes)
        }
        position = n
        return 2 * bytes * layers.count
    }

    /// Prefill handoff, one layer at a time (in-process MLX handoff on device): copies n positions of layer l's
    /// position-major K and V. Call for every layer, then `setPosition(n)`.
    public func loadPrefillLayer(_ l: Int, n: Int, keys: UnsafeRawPointer, values: UnsafeRawPointer) {
        precondition(n <= maxContext)
        precondition(ownsKVArena && kv.label == "native-position-major", "call useOwnedKV() first")
        memcpy(kCache.contents() + l * layerCacheBytes, keys, n * kvStride * 2)
        memcpy(vCache.contents() + l * layerCacheBytes, values, n * kvStride * 2)
    }

    /// One layer's K or V for the GPU handoff: bf16 element (head h, position p, j) at
    /// ref + 2 * (h * headStride + p * posStride + j) (strides in elements).
    public struct HandoffSource: @unchecked Sendable {
        public let ref: BufferRef
        public let headStride: Int
        public let posStride: Int
        public init(_ ref: BufferRef, headStride: Int, posStride: Int) {
            self.ref = ref
            self.headStride = headStride
            self.posStride = posStride
        }
    }

    /// EXP-0033 GPU prefill handoff: for every layer, copies positions 0 ..< n of K and V from strided bf16 sources
    /// (MLX's cache storage wrapped without a copy) into this cache with the bit-exact copy kernel: one command buffer,
    /// 2 x layers dispatches, committed on ctx.queue and returned without waiting. The queue is in order, so decode
    /// steps committed later on ctx.queue run after the copy. The caller keeps the sources alive (and unmodified)
    /// until the command buffer completes. Sets position = n.
    public func commitPrefillCopy(n: Int, keys: [HandoffSource], values: [HandoffSource]) throws -> MTLCommandBuffer {
        guard n <= maxContext else { throw NativeError.contextFull(maxContext) }
        precondition(keys.count == layers.count && values.count == layers.count)
        try useOwnedKV()
        let cb = ctx.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        let nkv = config.num_key_value_heads, hd = config.head_dim
        for l in 0 ..< layers.count {
            for (s, cache) in [(keys[l], kCache), (values[l], vCache)] {
                kernels.handoffCopy(
                    enc, src: s.ref, dst: BufferRef(cache, offset: l * layerCacheBytes), n: n, srcHeadStride: s.headStride,
                    srcPosStride: s.posStride, heads: nkv, headDim: hd)
            }
        }
        enc.endEncoding()
        cb.commit()
        position = n
        return cb
    }

    /// Bytes of the KV cache allocated at creation (both K and V, all layers).
    public var kvCacheBytes: Int { ownsKVArena ? 2 * config.num_hidden_layers * layerCacheBytes : 0 }

    /// Prefill handoff from a safetensors file written by experiments/EXP-0031/tools/parity.py (Mac harness).
    @discardableResult
    public func loadPrefill(file: SafeTensorsFile) throws -> Int {
        let n = try file.info("k.0").shape[0]
        for l in 0 ..< layers.count {
            for name in ["k.\(l)", "v.\(l)"] {
                let i = try file.info(name)
                guard i.dtype == "BF16", i.shape == [n, config.num_key_value_heads, config.head_dim] else {
                    throw NativeError.unsupported("prefill tensor \(name) \(i.dtype) \(i.shape)")
                }
            }
        }
        return try loadPrefill(n: n, keys: { try file.rawPointer("k.\($0)") }, values: { try file.rawPointer("v.\($0)") })
    }

    /// Logits of the last step, bf16 widened to Float (exact).
    public func logits() -> [Float] { readBF16(arena.logits, count: config.vocab_size) }

    public func readBF16(_ b: MTLBuffer, offset: Int = 0, count: Int) -> [Float] {
        let p = (b.contents() + offset).bindMemory(to: UInt16.self, capacity: count)
        return (0 ..< count).map { bf16ToFloat(p[$0]) }
    }

    public func readBF16Bits(_ b: MTLBuffer, offset: Int = 0, count: Int) -> [UInt16] {
        let p = (b.contents() + offset).bindMemory(to: UInt16.self, capacity: count)
        return Array(UnsafeBufferPointer(start: p, count: count))
    }
}

extension QuantizedMatrix {
    /// Rows r0 ..< r0 + count as a matrix of their own (views into the same buffers; per-row arithmetic unchanged).
    func rows(_ r0: Int, _ count: Int) -> QuantizedMatrix {
        QuantizedMatrix(
            weight: weight.advanced(by: r0 * k / 2), scales: scales.advanced(by: r0 * (k / 64) * 2),
            biases: biases.advanced(by: r0 * (k / 64) * 2), n: count, k: k)
    }
}
