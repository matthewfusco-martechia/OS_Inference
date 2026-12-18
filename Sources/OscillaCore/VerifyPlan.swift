// EXP-0031 S5: native multi-row verify forward. M = 2..16 tokens appended to the KV cache in one forward, logits for
// all M rows, argmax of every row and the accept step on the GPU; the host reads 8 bytes {accepted, next} (plus the
// M argmaxes if it wants them). Built like DecodePlan: dispatch records prebuilt per (M, attention split), constants
// in one buffer, encoding replays the records. Rollback / trim = setting the cache length (model.position) back: the
// cache is position-major and attention reads only positions < length, so trimmed slots are never read and are
// overwritten by the next forward. No copies.
//
// Arithmetic: every op is the one-row decode op applied per row (EXP-0037: the layer matvecs ARE the decode kernels
// qmv_q4 / qmv_q4_multi run with the input row on grid x; the output head qmm_q4_mrow repeats qmv_q4 per row; norms,
// RoPE, SwiGLU, adds are per row; attention row m is the one-row kernel at key count pos + m + 1, with the one-pass /
// two-pass choice made per row exactly as AttentionPolicy makes it for decode). So each row's logits are expected to
// be bit-identical to the one-row path fed the same tokens (tested).
// Per call: 1 + 28 x 10 + 3 = 284 dispatches with all rows one-pass (+2 per layer per attention kernel added when
// rows straddle MLX's two-pass threshold, +1 per layer when all rows are two-pass).
// EXP-0035: the runner follows the current KV storage of the engine (NativeQwen3.kv): the dispatch lists bind the
// K / V region of each layer in that storage and are rebuilt when kvGeneration of the engine changes (an engine that
// allocates its arena on demand, or re-attaches). EXP-0037: the verify kernels address K / V through the strides of
// that storage (rope_qk_mrow_hs: K at position stride and head stride; qmv_q4_multi matrix 2: V into slot pos + m with
// the head mapping of decode; attention: head and position strides), so the engine-owned position-major arena and
// MLX head-major storage in place (EXP-0033 part 4) are both supported; checkStorage rewrites the layout constants.
// EXP-0037 K2: attention by row tiles (sdpa_rows_one_pass / sdpa_rows_two_pass_1, AttentionRows.metal.swift): one
// simdgroup loads each K / V element once for MT rows x both query heads of a GQA group; every (row, head) keeps the
// one-query kernel's partition, order and reductions at its own key count (bit-identical, tested). Tile per row count
// from rowTile(_:twoPass:); off (per-row kernels) with rowTiles = false or OSCILLA_VERIFY_ROW_TILES=0.
// EXP-0049: K1 for o / gate-up / down is switchable too: rowsOnGrid = false or OSCILLA_VERIFY_ROWS_GRID=0 encodes them
// by qmm_q4_mrow as before EXP-0037 (q/k/v and RoPE stay stride-addressed, so in-place storage still works).
// EXP-0041 (default OFF until gated): with weightTiles = true or OSCILLA_VERIFY_WEIGHT_TILES=1 (or =2|4|8 to force a
// tile), M >= 2 rows run the matvecs (q/k/v, o, gate/up, down) and the output head by qmm_q4_rows
// (QMMRows.metal.swift): weights loaded and decoded once per tile of MT rows, each (row, input row) with qmv_q4's
// arithmetic (bit-identical in a safe build, which math mode mixed uses for matvecs; tested). Never in math modes
// relaxed / fast, where the lab found rows not identical. Takes precedence over rowsOnGrid where on.
// EXP-0041 wide verify: maxM up to 64 (was 16). qmm_q4_mrow is instantiated for M <= 16 only, so an M > 16 forward
// without weight tiles runs the head (and, with rowsOnGrid = false, o / gate-up / down) by the decode kernels with the
// input row on grid x (qmv_q4: bit-identical to one-row decode, EXP-0037). Attention, norms, argmax and accept have
// no row cap. Callers with maxM <= 16 build exactly the lists they built before.
#if !OSCILLA_APP_SINGLE_MODULE  // the iOS bench app compiles these sources into one module
import OscillaKernels
#endif
import Foundation
import Metal

public final class VerifyRunner: @unchecked Sendable {
    public let model: NativeQwen3
    public let maxM: Int
    let dev: MTLDevice
    // M-row arena
    let x, h, xn, hn, q, k, qn, kn, qr, ao, r1, r2, g, u, a, xf: MTLBuffer
    public let logits: MTLBuffer  // [maxM][vocab] bf16
    public let tokens: MTLBuffer  // u32 [maxM]
    public let result: MTLBuffer  // u32 [2 + maxM]: accepted, next, argmax[0..M-1]
    public let nextToken: MTLBuffer  // u32
    let params: MTLBuffer  // {pos, m, n0 = pos + 1, pad}
    let partials, sums, maxs: MTLBuffer
    let constants: MTLBuffer
    let coff: [String: Int]
    var cache: [Int: ContiguousArray<DecodePlan.Dispatch>] = [:]  // key: M * 128 + onePassRows (onePassRows <= M <= 64)
    /// EXP-0037 K2: attention of the verify rows by row tiles (default on where instantiated: head_dim 128, GQA 2).
    public var rowTiles: Bool = ProcessInfo.processInfo.environment["OSCILLA_VERIFY_ROW_TILES"] != "0" {
        didSet { if rowTiles != oldValue { cache.removeAll() } }
    }
    /// EXP-0041: matvecs and head of M >= 2 rows by weight tiles (qmm_q4_rows). Default OFF until EXP-0041 is gated.
    /// OSCILLA_VERIFY_WEIGHT_TILES: unset / "0" off, "1" on with the policy of weightTile(_:), "2" / "4" / "8" on with
    /// that tile forced (diagnostics).
    public var weightTiles: Bool = ["1", "2", "4", "8"].contains(ProcessInfo.processInfo.environment["OSCILLA_VERIFY_WEIGHT_TILES"] ?? "0") {
        didSet { if weightTiles != oldValue { cache.removeAll() } }
    }
    /// EXP-0041 diagnostics: force one tile size (nil = policy).
    public var forcedWeightTile: Int? = ProcessInfo.processInfo.environment["OSCILLA_VERIFY_WEIGHT_TILES"].flatMap { Int($0) }
        .flatMap { [2, 4, 8].contains($0) ? $0 : nil } {
        didSet { if forcedWeightTile != oldValue { cache.removeAll() } }
    }
    /// EXP-0049 switch for EXP-0037 K1: o, gate/up and down by the decode kernels with the input row on grid x (default)
    /// or, with rowsOnGrid = false or OSCILLA_VERIFY_ROWS_GRID=0, by qmm_q4_mrow as before EXP-0037. q/k/v and RoPE keep
    /// the stride-addressed kernels either way (in-place KV storage needs them; EXP-0042's address-only runner).
    public var rowsOnGrid: Bool = ProcessInfo.processInfo.environment["OSCILLA_VERIFY_ROWS_GRID"] != "0" {
        didSet { if rowsOnGrid != oldValue { cache.removeAll() } }
    }
    public private(set) var lastDispatchCount = 0
    /// EXP-0035: the kvGeneration of the engine that the cached dispatch lists were built for.
    private var builtKVGeneration = -1
    /// EXP-0035: GPU time (gpuEndTime - gpuStartTime) of the last forward command buffer.
    public private(set) var lastGPUSeconds = 0.0

    /// Largest M of qmm_q4_mrow (its instantiation); wider forwards use grid-x qmv_q4 where it would run.
    static let mrowMax = 16
    /// Largest verify width (EXP-0041 wide verify; the arena grows linearly, logits 2 x vocab bytes per row).
    public static let widestM = 64

    public init(model m: NativeQwen3, maxM: Int = 16) throws {
        precondition(maxM >= 1 && maxM <= Self.widestM, "verify runner supports M <= \(Self.widestM)")
        // EXP-0035 / EXP-0037: any engine and any KV storage with strides that are multiples of 8 (checkStorage).
        let tInit = DispatchTime.now().uptimeNanoseconds  // EXP-0033 stage timing
        let spInit = NativeSignpost.signposter.beginInterval("verify_init")
        model = m
        self.maxM = maxM
        dev = m.ctx.device
        let c = m.config
        func buf(_ n: Int, _ bytes: Int = 2) -> MTLBuffer { m.ctx.device.makeBuffer(length: max(n * bytes, 16), options: .storageModeShared)! }
        let D = c.hidden_size, I = c.intermediate_size, qd = c.num_attention_heads * c.head_dim
        let kd = c.num_key_value_heads * c.head_dim
        x = buf(maxM * D); h = buf(maxM * D); xn = buf(maxM * D); hn = buf(maxM * D)
        q = buf(maxM * qd); k = buf(maxM * kd); qn = buf(maxM * qd); kn = buf(maxM * kd); qr = buf(maxM * qd)
        ao = buf(maxM * qd); r1 = buf(maxM * D); r2 = buf(maxM * D)
        g = buf(maxM * I); u = buf(maxM * I); a = buf(maxM * I); xf = buf(maxM * D)
        logits = buf(maxM * c.vocab_size)
        tokens = buf(maxM, 4); result = buf(2 + maxM, 4); nextToken = buf(1, 4); params = buf(4, 4)
        let mb = NativeQwen3.maxAttentionBlocks
        partials = buf(maxM * c.num_attention_heads * mb * c.head_dim)
        sums = buf(maxM * c.num_attention_heads * mb, 4); maxs = buf(maxM * c.num_attention_heads * mb, 4)
        var bytes = [UInt8]()
        var offs: [String: Int] = [:]
        func put<V>(_ name: String, _ v: V) {
            while bytes.count % 16 != 0 { bytes.append(0) }
            offs[name] = bytes.count
            withUnsafeBytes(of: v) { bytes.append(contentsOf: $0) }
        }
        put("K_D", Int32(D)); put("K_I", Int32(I)); put("K_QD", Int32(qd)); put("eps", c.rms_norm_eps)
        put("axisD", UInt32(D)); put("axisHD", UInt32(c.head_dim)); put("base", m.baseLog2)
        put("kvStride", UInt32(m.kvStride)); put("gqa", Int32(c.num_attention_heads / c.num_key_value_heads))
        put("kvHeadStride", UInt32(c.head_dim)); put("seqStride", UInt32(m.kvStride)); put("scale", m.scale)
        put("vocab", UInt32(c.vocab_size)); put("nq", UInt32(c.num_attention_heads)); put("nkv", UInt32(c.num_key_value_heads))
        // EXP-0037 layout constants of the current storage (with kvStride, kvHeadStride, seqStride: rewritten by
        // writeLayout); position-major values until then. The head-mapped V store needs headDim % 8 == 0.
        precondition(c.head_dim % 8 == 0, "qmv_q4_multi head-mapped V store needs headDim % (SG * ROWS) == 0")
        put("vSlot", Int32(m.kvStride)); put("vHead", SIMD2<Int32>(Int32(c.head_dim), Int32(c.head_dim)))
        put("kHeadStride", UInt32(c.head_dim)); put("zero", Int32(0))
        put("boundsQKV", SIMD2<Int32>(Int32(qd), Int32(qd + kd)))
        put("ysQKV", SIMD3<Int32>(Int32(qd), Int32(kd), Int32(m.kvStride)))
        put("boundsGU", SIMD2<Int32>(Int32(I), Int32(2 * I)))
        put("ysGU", SIMD3<Int32>(Int32(I), Int32(I), Int32(I)))
        put("boundsO", SIMD2<Int32>(Int32(D), Int32(D))); put("ysD", SIMD3<Int32>(Int32(D), Int32(D), Int32(D)))
        put("boundsH", SIMD2<Int32>(Int32(c.vocab_size), Int32(c.vocab_size)))
        put("ysH", SIMD3<Int32>(Int32(c.vocab_size), Int32(c.vocab_size), Int32(c.vocab_size)))
        for mm in 1 ... maxM {
            put("M\(mm)", Int32(mm))
            put("nqRows\(mm)", UInt32(mm * c.num_attention_heads))
        }
        for b in 0 ... maxM { put("row\(b)", Int32(b)) }
        if case .twoPass(let bl) = AttentionPolicy.choose(gpuClass: m.gpuClass, keys: 4096, qHeads: c.num_attention_heads,
            kvHeads: c.num_key_value_heads) { put("blocks", Int32(bl)) } else { put("blocks", Int32(32)) }
        coff = offs
        constants = bytes.withUnsafeBytes { m.ctx.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
        m.warmResidencyAsync(
            [x, h, xn, hn, q, k, qn, kn, qr, ao, r1, r2, g, u, a, xf, logits, tokens, result, nextToken, params, partials,
                sums, maxs, constants], stage: "residency_warm_verify")  // EXP-0033
        NativeSignpost.signposter.endInterval("verify_init", spInit)
        m.ctx.stages.record("verify_init", Double(DispatchTime.now().uptimeNanoseconds &- tInit) / 1e9)
    }

    /// Number of leading rows (of M, starting at cache length pos) whose attention MLX's routing runs one-pass.
    func onePassRows(pos: Int, m: Int) -> Int {
        let c = model.config
        var s = 0
        while s < m,
            AttentionPolicy.choose(gpuClass: model.gpuClass, keys: pos + s + 1, qHeads: c.num_attention_heads,
                kvHeads: c.num_key_value_heads) == .onePass
        { s += 1 }
        // MLX's rule is monotone in the key count; rows after the first two-pass row are all two-pass.
        return s
    }

    func blocksFor(keys: Int) -> Int {
        let c = model.config
        if case .twoPass(let b) = AttentionPolicy.choose(gpuClass: model.gpuClass, keys: keys, qHeads: c.num_attention_heads,
            kvHeads: c.num_key_value_heads) { return b }
        return 32
    }

    /// EXP-0037 K2: rows per tile for `rows` verify rows of one attention kind, nil = the per-row kernel. Only the
    /// instantiated shape (head_dim 128, two query heads per KV head) has tiles. MT = 1 (one row, both heads of the GQA
    /// group per K / V load) from 2 rows: the EXP-0037 lab found larger tiles slower at every M and not bit-identical
    /// in the relaxed build of math mode mixed, and the one-row case slower than the per-row kernel (half the
    /// threadgroups at one row).
    func rowTile(_ rows: Int, twoPass: Bool) -> Int? {
        let c = model.config
        guard rowTiles, c.head_dim == 128, c.num_attention_heads == 2 * c.num_key_value_heads else { return nil }
        return twoPass ? Self.twoPassTile(rows) : Self.onePassTile(rows)
    }
    static func onePassTile(_ rows: Int) -> Int? { rows >= 2 ? 1 : nil }
    static func twoPassTile(_ rows: Int) -> Int? { rows >= 2 ? 1 : nil }

    /// EXP-0041: input rows per weight tile for an M-row forward, nil = the EXP-0037 kernels (grid-x qmv for the layers,
    /// qmm_q4_mrow for the head). M = 1 keeps the decode kernels. Only in safe / mixed math (identity shown there).
    func weightTile(_ M: Int) -> Int? {
        guard weightTiles, M >= 2, model.ctx.mathMode == "safe" || model.ctx.mathMode == "mixed" else { return nil }
        return forcedWeightTile ?? Self.weightTilePolicy(M)
    }
    /// Policy from the EXP-0041 lab (Mac M5 Pro, 0.6B shapes): MT = 2 at M = 2, MT = 4 from M = 3.
    static func weightTilePolicy(_ M: Int) -> Int { M <= 2 ? 2 : 4 }

    func build(m M: Int, onePass s: Int) -> ContiguousArray<DecodePlan.Dispatch> {
        let mdl = model, c = mdl.config, ctx = mdl.ctx
        let tList = DispatchTime.now().uptimeNanoseconds  // EXP-0033 stage timing (lazy per-M dispatch list)
        defer { ctx.stages.record("verify_dispatch_list", Double(DispatchTime.now().uptimeNanoseconds - tList) / 1e9) }
        let D = c.hidden_size, I = c.intermediate_size, hd = c.head_dim
        let nq = c.num_attention_heads, nkv = c.num_key_value_heads
        var list = ContiguousArray<DecodePlan.Dispatch>()
        let C = constants
        func kk(_ n: String, _ i: Int) -> DecodePlan.Bind { .init(index: i, buffer: C, offset: coff[n]!, slot: .none) }
        func b(_ r: BufferRef, _ i: Int) -> DecodePlan.Bind { .init(index: i, buffer: r.buffer, offset: r.offset, slot: .none) }
        func b(_ x: MTLBuffer, _ i: Int, off: Int = 0) -> DecodePlan.Bind { .init(index: i, buffer: x, offset: off, slot: .none) }
        func add(_ name: String, _ binds: [DecodePlan.Bind], _ size: MTLSize, _ tg: MTLSize, groups: Bool = true) {
            list.append(.init(pipeline: ctx.pipeline(name), binds: ContiguousArray(binds), size: size, threadgroup: tg,
                threadgroups: groups))
        }
        func S(_ w: Int, _ h: Int = 1, _ d: Int = 1) -> MTLSize { MTLSize(width: w, height: h, depth: d) }
        let normTG = ((D / 4 + 31) / 32) * 32
        let wt = weightTile(M)
        // EXP-0041 wide verify: qmm_q4_mrow covers M <= 16; above that the decode kernel with rows on grid x.
        let gridRows = rowsOnGrid || M > Self.mrowMax
        /// EXP-0041: one weight-tile dispatch for up to three matrices sharing x (the bindings of qmv_q4_multi).
        func rows(_ mt: Int, _ m0: QuantizedMatrix, _ y0: BufferRef, _ m1: QuantizedMatrix?, _ y1: BufferRef?,
                  _ m2: QuantizedMatrix?, _ y2: BufferRef?, x: MTLBuffer, kName: String, bounds: String, slot: String) {
            let a1 = m1 ?? m0, a2 = m2 ?? a1
            add("qmm_q4_rows_g64_sg2_r4_mt\(mt)_bf16", [
                b(m0.weight, 0), b(m0.scales, 1), b(m0.biases, 2), b(y0, 3),
                b(a1.weight, 4), b(a1.scales, 5), b(a1.biases, 6), b(y1 ?? y0, 7),
                b(a2.weight, 8), b(a2.scales, 9), b(a2.biases, 10), b(y2 ?? y1 ?? y0, 11),
                b(x, 12), kk(kName, 13), kk(bounds, 14), kk(slot, 15), b(params, 16), kk("vHead", 17),
            ], S((M + mt - 1) / mt, (m0.n + (m1?.n ?? 0) + (m2?.n ?? 0)) / 8), S(64))
        }
        func qmm(_ m0: QuantizedMatrix, _ y0: BufferRef, _ m1: QuantizedMatrix?, _ y1: BufferRef?, _ m2: QuantizedMatrix?,
                 _ y2: BufferRef?, x: MTLBuffer, kName: String, bounds: String, ys: String, rows: Int) {
            let a1 = m1 ?? m0, a2 = m2 ?? m0
            add("qmm_q4_mrow_g64_sg2_r4_m16_bf16", [
                b(m0.weight, 0), b(m0.scales, 1), b(m0.biases, 2), b(y0, 3),
                b(a1.weight, 4), b(a1.scales, 5), b(a1.biases, 6), b(y1 ?? y0, 7),
                b(a2.weight, 8), b(a2.scales, 9), b(a2.biases, 10), b(y2 ?? y0, 11),
                b(x, 12), kk(kName, 13), kk(bounds, 14), kk(ys, 15), b(params, 16),
            ], S(1, rows / 8), S(64))
        }
        add("embed_rms_norm_g64_n4_bf16", [
            b(mdl.embed.weight, 0), b(mdl.embed.scales, 1), b(mdl.embed.biases, 2), b(tokens, 3),
            b(mdl.layers[0].inputNorm, 4), b(x, 5), b(xn, 6), kk("K_D", 7), kk("eps", 8),
        ], S(M), S(normTG))
        for l in 0 ..< c.num_hidden_layers {
            let L = mdl.layers[l]
            // EXP-0035: the current storage of the engine (layout constants written by checkStorage before any encode).
            let kL = mdl.kv.keys[l]
            let vL = mdl.kv.values[l]
            // EXP-0037: q/k/v by the decode kernel with the input row on grid x; v row m into the slot of pos + m.
            // EXP-0041: or by weight tiles (same bindings, same V store).
            if let mt = wt {
                rows(mt, L.q, BufferRef(q), L.k, BufferRef(k), L.v, vL, x: xn, kName: "K_D", bounds: "boundsQKV", slot: "vSlot")
            } else {
                add("qmv_q4_multi_g64_sg2_r4_bf16", [
                    b(L.q.weight, 0), b(L.q.scales, 1), b(L.q.biases, 2), b(q, 3),
                    b(L.k.weight, 4), b(L.k.scales, 5), b(L.k.biases, 6), b(k, 7),
                    b(L.v.weight, 8), b(L.v.scales, 9), b(L.v.biases, 10), b(vL, 11),
                    b(xn, 12), kk("K_D", 13), kk("boundsQKV", 14), kk("vSlot", 15), b(params, 16), kk("vHead", 17),
                ], S(M, (L.q.n + L.k.n + L.v.n) / 8), S(64))
            }
            add("rms_norm_qk_n4_bf16", [
                b(q, 0), b(k, 1), b(L.qNorm, 2), b(L.kNorm, 3), b(qn, 4), b(kn, 5), kk("eps", 6), kk("axisHD", 7),
                kk("nqRows\(M)", 8),
            ], S(M * (nq + nkv)), S(32))
            add("rope_qk_mrow_hs_bf16", [
                b(qn, 0), b(kn, 1), b(qr, 2), b(kL, 3), b(params, 4), kk("base", 5), kk("nq", 6), kk("kvStride", 7),
                kk("kHeadStride", 8),
            ], S(hd / 2, nq + nkv, M), S(hd / 2), groups: false)
            if s > 0, let mt = rowTile(s, twoPass: false) {
                add("sdpa_rows_one_pass_d128_bn32_g2_mt\(mt)_bf16", [
                    b(qr, 0), b(kL, 1), b(vL, 2), b(ao, 3), kk("M\(s)", 4), b(params, 5, off: 8), kk("kvHeadStride", 6),
                    kk("seqStride", 7), kk("scale", 8), kk("row0", 9),
                ], S(nkv, (s + mt - 1) / mt), S(1024))
            } else if s > 0 {
                add("sdpa_one_query_d128_bn32_bf16", [
                    b(qr, 0), b(kL, 1), b(vL, 2), b(ao, 3), kk("gqa", 4), b(params, 5, off: 8), kk("kvHeadStride", 6),
                    kk("seqStride", 7), kk("scale", 8), kk("row0", 9),
                ], S(nq, s), S(1024))
            }
            if s < M {
                if let mt = rowTile(M - s, twoPass: true) {
                    add("sdpa_rows_two_pass_1_d128_g2_mt\(mt)_bf16", [
                        b(qr, 0), b(kL, 1), b(vL, 2), b(partials, 3), b(sums, 4), b(maxs, 5), b(params, 6, off: 8),
                        kk("kvHeadStride", 7), kk("seqStride", 8), kk("scale", 9), kk("row\(s)", 10), kk("M\(M - s)", 11),
                    ], S(nkv, (M - s + mt - 1) / mt, blocksPlanned), S(32))
                } else {
                    add("sdpa_two_pass_1_d128_bf16", [
                        b(qr, 0), b(kL, 1), b(vL, 2), b(partials, 3), b(sums, 4), b(maxs, 5), b(params, 6, off: 8),
                        kk("kvHeadStride", 7), kk("seqStride", 8), kk("scale", 9), kk("row\(s)", 10),
                    ], S(nkv, M - s, blocksPlanned), S(32, nq / nkv))
                }
                add("sdpa_two_pass_2_d128_bf16", [
                    b(partials, 0), b(sums, 1), b(maxs, 2), b(ao, 3), kk("blocks", 4), kk("row\(s)", 5),
                ], S(nq, M - s), S(1024))
            }
            if let mt = wt {
                rows(mt, L.o, BufferRef(r1), nil, nil, nil, nil, x: ao, kName: "K_QD", bounds: "boundsO", slot: "zero")
            } else if gridRows {
                add("qmv_q4_g64_sg2_r4_bf16", [
                    b(L.o.weight, 0), b(L.o.scales, 1), b(L.o.biases, 2), b(ao, 3), b(r1, 4), kk("K_QD", 5),
                ], S(M, L.o.n / 8), S(64))
            } else {
                qmm(L.o, BufferRef(r1), nil, nil, nil, nil, x: ao, kName: "K_QD", bounds: "boundsO", ys: "ysD", rows: L.o.n)
            }
            add("add_rms_norm_n4_bf16", [
                b(x, 0), b(r1, 1), b(L.postNorm, 2), b(h, 3), b(hn, 4), kk("eps", 5), kk("axisD", 6),
            ], S(M), S(normTG))
            if let mt = wt {
                rows(mt, L.gate, BufferRef(g), L.up, BufferRef(u), nil, nil, x: hn, kName: "K_D", bounds: "boundsGU", slot: "zero")
            } else if gridRows {
                add("qmv_q4_multi_g64_sg2_r4_bf16", [
                    b(L.gate.weight, 0), b(L.gate.scales, 1), b(L.gate.biases, 2), b(g, 3),
                    b(L.up.weight, 4), b(L.up.scales, 5), b(L.up.biases, 6), b(u, 7),
                    b(L.up.weight, 8), b(L.up.scales, 9), b(L.up.biases, 10), b(u, 11),
                    b(hn, 12), kk("K_D", 13), kk("boundsGU", 14), kk("zero", 15), b(params, 16), kk("vHead", 17),
                ], S(M, (L.gate.n + L.up.n) / 8), S(64))
            } else {
                qmm(L.gate, BufferRef(g), L.up, BufferRef(u), nil, nil, x: hn, kName: "K_D", bounds: "boundsGU",
                    ys: "ysGU", rows: L.gate.n + L.up.n)
            }
            add("swiglu_bf16", [b(g, 0), b(u, 1), b(a, 2)], S(M * I), S(256), groups: false)
            if let mt = wt {
                rows(mt, L.down, BufferRef(r2), nil, nil, nil, nil, x: a, kName: "K_I", bounds: "boundsO", slot: "zero")
            } else if gridRows {
                add("qmv_q4_g64_sg2_r4_bf16", [
                    b(L.down.weight, 0), b(L.down.scales, 1), b(L.down.biases, 2), b(a, 3), b(r2, 4), kk("K_I", 5),
                ], S(M, L.down.n / 8), S(64))
            } else {
                qmm(L.down, BufferRef(r2), nil, nil, nil, nil, x: a, kName: "K_I", bounds: "boundsO", ys: "ysD",
                    rows: L.down.n)
            }
            let last = l == c.num_hidden_layers - 1
            add("add_rms_norm_n4_bf16", [
                b(h, 0), b(r2, 1), last ? b(mdl.finalNorm, 2) : b(mdl.layers[l + 1].inputNorm, 2), b(x, 3),
                b(last ? xf : xn, 4), kk("eps", 5), kk("axisD", 6),
            ], S(M), S(normTG))
        }
        if let mt = wt {
            rows(mt, mdl.embed, BufferRef(logits), nil, nil, nil, nil, x: xf, kName: "K_D", bounds: "boundsH", slot: "zero")
        } else if M > Self.mrowMax {
            add("qmv_q4_g64_sg2_r4_bf16", [
                b(mdl.embed.weight, 0), b(mdl.embed.scales, 1), b(mdl.embed.biases, 2), b(xf, 3), b(logits, 4), kk("K_D", 5),
            ], S(M, mdl.embed.n / 8), S(64))
        } else {
            qmm(mdl.embed, BufferRef(logits), nil, nil, nil, nil, x: xf, kName: "K_D", bounds: "boundsH", ys: "ysH",
                rows: mdl.embed.n)
        }
        add("argmax_rows_tg1024_bf16", [b(logits, 0), b(result, 1), kk("vocab", 2)], S(M), S(1024))
        add("verify_accept", [b(result, 0), b(tokens, 1), kk("M\(M)", 2), b(nextToken, 3)], S(1), S(1))
        return list
    }
    /// EXP-0035: throws unless the engine has a KV storage the verify kernels can append to. EXP-0037: any layout with
    /// strides that are multiples of 8 elements (the position-major arena, or MLX head-major storage in place). On a
    /// storage change: rewrites the layout constants and drops the dispatch lists built for the older storage.
    public func checkStorage() throws {
        let s = model.kv
        guard s.keys.count == model.layers.count, s.posStride > 0, s.posStride % 8 == 0, s.headStride % 8 == 0 else {
            throw NativeError.unsupported(
                "M-row verify needs a KV storage with strides that are multiples of 8; engine storage is \(s.label) "
                    + "(\(s.keys.count) layers, head stride \(s.headStride), position stride \(s.posStride))")
        }
        if builtKVGeneration != model.kvGeneration {
            writeLayout(s)
            cache.removeAll()
            builtKVGeneration = model.kvGeneration
        }
    }

    /// EXP-0037: the layout constants of storage s, as DecodePlan.bindKV writes them: position stride (vSlot, kvStride,
    /// seqStride) and head stride (kvHeadStride, kHeadStride, vHead). Called by checkStorage, i.e. never while a forward
    /// of this runner is in flight (forward and profileOps wait for their command buffers).
    func writeLayout(_ s: NativeQwen3.KVStorage) {
        let hd = model.config.head_dim
        func put<V>(_ name: String, _ v: V) {
            withUnsafeBytes(of: v) { (constants.contents() + coff[name]!).copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
        }
        put("vSlot", Int32(s.posStride))
        put("kvStride", UInt32(s.posStride))
        put("seqStride", UInt32(s.posStride))
        put("kvHeadStride", UInt32(s.headStride))
        put("kHeadStride", UInt32(s.headStride))
        put("vHead", SIMD2<Int32>(Int32(hd), Int32(s.headStride)))
    }

    private var blocksPlanned: Int {
        let c = model.config
        if case .twoPass(let b) = AttentionPolicy.choose(gpuClass: model.gpuClass, keys: 4096, qHeads: c.num_attention_heads,
            kvHeads: c.num_key_value_heads) { return b }
        return 32
    }

    /// The dispatch list of an M-row forward at cache length `pos` (cached), with the params buffer written for it.
    func prepare(m M: Int, pos: Int) -> ContiguousArray<DecodePlan.Dispatch> {
        // EXP-0035: call checkStorage() first whenever the storage of the engine may have changed (forward does).
        precondition(M >= 1 && M <= maxM && pos + M <= model.kvCapacity)
        precondition(builtKVGeneration == model.kvGeneration, "KV storage changed: call checkStorage()")
        let s = onePassRows(pos: pos, m: M)
        precondition(s == M || blocksFor(keys: pos + M) == blocksPlanned, "two-pass block count changed")
        let key = M * 128 + s
        let list: ContiguousArray<DecodePlan.Dispatch>
        if let l = cache[key] { list = l } else { list = build(m: M, onePass: s); cache[key] = list }
        let p = params.contents().bindMemory(to: Int32.self, capacity: 4)
        p[0] = Int32(pos); p[1] = Int32(M); p[2] = Int32(pos + 1); p[3] = 0
        return list
    }

    /// Encodes one verify forward of the M tokens already written to `tokens`, at cache length `pos`.
    public func encode(_ enc: MTLComputeCommandEncoder, m M: Int, pos: Int) {
        let list = prepare(m: M, pos: pos)
        var last: MTLComputePipelineState? = nil
        for d in list {
            if last !== d.pipeline { enc.setComputePipelineState(d.pipeline); last = d.pipeline }
            for bd in d.binds { enc.setBuffer(bd.buffer, offset: bd.offset, index: bd.index) }
            if d.threadgroups { enc.dispatchThreadgroups(d.size, threadsPerThreadgroup: d.threadgroup) } else {
                enc.dispatchThreads(d.size, threadsPerThreadgroup: d.threadgroup)
            }
        }
        lastDispatchCount = list.count
    }

    /// EXP-0035 revision 1, development diagnostic only: GPU time of each op class of one M-row forward at cache length
    /// `pos`. Each class (all layers) is encoded alone `reps` times in one serial command buffer after one warm-up
    /// command buffer; seconds are per forward. "all" is the whole forward measured the same way. Writes the KV rows
    /// pos ..< pos + M (above the cache length; the next forward overwrites them) and leaves the cache length alone.
    /// The inputs of an op encoded alone are whatever its buffers hold, so values are meaningless; only time is.
    public func profileOps(m M: Int, pos: Int, reps: Int) throws -> [(op: String, seconds: Double, dispatches: Int)] {
        try checkStorage()
        let list = prepare(m: M, pos: pos)
        let labels = opLabels(list)
        var order: [String] = []
        for l in labels where !order.contains(l) { order.append(l) }
        var out: [(op: String, seconds: Double, dispatches: Int)] = []
        let all = try timeOps(list, labels, nil, reps)
        out.append(("all", all.0, all.1))
        for op in order {
            let t = try timeOps(list, labels, op, reps)
            out.append((op, t.0, t.1))
        }
        return out
    }

    func opLabels(_ list: ContiguousArray<DecodePlan.Dispatch>) -> [String] {
        let named: [String: String] = [
            "embed_rms_norm_g64_n4_bf16": "embed_norm", "rms_norm_qk_n4_bf16": "qk_norm", "rope_qk_mrow_bf16": "rope",
            "rope_qk_mrow_hs_bf16": "rope", "sdpa_one_query_d128_bn32_bf16": "sdpa_1pass",
            "sdpa_two_pass_1_d128_bf16": "sdpa_2pass_a",
            "sdpa_two_pass_2_d128_bf16": "sdpa_2pass_b", "add_rms_norm_n4_bf16": "add_norm", "swiglu_bf16": "swiglu",
            "argmax_rows_tg1024_bf16": "argmax", "verify_accept": "accept",
        ]
        var byPipeline: [ObjectIdentifier: String] = [:]
        for (n, op) in named { byPipeline[ObjectIdentifier(model.ctx.pipeline(n))] = op }
        byPipeline[ObjectIdentifier(model.ctx.pipeline("sdpa_rows_one_pass_d128_bn32_g2_mt1_bf16"))] = "sdpa_1pass"
        byPipeline[ObjectIdentifier(model.ctx.pipeline("sdpa_rows_two_pass_1_d128_g2_mt1_bf16"))] = "sdpa_2pass_a"
        // EXP-0037: matvec classes by position (q/k/v, o, gate/up, down, head), whichever matvec kernel runs them.
        let matvecs = Set(
            ["qmm_q4_mrow_g64_sg2_r4_m16_bf16", "qmv_q4_g64_sg2_r4_bf16", "qmv_q4_multi_g64_sg2_r4_bf16",
                "qmm_q4_rows_g64_sg2_r4_mt2_bf16", "qmm_q4_rows_g64_sg2_r4_mt4_bf16", "qmm_q4_rows_g64_sg2_r4_mt8_bf16"].map {
                ObjectIdentifier(model.ctx.pipeline($0))
            })
        let L0 = model.layers[0]
        let vocabGroups = model.config.vocab_size / 8
        let guGroups = (L0.gate.n + L0.up.n) / 8
        var labels: [String] = []
        for d in list {
            let id = ObjectIdentifier(d.pipeline)
            let prev = labels.last ?? ""
            if !matvecs.contains(id) {
                labels.append(byPipeline[id] ?? "other")
            } else if prev == "swiglu" {
                labels.append("qmm_down")
            } else if prev.hasPrefix("sdpa") {
                labels.append("qmm_o")
            } else if d.size.height == vocabGroups {
                labels.append("qmm_lm_head")
            } else if d.size.height == guGroups {
                labels.append("qmm_gate_up")
            } else {
                labels.append("qmm_qkv")
            }
        }
        return labels
    }

    func timeOps(_ list: ContiguousArray<DecodePlan.Dispatch>, _ labels: [String], _ op: String?, _ reps: Int) throws
        -> (Double, Int)
    {
        var seconds = 0.0
        var count = 0
        for pass in 0 ..< 2 {
            let n = pass == 0 ? 1 : reps
            let cb = model.ctx.queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder(dispatchType: .serial)!
            count = 0
            for _ in 0 ..< n {
                for (i, d) in list.enumerated() where op == nil || labels[i] == op {
                    enc.setComputePipelineState(d.pipeline)
                    for bd in d.binds { enc.setBuffer(bd.buffer, offset: bd.offset, index: bd.index) }
                    if d.threadgroups {
                        enc.dispatchThreadgroups(d.size, threadsPerThreadgroup: d.threadgroup)
                    } else {
                        enc.dispatchThreads(d.size, threadsPerThreadgroup: d.threadgroup)
                    }
                    count += 1
                }
            }
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            if let e = cb.error { throw e }
            seconds = (cb.gpuEndTime - cb.gpuStartTime) / Double(n)
            count /= n
        }
        return (seconds, count)
    }

    /// Forward M tokens at the current cache length WITHOUT accepting (cache length += M). Logits in `logits`.
    public func forward(_ toks: [UInt32]) throws {
        let M = toks.count
        try checkStorage()
        guard model.position + M <= model.kvCapacity else { throw NativeError.contextFull(model.kvCapacity) }
        let p = tokens.contents().bindMemory(to: UInt32.self, capacity: maxM)
        for i in 0 ..< M { p[i] = toks[i] }
        let cb = model.ctx.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder(dispatchType: .serial)!
        encode(enc, m: M, pos: model.position)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let e = cb.error { throw e }
        lastGPUSeconds = cb.gpuEndTime > cb.gpuStartTime ? cb.gpuEndTime - cb.gpuStartTime : 0
        model.setPosition(model.position + M)
    }

    /// Verify: feed t[0] (last accepted) + draft t[1...]; the GPU computes every row's argmax, the accepted length a
    /// and the next token; the host reads {a, next}. The cache is trimmed to keep t[0...a] (length pos + a + 1).
    public func verify(_ toks: [UInt32]) throws -> (accepted: Int, next: UInt32) {
        let pos = model.position
        try forward(toks)
        let r = result.contents().bindMemory(to: UInt32.self, capacity: 2)
        let accepted = Int(r[0]), next = r[1]
        trim(to: pos + accepted + 1)
        return (accepted, next)
    }

    public func argmaxRows(_ M: Int) -> [UInt32] {
        let r = result.contents().bindMemory(to: UInt32.self, capacity: 2 + maxM)
        return (0 ..< M).map { r[2 + $0] }
    }

    public func logitsRow(_ m: Int) -> [UInt16] {
        model.readBF16Bits(logits, offset: m * model.config.vocab_size * 2, count: model.config.vocab_size)
    }

    /// Rollback: the cache keeps positions [0, length); nothing is copied.
    public func trim(to length: Int) {
        precondition(length >= 0 && length <= model.position)
        model.setPosition(length)
    }
}
