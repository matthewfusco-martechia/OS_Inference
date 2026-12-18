// EXP-0051: multi-row verify forward for M = 1 ... 64 rows (long drafts). Default OFF: SpecDecoder uses it only when its
// width is above 16 (OSCILLA_SPEC_WIDE or an explicit width > 16).
//
// Why a second runner: Sources/OscillaCore/VerifyPlan.swift (VerifyRunner, M <= 16) is claimed by EXP-0041
// (metal-kernel-engineer) while this experiment runs; scripts/claim.sh refused this agent's claim. This file is the
// VerifyRunner dispatch plan of exp/EXP-0049-integration d3e64e04 with three changes, so that it can be folded back
// into VerifyRunner (raise its maxM) once that claim is released. coordination/HANDOFFS.md has the request.
//   1. M up to 64. Every kernel except the output head already takes its row from the grid (qmv_q4 / qmv_q4_multi
//      rows on grid x, per-row norms, RoPE, attention per row or row tile, argmax per row, accept over M). The head
//      kernel qmm_q4_mrow is instantiated for at most 16 rows (MMAX 16), so the head (and, with rowsOnGrid off, the
//      o / gate-up / down matvecs) is dispatched once per chunk of up to 16 rows: x and y are bound at the chunk's
//      row offset and the chunk's row count comes from a constant OscillaVerifyParams {pos 0, m}. The kernel's
//      per-row arithmetic (its own accumulators per row, same block order, same simd_sum) does not depend on M or on
//      the chunk, so each row's logits are the same bits as with one 16-row call and as one-row decode (tested).
//   2. Logits in a 16-row ring: chunk c's head writes logit rows 0 ..< r_c of the ring and argmax_rows for that
//      chunk runs right after it (serial encoder) into result[2 + 16 c + g] (result bound at byte offset 64 c). So
//      the logits scratch is 16 x vocab whatever M is. logitsRow(m) is valid for the rows of the LAST chunk only.
//   3. Attention partials sized to the two-pass block count this runner plans (blocksPlanned: 32 on GPU classes g/p,
//      64 on s, 128 on d), not NativeQwen3.maxAttentionBlocks (1024): the two-pass kernels index partials with the
//      grid's block count (tpg.z = blocksPlanned) and prepare() already refuses any other block count.
// Scratch bytes per runner (Qwen3-0.6B: D 1024, I 3072, 16 q heads, head_dim 128, vocab 151,936), from init:
//   per row: activations 7 x 2 KiB (x, h, xn, hn, r1, r2, xf) + 4 x 4 KiB (q, qn, qr, ao) + 2 x 2 KiB (k, kn)
//            + 3 x 6 KiB (g, u, a) = 52 KiB, partials nq x blocks x hd x 2 B (blocks 32: 128 KiB), sums + maxs
//            2 x nq x blocks x 4 B (4 KiB)  -> 184 KiB per row on g/p (blocks 64 on s: 316 KiB; 128 on d: 580 KiB);
//   fixed: logits ring 16 x 151,936 x 2 B = 4.64 MiB. Exact totals: scratchBytes (also logged by the tests).
//   M = 32: 4.64 MiB + 32 x 184 KiB = about 10.4 MiB; M = 64: about 16.1 MiB (class g/p).
//   For comparison VerifyRunner(maxM: 16) allocates 16 x (52 KiB + 297 KiB logits + 4 MiB partials + 128 KiB) = about
//   71.7 MiB of address space (the partials are sized for 1024 blocks; only blocksPlanned of them are ever touched).
//   SpecDecoder at width > 16 also keeps a VerifyRunner(maxM: 1) (about 4.5 MiB) for callers of `verifier`.
#if !OSCILLA_APP_SINGLE_MODULE  // the iOS bench app compiles these sources into one module
import OscillaKernels
#endif
import Foundation
import Metal

public final class WideVerifyRunner: @unchecked Sendable {
    public static let maxRows = 64
    /// Rows per output-head chunk (qmm_q4_mrow_g64_sg2_r4_m16_bf16: MMAX 16).
    public static let headChunk = 16
    public let model: NativeQwen3
    public let maxM: Int
    // M-row arena
    let x, h, xn, hn, q, k, qn, kn, qr, ao, r1, r2, g, u, a, xf: MTLBuffer
    /// Logits ring: [min(maxM, 16)][vocab] bf16 (change 2); [maxM][vocab] with keepAllLogits (tests).
    public let logits: MTLBuffer
    /// Tests: keep the logits of every row (no ring), so every row can be compared with the one-row path.
    public let keepAllLogits: Bool
    public let tokens: MTLBuffer  // u32 [maxM]
    public let result: MTLBuffer  // u32 [2 + maxM]: accepted, next, argmax[0..M-1]
    public let nextToken: MTLBuffer  // u32
    let params: MTLBuffer  // {pos, m, n0 = pos + 1, pad}
    let partials, sums, maxs: MTLBuffer
    let constants: MTLBuffer
    let coff: [String: Int]
    /// Two-pass attention blocks this runner plans (AttentionPolicy at 4096 keys for the GPU class; 32 otherwise).
    public let blocksPlanned: Int
    /// Total bytes of the buffers allocated by init (scratch, constants).
    public let scratchBytes: Int
    var cache: [Int: ContiguousArray<DecodePlan.Dispatch>] = [:]  // key: M * 256 + onePassRows
    /// EXP-0037 K2 switch, as VerifyRunner (OSCILLA_VERIFY_ROW_TILES=0 turns row tiles off).
    public var rowTiles: Bool = ProcessInfo.processInfo.environment["OSCILLA_VERIFY_ROW_TILES"] != "0" {
        didSet { if rowTiles != oldValue { cache.removeAll() } }
    }
    /// EXP-0049 switch for EXP-0037 K1, as VerifyRunner (OSCILLA_VERIFY_ROWS_GRID=0: o / gate-up / down by
    /// qmm_q4_mrow, here in 16-row chunks).
    public var rowsOnGrid: Bool = ProcessInfo.processInfo.environment["OSCILLA_VERIFY_ROWS_GRID"] != "0" {
        didSet { if rowsOnGrid != oldValue { cache.removeAll() } }
    }
    public private(set) var lastDispatchCount = 0
    private var builtKVGeneration = -1
    /// GPU time (gpuEndTime - gpuStartTime) of the last forward command buffer.
    public private(set) var lastGPUSeconds = 0.0
    /// Row count of the last forward (logitsRow needs it).
    public private(set) var lastM = 0

    public init(model m: NativeQwen3, maxM: Int = WideVerifyRunner.maxRows, keepAllLogits: Bool = false) throws {
        precondition(maxM >= 1 && maxM <= Self.maxRows, "wide verify: M <= \(Self.maxRows)")
        let tInit = DispatchTime.now().uptimeNanoseconds
        model = m
        self.maxM = maxM
        self.keepAllLogits = keepAllLogits
        let c = m.config
        var total = 0
        func buf(_ n: Int, _ bytes: Int = 2) -> MTLBuffer {
            let len = max(n * bytes, 16)
            total += len
            return m.ctx.device.makeBuffer(length: len, options: .storageModeShared)!
        }
        let D = c.hidden_size, I = c.intermediate_size, qd = c.num_attention_heads * c.head_dim
        let kd = c.num_key_value_heads * c.head_dim
        x = buf(maxM * D); h = buf(maxM * D); xn = buf(maxM * D); hn = buf(maxM * D)
        q = buf(maxM * qd); k = buf(maxM * kd); qn = buf(maxM * qd); kn = buf(maxM * kd); qr = buf(maxM * qd)
        ao = buf(maxM * qd); r1 = buf(maxM * D); r2 = buf(maxM * D)
        g = buf(maxM * I); u = buf(maxM * I); a = buf(maxM * I); xf = buf(maxM * D)
        logits = buf((keepAllLogits ? maxM : min(maxM, Self.headChunk)) * c.vocab_size)
        tokens = buf(maxM, 4); result = buf(2 + maxM, 4); nextToken = buf(1, 4); params = buf(4, 4)
        let bp: Int
        if case .twoPass(let bl) = AttentionPolicy.choose(gpuClass: m.gpuClass, keys: 4096, qHeads: c.num_attention_heads,
            kvHeads: c.num_key_value_heads) { bp = bl } else { bp = 32 }
        blocksPlanned = bp
        partials = buf(maxM * c.num_attention_heads * bp * c.head_dim)
        sums = buf(maxM * c.num_attention_heads * bp, 4); maxs = buf(maxM * c.num_attention_heads * bp, 4)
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
        // Change 1: OscillaVerifyParams {pos, m, pad, pad} of a head / matvec chunk of r rows (pos is read only for
        // matrix 2, which these dispatches never select: their bounds put every row group in matrix 0 or 1).
        for r in 1 ... Self.headChunk { put("chunkParams\(r)", SIMD4<Int32>(0, Int32(r), 0, 0)) }
        put("blocks", Int32(bp))
        coff = offs
        constants = bytes.withUnsafeBytes { m.ctx.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
        scratchBytes = total + bytes.count
        m.warmResidencyAsync(
            [x, h, xn, hn, q, k, qn, kn, qr, ao, r1, r2, g, u, a, xf, logits, tokens, result, nextToken, params, partials,
                sums, maxs, constants], stage: "residency_warm_verify_wide")
        m.ctx.stages.record("verify_wide_init", Double(DispatchTime.now().uptimeNanoseconds &- tInit) / 1e9)
    }

    /// Leading rows (of M, from cache length pos) whose attention MLX's routing runs one-pass (as VerifyRunner).
    func onePassRows(pos: Int, m: Int) -> Int {
        let c = model.config
        var s = 0
        while s < m,
            AttentionPolicy.choose(gpuClass: model.gpuClass, keys: pos + s + 1, qHeads: c.num_attention_heads,
                kvHeads: c.num_key_value_heads) == .onePass
        { s += 1 }
        return s
    }

    func blocksFor(keys: Int) -> Int {
        let c = model.config
        if case .twoPass(let b) = AttentionPolicy.choose(gpuClass: model.gpuClass, keys: keys, qHeads: c.num_attention_heads,
            kvHeads: c.num_key_value_heads) { return b }
        return 32
    }

    /// Rows per attention tile (as VerifyRunner.rowTile: MT = 1 from 2 rows where instantiated).
    func rowTile(_ rows: Int, twoPass: Bool) -> Int? {
        let c = model.config
        guard rowTiles, c.head_dim == 128, c.num_attention_heads == 2 * c.num_key_value_heads else { return nil }
        return rows >= 2 ? 1 : nil
    }

    func build(m M: Int, onePass s: Int) -> ContiguousArray<DecodePlan.Dispatch> {
        let mdl = model, c = mdl.config, ctx = mdl.ctx
        let tList = DispatchTime.now().uptimeNanoseconds
        defer { ctx.stages.record("verify_wide_dispatch_list", Double(DispatchTime.now().uptimeNanoseconds - tList) / 1e9) }
        let D = c.hidden_size, I = c.intermediate_size, hd = c.head_dim
        let nq = c.num_attention_heads, nkv = c.num_key_value_heads
        let qd = nq * hd
        var list = ContiguousArray<DecodePlan.Dispatch>()
        let C = constants
        func kk(_ n: String, _ i: Int) -> DecodePlan.Bind { .init(index: i, buffer: C, offset: coff[n]!, slot: .none) }
        func b(_ r: BufferRef, _ i: Int, off: Int = 0) -> DecodePlan.Bind {
            .init(index: i, buffer: r.buffer, offset: r.offset + off, slot: .none)
        }
        func b(_ x: MTLBuffer, _ i: Int, off: Int = 0) -> DecodePlan.Bind { .init(index: i, buffer: x, offset: off, slot: .none) }
        func add(_ name: String, _ binds: [DecodePlan.Bind], _ size: MTLSize, _ tg: MTLSize, groups: Bool = true) {
            list.append(.init(pipeline: ctx.pipeline(name), binds: ContiguousArray(binds), size: size, threadgroup: tg,
                threadgroups: groups))
        }
        func S(_ w: Int, _ h: Int = 1, _ d: Int = 1) -> MTLSize { MTLSize(width: w, height: h, depth: d) }
        let normTG = ((D / 4 + 31) / 32) * 32
        /// qmm_q4_mrow over rows [r0, r0 + rows) of x (K values per row) into y0 / y1 at the same rows (row strides
        /// y0Row / y1Row elements). rows <= 16. M <= 16 and r0 == 0 bind the dynamic params buffer exactly as
        /// VerifyRunner does; wider calls bind the chunk's constant params.
        func qmmChunk(_ m0: QuantizedMatrix, _ y0: MTLBuffer, y0Row: Int, _ m1: QuantizedMatrix?, _ y1: MTLBuffer?,
                      y1Row: Int, x: MTLBuffer, xRow: Int, kName: String, bounds: String, ys: String, nRows: Int,
                      r0: Int, rows: Int, yOffRows: Int? = nil) {
            let a1 = m1 ?? m0
            let yr = yOffRows ?? r0
            let p: DecodePlan.Bind = M <= Self.headChunk ? b(params, 16) : kk("chunkParams\(rows)", 16)
            add("qmm_q4_mrow_g64_sg2_r4_m16_bf16", [
                b(m0.weight, 0), b(m0.scales, 1), b(m0.biases, 2), b(y0, 3, off: yr * y0Row * 2),
                b(a1.weight, 4), b(a1.scales, 5), b(a1.biases, 6), b(y1 ?? y0, 7, off: yr * (y1 == nil ? y0Row : y1Row) * 2),
                b(m0.weight, 8), b(m0.scales, 9), b(m0.biases, 10), b(y0, 11, off: yr * y0Row * 2),
                b(x, 12, off: r0 * xRow * 2), kk(kName, 13), kk(bounds, 14), kk(ys, 15), p,
            ], S(1, nRows / 8), S(64))
        }
        func qmmRows(_ m0: QuantizedMatrix, _ y0: MTLBuffer, y0Row: Int, _ m1: QuantizedMatrix?, _ y1: MTLBuffer?,
                     y1Row: Int, x: MTLBuffer, xRow: Int, kName: String, bounds: String, ys: String, nRows: Int) {
            var r0 = 0
            while r0 < M {
                let rows = min(Self.headChunk, M - r0)
                qmmChunk(m0, y0, y0Row: y0Row, m1, y1, y1Row: y1Row, x: x, xRow: xRow, kName: kName, bounds: bounds,
                         ys: ys, nRows: nRows, r0: r0, rows: rows)
                r0 += rows
            }
        }
        add("embed_rms_norm_g64_n4_bf16", [
            b(mdl.embed.weight, 0), b(mdl.embed.scales, 1), b(mdl.embed.biases, 2), b(tokens, 3),
            b(mdl.layers[0].inputNorm, 4), b(x, 5), b(xn, 6), kk("K_D", 7), kk("eps", 8),
        ], S(M), S(normTG))
        for l in 0 ..< c.num_hidden_layers {
            let L = mdl.layers[l]
            let kL = mdl.kv.keys[l]
            let vL = mdl.kv.values[l]
            add("qmv_q4_multi_g64_sg2_r4_bf16", [
                b(L.q.weight, 0), b(L.q.scales, 1), b(L.q.biases, 2), b(q, 3),
                b(L.k.weight, 4), b(L.k.scales, 5), b(L.k.biases, 6), b(k, 7),
                b(L.v.weight, 8), b(L.v.scales, 9), b(L.v.biases, 10), b(vL, 11),
                b(xn, 12), kk("K_D", 13), kk("boundsQKV", 14), kk("vSlot", 15), b(params, 16), kk("vHead", 17),
            ], S(M, (L.q.n + L.k.n + L.v.n) / 8), S(64))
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
            if rowsOnGrid {
                add("qmv_q4_g64_sg2_r4_bf16", [
                    b(L.o.weight, 0), b(L.o.scales, 1), b(L.o.biases, 2), b(ao, 3), b(r1, 4), kk("K_QD", 5),
                ], S(M, L.o.n / 8), S(64))
            } else {
                qmmRows(L.o, r1, y0Row: D, nil, nil, y1Row: 0, x: ao, xRow: qd, kName: "K_QD", bounds: "boundsO",
                        ys: "ysD", nRows: L.o.n)
            }
            add("add_rms_norm_n4_bf16", [
                b(x, 0), b(r1, 1), b(L.postNorm, 2), b(h, 3), b(hn, 4), kk("eps", 5), kk("axisD", 6),
            ], S(M), S(normTG))
            if rowsOnGrid {
                add("qmv_q4_multi_g64_sg2_r4_bf16", [
                    b(L.gate.weight, 0), b(L.gate.scales, 1), b(L.gate.biases, 2), b(g, 3),
                    b(L.up.weight, 4), b(L.up.scales, 5), b(L.up.biases, 6), b(u, 7),
                    b(L.up.weight, 8), b(L.up.scales, 9), b(L.up.biases, 10), b(u, 11),
                    b(hn, 12), kk("K_D", 13), kk("boundsGU", 14), kk("zero", 15), b(params, 16), kk("vHead", 17),
                ], S(M, (L.gate.n + L.up.n) / 8), S(64))
            } else {
                qmmRows(L.gate, g, y0Row: I, L.up, u, y1Row: I, x: hn, xRow: D, kName: "K_D", bounds: "boundsGU",
                        ys: "ysGU", nRows: L.gate.n + L.up.n)
            }
            add("swiglu_bf16", [b(g, 0), b(u, 1), b(a, 2)], S(M * I), S(256), groups: false)
            if rowsOnGrid {
                add("qmv_q4_g64_sg2_r4_bf16", [
                    b(L.down.weight, 0), b(L.down.scales, 1), b(L.down.biases, 2), b(a, 3), b(r2, 4), kk("K_I", 5),
                ], S(M, L.down.n / 8), S(64))
            } else {
                qmmRows(L.down, r2, y0Row: D, nil, nil, y1Row: 0, x: a, xRow: I, kName: "K_I", bounds: "boundsO",
                        ys: "ysD", nRows: L.down.n)
            }
            let last = l == c.num_hidden_layers - 1
            add("add_rms_norm_n4_bf16", [
                b(h, 0), b(r2, 1), last ? b(mdl.finalNorm, 2) : b(mdl.layers[l + 1].inputNorm, 2), b(x, 3),
                b(last ? xf : xn, 4), kk("eps", 5), kk("axisD", 6),
            ], S(M), S(normTG))
        }
        // Changes 1 + 2: output head and argmax per 16-row chunk through the logits ring.
        var r0 = 0
        while r0 < M {
            let rows = min(Self.headChunk, M - r0)
            qmmChunk(mdl.embed, logits, y0Row: c.vocab_size, nil, nil, y1Row: 0, x: xf, xRow: D, kName: "K_D",
                     bounds: "boundsH", ys: "ysH", nRows: mdl.embed.n, r0: r0, rows: rows,
                     yOffRows: keepAllLogits ? r0 : 0)
            let lOff = keepAllLogits ? r0 * c.vocab_size * 2 : 0
            add("argmax_rows_tg1024_bf16", [b(logits, 0, off: lOff), b(result, 1, off: r0 * 4), kk("vocab", 2)], S(rows),
                S(1024))
            r0 += rows
        }
        add("verify_accept", [b(result, 0), b(tokens, 1), kk("M\(M)", 2), b(nextToken, 3)], S(1), S(1))
        return list
    }

    /// As VerifyRunner.checkStorage: throws unless the engine has a KV storage the verify kernels can append to;
    /// rewrites the layout constants and drops the dispatch lists on a storage change.
    public func checkStorage() throws {
        let s = model.kv
        guard s.keys.count == model.layers.count, s.posStride > 0, s.posStride % 8 == 0, s.headStride % 8 == 0 else {
            throw NativeError.unsupported(
                "M-row verify needs a KV storage with strides that are multiples of 8; engine storage is \(s.label) "
                    + "(\(s.keys.count) layers, head stride \(s.headStride), position stride \(s.posStride))")
        }
        if builtKVGeneration != model.kvGeneration {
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
            cache.removeAll()
            builtKVGeneration = model.kvGeneration
        }
    }

    /// The dispatch list of an M-row forward at cache length `pos` (cached), with the params buffer written for it.
    func prepare(m M: Int, pos: Int) -> ContiguousArray<DecodePlan.Dispatch> {
        precondition(M >= 1 && M <= maxM && pos + M <= model.kvCapacity)
        precondition(builtKVGeneration == model.kvGeneration, "KV storage changed: call checkStorage()")
        let s = onePassRows(pos: pos, m: M)
        precondition(s == M || blocksFor(keys: pos + M) == blocksPlanned, "two-pass block count changed")
        let key = M * 256 + s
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

    /// Forward M tokens at the current cache length WITHOUT accepting (cache length += M).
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
        lastM = M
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

    /// First row of the last forward's last head chunk (the rows whose logits are still in the ring).
    public var lastChunkFirstRow: Int { lastM == 0 ? 0 : ((lastM - 1) / Self.headChunk) * Self.headChunk }

    /// Logits of row m of the last forward; m must be in the last head chunk (change 2) unless keepAllLogits.
    public func logitsRow(_ m: Int) -> [UInt16] {
        let first = keepAllLogits ? 0 : lastChunkFirstRow
        precondition(m >= first && m < lastM, "logits hold rows \(first) ..< \(lastM)")
        return model.readBF16Bits(logits, offset: (m - first) * model.config.vocab_size * 2, count: model.config.vocab_size)
    }

    /// Rollback: the cache keeps positions [0, length); nothing is copied.
    public func trim(to length: Int) {
        precondition(length >= 0 && length <= model.position)
        model.setPosition(length)
    }
}
