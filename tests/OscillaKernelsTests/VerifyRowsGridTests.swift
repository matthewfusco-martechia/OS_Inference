// EXP-0037 (K1 and request 1 of EXP-0035 NOTES "Revision 1"): the one-row decode matvecs qmv_q4 / qmv_q4_multi with
// the input row on grid x (stock MLX qmv layout) and rope_qk_mrow with a K-cache head stride, for the M-row verify.
// (a) Kernel level: an M-row grid-x dispatch gives, for every row, exactly the bits of a one-row dispatch on that row
//     (real layer matrices of Qwen3-0.6B-4bit, random inputs); qmv_q4_multi V rows land in the slots pos + m of a
//     position-major and of a head-major cache; rope_qk_mrow_hs writes K at the head stride.
// (b) Engine level, VerifyRunner as built (experiments/EXP-0037/patches/verifyrunner.patch applied): every verify row
//     must be bit-identical to one-row decode for M = 1 ... 16 at prompt 40 (one-pass), 1018 (rows cross the 1024-key
//     two-pass switch) and 4088 (rows above 4096 keys), on the engine-owned position-major arena and on head-major
//     (MLX layout) storage in place: logits and argmax of every row, and the WHOLE K/V storage byte for byte (rows the
//     verify appends == rows decode appended, every other byte unchanged). The appended rows hold finite sentinels
//     before the forward. This closes the gap found in EXP-0037: under mixed math at 4088 keys a NaN-poisoned or
//     misaddressed K row did not reach the logits, so logits plus NaN poisoning alone do not prove that K / V land
//     where attention reads them. A negative control shows the byte check catches a misaddressed K store.
//     The output head on grid x (ListArm.headOnGrid; not used by the runner, see NOTES) is checked the same way.
//     K2: the runner attends rows >= 2 of one attention kind with sdpa_rows_* (MT = 1); the per-row attention kernels
//     (rowTiles = false) are checked as well.
//     EXP-0041: weight tiles (qmm_q4_rows for the matvecs and head of M >= 2 rows) are default OFF until gated, so the
//     arms above check the shipping EXP-0037 lists; weightTileArms switches them on and checks the policy tile on the
//     full row plan, forced MT = 2 and 8 on a shorter plan, and weight tiles off again.
// (c) Development diagnostics, only with OSCILLA_EXP0037_DIAG=1 (never a result): c_n(M) and per-op GPU time of the
//     runner lists vs list variants, interleaved in one process.
import Foundation
import Metal
import XCTest

@testable import OscillaCore
@testable import OscillaKernels

/// A variant of the VerifyRunner dispatch list (diagnostics, identity arms and negative controls only).
final class ListArm {
    let v: VerifyRunner
    let transform: (ContiguousArray<DecodePlan.Dispatch>, Int) -> ContiguousArray<DecodePlan.Dispatch>

    init(_ v: VerifyRunner, _ transform: @escaping (ContiguousArray<DecodePlan.Dispatch>, Int) -> ContiguousArray<DecodePlan.Dispatch>) {
        self.v = v
        self.transform = transform
    }

    static func runner(_ v: VerifyRunner) -> ListArm { ListArm(v) { l, _ in l } }

    /// The output head moved from qmm_q4_mrow to qmv_q4 with the rows on grid x.
    static func headOnGrid(_ v: VerifyRunner) -> ListArm {
        let ctx = v.model.ctx
        let qmm = ctx.pipeline("qmm_q4_mrow_g64_sg2_r4_m16_bf16"), qmv = ctx.pipeline("qmv_q4_g64_sg2_r4_bf16")
        return ListArm(v) { list, M in
            var out = list
            for (j, d) in list.enumerated() where d.pipeline === qmm {
                var b: [Int: DecodePlan.Bind] = [:]
                for x in d.binds { b[x.index] = x }
                func at(_ x: DecodePlan.Bind, _ i: Int) -> DecodePlan.Bind { .init(index: i, buffer: x.buffer, offset: x.offset, slot: .none) }
                out[j] = .init(
                    pipeline: qmv, binds: [b[0]!, b[1]!, b[2]!, at(b[12]!, 3), at(b[3]!, 4), at(b[13]!, 5)],
                    size: MTLSize(width: M, height: d.size.height, depth: 1), threadgroup: d.threadgroup, threadgroups: true)
            }
            return out
        }
    }

    /// NEGATIVE CONTROL: RoPE stores K with head stride `wrong` instead of the storage head stride.
    static func misaddressedK(_ v: VerifyRunner, wrongHeadStride wrong: Int) -> ListArm {
        let ctx = v.model.ctx
        let rope = ctx.pipeline("rope_qk_mrow_hs_bf16")
        let c = ctx.device.makeBuffer(length: 16, options: .storageModeShared)!
        c.contents().storeBytes(of: UInt32(wrong), as: UInt32.self)
        return ListArm(v) { list, _ in
            var out = list
            for (j, d) in list.enumerated() where d.pipeline === rope {
                var nb = ContiguousArray(d.binds.filter { $0.index != 8 })
                nb.append(.init(index: 8, buffer: c, offset: 0, slot: .none))
                out[j] = .init(pipeline: d.pipeline, binds: nb, size: d.size, threadgroup: d.threadgroup, threadgroups: d.threadgroups)
            }
            return out
        }
    }

    /// The list of an M-row forward at cache length pos, params written (VerifyRunner.prepare).
    func list(m M: Int, pos: Int) throws -> ContiguousArray<DecodePlan.Dispatch> {
        try v.checkStorage()
        return transform(v.prepare(m: M, pos: pos), M)
    }

    /// Runs a list in one serial command buffer; returns its GPU seconds.
    func run(_ list: ContiguousArray<DecodePlan.Dispatch>) throws -> Double {
        let cb = v.model.ctx.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder(dispatchType: .serial)!
        var last: MTLComputePipelineState? = nil
        for d in list {
            if last !== d.pipeline { enc.setComputePipelineState(d.pipeline); last = d.pipeline }
            for bd in d.binds { enc.setBuffer(bd.buffer, offset: bd.offset, index: bd.index) }
            if d.threadgroups { enc.dispatchThreadgroups(d.size, threadsPerThreadgroup: d.threadgroup) } else {
                enc.dispatchThreads(d.size, threadsPerThreadgroup: d.threadgroup)
            }
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let e = cb.error { throw e }
        return cb.gpuEndTime > cb.gpuStartTime ? cb.gpuEndTime - cb.gpuStartTime : 0
    }

    /// VerifyRunner.forward with this list: M tokens at the cache length, cache length += M. Returns GPU seconds.
    @discardableResult
    func forward(_ toks: [UInt32]) throws -> Double {
        let m = v.model, M = toks.count, pos = m.position
        guard pos + M <= m.kvCapacity else { throw NativeError.contextFull(m.kvCapacity) }
        let p = v.tokens.contents().bindMemory(to: UInt32.self, capacity: v.maxM)
        for i in 0 ..< M { p[i] = toks[i] }
        let g = try run(list(m: M, pos: pos))
        m.setPosition(pos + M)
        return g
    }
}

final class VerifyRowsGridTests: XCTestCase {
    static func prompt(_ n: Int) -> [UInt32] { (0 ..< n).map { UInt32(($0 * 7919 + 13) % 20000 + 1000) } }
    static var repoRoot: URL {
        URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    }

    func modelDir() throws -> URL {
        guard let dir = NativeQwen3.defaultModelDirectory() else { throw XCTSkip("model not in HF cache") }
        return dir
    }

    // MARK: helpers

    struct LCG {
        var s: UInt64
        mutating func next() -> UInt64 {
            s = s &* 6364136223846793005 &+ 1442695040888963407
            return s >> 33
        }
        /// bf16 bits of a value in [-2, 2)
        mutating func bf16() -> UInt16 { UInt16(Float(Double(next() % 1_000_000) / 250_000.0 - 2.0).bitPattern >> 16) }
    }

    func buffer(_ m: NativeQwen3, _ bits: [UInt16]) -> MTLBuffer {
        bits.withUnsafeBytes { m.ctx.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
    }

    func zeros(_ m: NativeQwen3, _ n: Int) -> MTLBuffer {
        let b = m.ctx.device.makeBuffer(length: max(n * 2, 16), options: .storageModeShared)!
        memset(b.contents(), 0, b.length)
        return b
    }

    func bits(_ b: MTLBuffer) -> [UInt16] {
        Array(UnsafeBufferPointer(start: b.contents().bindMemory(to: UInt16.self, capacity: b.length / 2), count: b.length / 2))
    }

    func gpu(_ m: NativeQwen3, _ body: (MTLComputeCommandEncoder) -> Void) {
        let cb = m.ctx.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder(dispatchType: .serial)!
        body(enc)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
    }

    func encodeMulti(
        _ enc: MTLComputeCommandEncoder, _ m: NativeQwen3, _ a: QuantizedMatrix, _ ya: BufferRef, _ b: QuantizedMatrix,
        _ yb: BufferRef, _ c: QuantizedMatrix?, _ yc: BufferRef?, x: BufferRef, pos: Int, slot: Int, head: SIMD2<Int32>,
        rows: Int
    ) {
        let c2 = c ?? b, y2 = yc ?? yb
        enc.setComputePipelineState(m.ctx.pipeline("qmv_q4_multi_g64_sg2_r4_bf16"))
        for (i, mat) in [a, b, c2].enumerated() {
            enc.bind(mat.weight, 4 * i)
            enc.bind(mat.scales, 4 * i + 1)
            enc.bind(mat.biases, 4 * i + 2)
        }
        enc.bind(ya, 3)
        enc.bind(yb, 7)
        enc.bind(y2, 11)
        enc.bind(x, 12)
        enc.bytes(Int32(a.k), 13)
        enc.bytes(SIMD2<Int32>(Int32(a.n), Int32(a.n + b.n)), 14)
        enc.bytes(Int32(slot), 15)
        enc.bytes(SIMD4<Int32>(Int32(pos), 0, 0, 0), 16)
        enc.bytes(head, 17)
        let total = a.n + b.n + (c?.n ?? 0)
        enc.dispatchThreadgroups(
            MTLSize(width: rows, height: total / 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    }

    // MARK: (a) kernel level

    /// qmv_q4 with M rows on grid x == M one-row dispatches, bit for bit (o, down, head of layers 0 and 27).
    func testQMVGridRowsBitIdenticalToOneRowDispatches() throws {
        let m = try NativeQwen3(modelDirectory: try modelDir(), maxContext: 64)
        var rng = LCG(s: 37)
        for (name, mat) in [("o", m.layers[0].o), ("down", m.layers[0].down), ("o27", m.layers[27].o),
            ("down27", m.layers[27].down), ("head", m.embed)]
        {
            let Mmax = 16
            let x = buffer(m, (0 ..< Mmax * mat.k).map { _ in rng.bf16() })
            let ref = zeros(m, Mmax * mat.n)
            gpu(m) { enc in
                for r in 0 ..< Mmax {
                    m.kernels.qmv(enc, mat, x: BufferRef(x, offset: r * mat.k * 2), y: BufferRef(ref, offset: r * mat.n * 2))
                }
            }
            let refBits = bits(ref)
            for M in [1, 2, 3, 8, 16] {
                let y = zeros(m, Mmax * mat.n)
                gpu(m) { m.kernels.qmv($0, mat, x: BufferRef(x), y: BufferRef(y), rows: M) }
                let got = bits(y)
                XCTAssertEqual(Array(got[0 ..< M * mat.n]), Array(refBits[0 ..< M * mat.n]), "\(name) M=\(M)")
                XCTAssertTrue(got[(M * mat.n)...].allSatisfy { $0 == 0 }, "\(name) M=\(M): wrote past row M - 1")
            }
            print("[EXP-0037 a] qmv_q4 \(name) [\(mat.n)x\(mat.k)]: grid-x rows M = 1, 2, 3, 8, 16 bit-identical to one-row dispatches")
        }
    }

    /// qmv_q4_multi with M rows on grid x == M one-row dispatches (q/k/v with V into slots pos + m, gate/up), V in a
    /// position-major cache and in a head-major cache; V elements outside the M slots untouched.
    func testQMVMultiGridRowsBitIdenticalAndVSlots() throws {
        let m = try NativeQwen3(modelDirectory: try modelDir(), maxContext: 64)
        let c = m.config, hd = c.head_dim, nkv = c.num_key_value_heads, cap = 96
        var rng = LCG(s: 101)
        for l in [0, 27] {
            let L = m.layers[l]
            let Mmax = 16, pos0 = 37
            let x = buffer(m, (0 ..< Mmax * L.q.k).map { _ in rng.bf16() })
            for (layout, slot, head) in [
                ("position-major", nkv * hd, SIMD2<Int32>(Int32(hd), Int32(hd))),
                ("head-major", hd, SIMD2<Int32>(Int32(hd), Int32(cap * hd))),
            ] {
                let cacheElems = nkv * cap * hd
                let qR = zeros(m, Mmax * L.q.n), kR = zeros(m, Mmax * L.k.n), vR = zeros(m, cacheElems)
                gpu(m) { enc in
                    for r in 0 ..< Mmax {
                        self.encodeMulti(
                            enc, m, L.q, BufferRef(qR, offset: r * L.q.n * 2), L.k, BufferRef(kR, offset: r * L.k.n * 2),
                            L.v, BufferRef(vR), x: BufferRef(x, offset: r * L.q.k * 2), pos: pos0 + r, slot: slot,
                            head: head, rows: 1)
                    }
                }
                for M in [1, 2, 5, 16] {
                    let qG = zeros(m, Mmax * L.q.n), kG = zeros(m, Mmax * L.k.n), vG = zeros(m, cacheElems)
                    gpu(m) {
                        self.encodeMulti(
                            $0, m, L.q, BufferRef(qG), L.k, BufferRef(kG), L.v, BufferRef(vG), x: BufferRef(x), pos: pos0,
                            slot: slot, head: head, rows: M)
                    }
                    XCTAssertEqual(Array(bits(qG)[0 ..< M * L.q.n]), Array(bits(qR)[0 ..< M * L.q.n]), "q l\(l) M=\(M)")
                    XCTAssertEqual(Array(bits(kG)[0 ..< M * L.k.n]), Array(bits(kR)[0 ..< M * L.k.n]), "k l\(l) M=\(M)")
                    // V: the slots pos0 ..< pos0 + M equal the reference, every other element untouched (zero)
                    let vg = bits(vG), vr = bits(vR)
                    var bad = 0, written = 0
                    for h in 0 ..< nkv {
                        for p in 0 ..< cap {
                            for j in 0 ..< hd {
                                let i = layout == "head-major" ? h * cap * hd + p * hd + j : p * nkv * hd + h * hd + j
                                if p >= pos0 && p < pos0 + M {
                                    written += 1
                                    if vg[i] != vr[i] { bad += 1 }
                                } else if vg[i] != 0 { bad += 1 }
                            }
                        }
                    }
                    XCTAssertEqual(bad, 0, "v \(layout) l\(l) M=\(M)")
                    XCTAssertEqual(written, M * nkv * hd)
                }
                // gate/up (two matrices; the grid ends at bounds.y)
                let gR = zeros(m, Mmax * L.gate.n), uR = zeros(m, Mmax * L.up.n)
                gpu(m) { enc in
                    for r in 0 ..< Mmax {
                        self.encodeMulti(
                            enc, m, L.gate, BufferRef(gR, offset: r * L.gate.n * 2), L.up, BufferRef(uR, offset: r * L.up.n * 2),
                            nil, nil, x: BufferRef(x, offset: r * L.q.k * 2), pos: 0, slot: 0, head: head, rows: 1)
                    }
                }
                for M in [1, 3, 16] {
                    let gG = zeros(m, Mmax * L.gate.n), uG = zeros(m, Mmax * L.up.n)
                    gpu(m) {
                        self.encodeMulti(
                            $0, m, L.gate, BufferRef(gG), L.up, BufferRef(uG), nil, nil, x: BufferRef(x), pos: 0, slot: 0,
                            head: head, rows: M)
                    }
                    XCTAssertEqual(Array(bits(gG).prefix(M * L.gate.n)), Array(bits(gR).prefix(M * L.gate.n)), "gate l\(l) M=\(M)")
                    XCTAssertEqual(Array(bits(uG).prefix(M * L.up.n)), Array(bits(uR).prefix(M * L.up.n)), "up l\(l) M=\(M)")
                }
                print("[EXP-0037 a] qmv_q4_multi l\(l) \(layout): q/k/v (V slots) and gate/up grid-x rows bit-identical to one-row dispatches")
            }
        }
    }

    /// rope_qk_mrow_hs at head stride D == rope_qk_mrow (EXP-0031 binding); at the MLX head-major stride == the same
    /// values remapped; q rows unchanged.
    func testRopeMrowHeadStride() throws {
        let m = try NativeQwen3(modelDirectory: try modelDir(), maxContext: 64)
        let c = m.config, hd = c.head_dim, nq = c.num_attention_heads, nkv = c.num_key_value_heads
        let cap = 80, M = 16, pos0 = 50
        var rng = LCG(s: 7)
        let q = buffer(m, (0 ..< M * nq * hd).map { _ in rng.bf16() })
        let k = buffer(m, (0 ..< M * nkv * hd).map { _ in rng.bf16() })
        func run(_ name: String, kvStride: Int, b8: Int) -> ([UInt16], [UInt16]) {
            let qo = zeros(m, M * nq * hd), kc = zeros(m, nkv * cap * hd)
            gpu(m) { enc in
                enc.setComputePipelineState(m.ctx.pipeline(name))
                enc.setBuffer(q, offset: 0, index: 0)
                enc.setBuffer(k, offset: 0, index: 1)
                enc.setBuffer(qo, offset: 0, index: 2)
                enc.setBuffer(kc, offset: 0, index: 3)
                enc.bytes(Int32(pos0), 4)
                enc.bytes(m.baseLog2, 5)
                enc.bytes(UInt32(nq), 6)
                enc.bytes(UInt32(kvStride), 7)
                enc.bytes(UInt32(b8), 8)
                enc.dispatchThreads(
                    MTLSize(width: hd / 2, height: nq + nkv, depth: M),
                    threadsPerThreadgroup: MTLSize(width: hd / 2, height: 1, depth: 1))
            }
            return (bits(qo), bits(kc))
        }
        let (q0, k0) = run("rope_qk_mrow_bf16", kvStride: nkv * hd, b8: nkv)
        let (q1, k1) = run("rope_qk_mrow_hs_bf16", kvStride: nkv * hd, b8: hd)
        XCTAssertEqual(q1, q0)
        XCTAssertEqual(k1, k0)
        let (q2, k2) = run("rope_qk_mrow_hs_bf16", kvStride: hd, b8: cap * hd)
        XCTAssertEqual(q2, q0)
        var bad = 0
        for h in 0 ..< nkv {
            for p in 0 ..< cap {
                for j in 0 ..< hd where k2[h * cap * hd + p * hd + j] != k0[p * nkv * hd + h * hd + j] { bad += 1 }
            }
        }
        XCTAssertEqual(bad, 0)
        XCTAssertTrue(k0[(pos0 * nkv * hd) ..< ((pos0 + M) * nkv * hd)].contains { $0 != 0 })
        print("[EXP-0037 a] rope_qk_mrow_hs: head stride D == EXP-0031 kernel; head-major stride == remapped (\(M) rows)")
    }

    // MARK: (b) engine level

    func headMajor(_ m: NativeQwen3, cap: Int) -> (NativeQwen3.KVStorage, [MTLBuffer]) {
        let nkv = m.config.num_key_value_heads, hd = m.config.head_dim, L = m.layers.count
        let bufs = (0 ..< 2 * L).map { _ in m.ctx.device.makeBuffer(length: nkv * cap * hd * 2, options: .storageModeShared)! }
        let s = NativeQwen3.KVStorage(
            keys: (0 ..< L).map { BufferRef(bufs[$0]) }, values: (0 ..< L).map { BufferRef(bufs[L + $0]) },
            headStride: cap * hd, posStride: hd, capacity: cap, label: "test-head-major")
        return (s, bufs)
    }

    /// The distinct MTLBuffers holding the K / V storage of the engine.
    func kvBuffers(_ m: NativeQwen3) -> [MTLBuffer] {
        var seen = Set<ObjectIdentifier>()
        var out: [MTLBuffer] = []
        for ref in m.kv.keys + m.kv.values where seen.insert(ObjectIdentifier(ref.buffer)).inserted { out.append(ref.buffer) }
        return out
    }

    /// Writes finite bf16 sentinels (magnitude 8 ... 16, sign and value varying per element and slot) into K and V of
    /// every layer for positions [from, to), through the storage strides.
    func sentinelRows(_ m: NativeQwen3, from: Int, to: Int) {
        let s = m.kv, nkv = m.config.num_key_value_heads, hd = m.config.head_dim
        for l in 0 ..< m.layers.count {
            for (kv, ref) in [s.keys[l], s.values[l]].enumerated() {
                let p = (ref.buffer.contents() + ref.offset).bindMemory(to: UInt16.self, capacity: 1)
                for pos in from ..< min(to, s.capacity) {
                    for h in 0 ..< nkv {
                        for j in 0 ..< hd {
                            let v = UInt16(0x4100 | (((l * 2 + kv) * 997 + h * 131 + pos * 17 + j * 5) & 0x7F))
                            p[h * s.headStride + pos * s.posStride + j] = (j & 1) == 0 ? v : v | 0x8000
                        }
                    }
                }
            }
        }
    }

    /// Where element `e` of buffer `buf` sits in the K / V storage: "K layer l head h pos p" or "outside".
    func describe(_ m: NativeQwen3, _ buf: MTLBuffer, element e: Int) -> String {
        let s = m.kv
        for (name, refs) in [("K", s.keys), ("V", s.values)] {
            for (l, ref) in refs.enumerated() where ref.buffer === buf {
                let rel = e - ref.offset / 2
                guard rel >= 0 else { continue }
                let (h, p) = s.headStride > s.posStride
                    ? (rel / s.headStride, (rel % s.headStride) / s.posStride)
                    : ((rel % s.posStride) / s.headStride, rel / s.posStride)
                if h < m.config.num_key_value_heads && p < s.capacity { return "\(name) layer \(l) head \(h) pos \(p)" }
            }
        }
        return "outside the K/V regions"
    }

    /// Continues the prompt with forced static-plan steps from the cache length to `to`; returns the greedy token after.
    func extendPrompt(_ r: PlanRunner, _ prompt: [UInt32], to: Int) throws -> UInt32 {
        let start = r.model.position
        var first: UInt32 = 0
        try r.run(
            first: prompt[start], steps: to - start, forced: { i in start + i < to - 1 ? Int(prompt[start + i + 1]) : nil },
            onResult: { _, tok, _ in
                first = tok
                return true
            })
        XCTAssertEqual(r.model.position, to)
        return first
    }

    struct RowResult {
        var exactLogits = 0, argmaxEqual = false, kvEqual = false, firstKVDiff = ""
    }

    /// One (cache length plen, width M) case: M one-row decode steps (m.step) give the reference logits, argmax and K/V
    /// rows; the storage is snapshotted; the rows [plen, plen + M) get sentinels; the arm runs the M-row forward at plen.
    /// Compared: logits rows and argmax bit for bit; every byte of every K/V buffer against the snapshot.
    func rowCase(_ m: NativeQwen3, _ arm: ListArm, plen: Int, first: UInt32, M: Int) throws -> RowResult {
        m.setPosition(plen)
        var toks: [UInt32] = [first], ref: [[UInt16]] = [], refNext: [UInt32] = []
        for i in 0 ..< M {
            let nx = try m.step(token: toks[i])
            refNext.append(nx)
            ref.append(m.readBF16Bits(m.arena.logits, count: m.config.vocab_size))
            if i + 1 < M { toks.append(i < M / 2 ? nx : UInt32(1000 + 37 * i)) }
        }
        let bufs = kvBuffers(m)
        let expected = bufs.map { Data(bytes: $0.contents(), count: $0.length) }
        sentinelRows(m, from: plen, to: plen + M)
        m.setPosition(plen)
        try arm.forward(toks)
        var r = RowResult()
        for row in 0 ..< M where arm.v.logitsRow(row) == ref[row] { r.exactLogits += 1 }
        r.argmaxEqual = arm.v.argmaxRows(M) == refNext
        r.kvEqual = true
        for (i, b) in bufs.enumerated() {
            let same = expected[i].withUnsafeBytes { memcmp($0.baseAddress!, b.contents(), b.length) == 0 }
            if same { continue }
            r.kvEqual = false
            let n = b.length / 2
            let got = b.contents().bindMemory(to: UInt16.self, capacity: n)
            let e = expected[i].withUnsafeBytes { w -> Int in
                let x = w.bindMemory(to: UInt16.self)
                var k = 0
                while k < n && x[k] == got[k] { k += 1 }
                return k
            }
            if r.firstKVDiff.isEmpty { r.firstKVDiff = describe(m, b, element: e) }
        }
        XCTAssertEqual(m.position, plen + M)
        return r
    }

    func checkRows(_ m: NativeQwen3, _ arm: ListArm, _ r: PlanRunner, _ plan: [(Int, [Int])], label: String) throws {
        let prompt = Self.prompt(plan.map { $0.0 }.max()! + 1)
        m.reset()
        for (plen, Ms) in plan {
            let first = try extendPrompt(r, prompt, to: plen)
            for M in Ms {
                let x = try rowCase(m, arm, plen: plen, first: first, M: M)
                print("[EXP-0037 b] \(label) pos \(plen) M=\(M): \(x.exactLogits)/\(M) logits rows bit-identical, argmax equal \(x.argmaxEqual), K/V storage byte-equal \(x.kvEqual) \(x.firstKVDiff)")
                XCTAssertEqual(x.exactLogits, M, "\(label) pos \(plen) M=\(M) logits")
                XCTAssertTrue(x.argmaxEqual, "\(label) pos \(plen) M=\(M) argmax")
                XCTAssertTrue(x.kvEqual, "\(label) pos \(plen) M=\(M) K/V storage, first difference at \(x.firstKVDiff)")
            }
            m.setPosition(plen)
        }
    }

    /// (prompt length, widths): rows inside one-pass attention; rows crossing the 1024-key two-pass switch (GPU class
    /// s / d); rows above 4096 keys (the switch of the other classes). Every width 1 ... 16 at each.
    static let rowPlan: [(Int, [Int])] = [(40, Array(1 ... 16)), (1018, Array(1 ... 16)), (4088, Array(1 ... 16))]
    static let headPlan: [(Int, [Int])] = [(40, [1, 2, 7, 16]), (4088, [1, 16])]
    static let perRowPlan: [(Int, [Int])] = [(40, [2, 16]), (1018, [2, 7, 8, 16]), (4088, [8, 9, 16])]

    func testRowsBitIdenticalPositionMajor() throws {
        let m = try NativeQwen3(modelDirectory: try modelDir(), maxContext: 4224)
        let v = try VerifyRunner(model: m, maxM: 16)
        let r = try PlanRunner(model: m, inflight: 2)
        try checkRows(m, .runner(v), r, Self.rowPlan, label: "position-major")
        try checkRows(m, .headOnGrid(v), r, Self.headPlan, label: "position-major head-on-grid")
        v.rowTiles = false
        try checkRows(m, .runner(v), r, Self.perRowPlan, label: "position-major per-row attention")
        try weightTileArms(m, v, r, layout: "position-major")
    }

    /// EXP-0041: weight tiles (qmm_q4_rows) are default off; these arms switch them on (as OSCILLA_VERIFY_WEIGHT_TILES=1)
    /// with the policy tile on the full row plan, force the other production tiles, then switch them off again.
    static let weightTilePlan: [(Int, [Int])] = [(40, [2, 3, 5, 8, 9, 16]), (1018, [2, 7, 8, 16]), (4088, [3, 8, 16])]
    func weightTileArms(_ m: NativeQwen3, _ v: VerifyRunner, _ r: PlanRunner, layout: String) throws {
        v.rowTiles = true
        v.weightTiles = true
        v.forcedWeightTile = nil
        try checkRows(m, .runner(v), r, Self.rowPlan, label: "\(layout) weight tiles on (policy tile)")
        for mt in [2, 8] {
            v.forcedWeightTile = mt
            try checkRows(m, .runner(v), r, Self.weightTilePlan, label: "\(layout) weight tile MT=\(mt)")
        }
        v.forcedWeightTile = nil
        v.weightTiles = false
        try checkRows(m, .runner(v), r, Self.weightTilePlan, label: "\(layout) weight tiles off (EXP-0037 lists)")
    }

    func testRowsBitIdenticalHeadMajorInPlace() throws {
        let m = try NativeQwen3(modelDirectory: try modelDir(), maxContext: 4224, kvMode: .inPlace)
        let (s, bufs) = headMajor(m, cap: 4352)
        m.attachKV(s, position: 0, holder: bufs)
        let v = try VerifyRunner(model: m, maxM: 16)
        let r = try PlanRunner(model: m, inflight: 2)
        try checkRows(m, .runner(v), r, Self.rowPlan, label: "head-major in-place")
        try checkRows(m, .headOnGrid(v), r, Self.headPlan, label: "head-major head-on-grid")
        v.rowTiles = false
        try checkRows(m, .runner(v), r, Self.perRowPlan, label: "head-major per-row attention")
        try weightTileArms(m, v, r, layout: "head-major in-place")
    }

    /// EXP-0041 wide verify: a runner with maxM = 64 (VerifyRunner.widestM); M = 17 ... 64 rows, every row vs one-row
    /// decode (logits, argmax) and the whole K/V storage byte for byte, both layouts. Arms: weight tiles off (layers on
    /// grid x, head on grid x above 16 rows), weight tiles on (policy tile), forced MT = 8; plus rowsOnGrid = false
    /// (above 16 rows the runner falls back to grid x, since qmm_q4_mrow is instantiated for M <= 16). Rows cross the
    /// 1024-key two-pass switch at 1000 and lie above 4096 keys at 4088. Also M = 16 on the wide runner (lists equal the
    /// 16-row runner's).
    static let widePlan: [(Int, [Int])] = [(40, [16, 17, 24, 32, 64]), (1000, [24, 48]), (4088, [32, 64])]
    func testWideRowsBitIdentical() throws {
        for inPlace in [false, true] {
            let m = try NativeQwen3(modelDirectory: try modelDir(), maxContext: 4224, kvMode: inPlace ? .inPlace : .owned)
            var holder: [MTLBuffer] = []
            if inPlace {
                let (s, bufs) = headMajor(m, cap: 4352)
                m.attachKV(s, position: 0, holder: bufs)
                holder = bufs
            }
            let v = try VerifyRunner(model: m, maxM: VerifyRunner.widestM)
            let r = try PlanRunner(model: m, inflight: 2)
            let layout = inPlace ? "head-major in-place" : "position-major"
            v.weightTiles = false
            try checkRows(m, .runner(v), r, Self.widePlan, label: "\(layout) wide, weight tiles off")
            v.weightTiles = true
            try checkRows(m, .runner(v), r, Self.widePlan, label: "\(layout) wide, weight tiles on (policy)")
            v.forcedWeightTile = 8
            try checkRows(m, .runner(v), r, Self.widePlan, label: "\(layout) wide, weight tile MT=8")
            v.forcedWeightTile = nil
            v.weightTiles = false
            v.rowsOnGrid = false
            try checkRows(m, .runner(v), r, [(40, [16, 17, 32])], label: "\(layout) wide, rows-on-grid off")
            withExtendedLifetime(holder) {}
        }
    }

    /// EXP-0049: K1 switched off (rowsOnGrid = false, as OSCILLA_VERIFY_ROWS_GRID=0): o, gate/up and down by
    /// qmm_q4_mrow as before EXP-0037, q/k/v and RoPE stride-addressed. Same row and whole-K/V byte checks, both
    /// layouts, with and without K2 row tiles. (The headOnGrid arm is not used here: it assumes qmm runs only the head.)
    func testRowsBitIdenticalWithRowsOnGridOff() throws {
        let plan: [(Int, [Int])] = [(40, [1, 2, 7, 16]), (1018, [2, 8, 16]), (4088, [8, 16])]
        for inPlace in [false, true] {
            let m = try NativeQwen3(modelDirectory: try modelDir(), maxContext: 4224, kvMode: inPlace ? .inPlace : .owned)
            var holder: [MTLBuffer] = []
            if inPlace {
                let (s, bufs) = headMajor(m, cap: 4352)
                m.attachKV(s, position: 0, holder: bufs)
                holder = bufs
            }
            let v = try VerifyRunner(model: m, maxM: 16)
            let r = try PlanRunner(model: m, inflight: 2)
            v.rowsOnGrid = false
            let layout = inPlace ? "head-major in-place" : "position-major"
            try checkRows(m, .runner(v), r, plan, label: "\(layout) rows-on-grid off")
            v.rowTiles = false
            try checkRows(m, .runner(v), r, plan, label: "\(layout) rows-on-grid off, per-row attention")
            withExtendedLifetime(holder) {}
        }
    }

    /// NEGATIVE CONTROL for the byte check: K stored with the position-major head stride into head-major storage (the
    /// EXP-0037 harness bug) must be reported by the K/V byte comparison at 40 and at 4088 keys, whatever the logits do.
    func testByteCheckCatchesMisaddressedK() throws {
        let m = try NativeQwen3(modelDirectory: try modelDir(), maxContext: 4224, kvMode: .inPlace)
        let (s, bufs) = headMajor(m, cap: 4352)
        m.attachKV(s, position: 0, holder: bufs)
        let v = try VerifyRunner(model: m, maxM: 16)
        let r = try PlanRunner(model: m, inflight: 2)
        let bad = ListArm.misaddressedK(v, wrongHeadStride: m.config.head_dim)
        let prompt = Self.prompt(4089)
        m.reset()
        for plen in [40, 4088] {
            let first = try extendPrompt(r, prompt, to: plen)
            for M in [1, 8] {
                let x = try rowCase(m, bad, plen: plen, first: first, M: M)
                print("[EXP-0037 b negative control] misaddressed K pos \(plen) M=\(M): logits rows identical \(x.exactLogits)/\(M), K/V storage byte-equal \(x.kvEqual) (first difference \(x.firstKVDiff))")
                XCTAssertFalse(x.kvEqual, "byte check missed a misaddressed K store at pos \(plen) M=\(M)")
            }
            m.setPosition(plen)
        }
    }

    // MARK: (c) development diagnostics (OSCILLA_EXP0037_DIAG=1)

    func diag() throws {
        guard ProcessInfo.processInfo.environment["OSCILLA_EXP0037_DIAG"] == "1" else {
            throw XCTSkip("development diagnostic; set OSCILLA_EXP0037_DIAG=1")
        }
    }

    static func median(_ x: [Double]) -> Double {
        let s = x.sorted()
        return s.count % 2 == 1 ? s[s.count / 2] : (s[s.count / 2 - 1] + s[s.count / 2]) / 2
    }

    /// c_n(M) and per-op GPU time at cache length C (the BaselineBench --spec-cost definition), arms interleaved per
    /// rep: runner = VerifyRunner lists as built (K2 row tiles); perRowAttn = a runner with rowTiles = false (the
    /// per-row attention kernels); headGrid = runner lists with the output head on qmv_q4 (grid x).
    func testDiagnosticVerifyCost() throws {
        try diag()
        let env = ProcessInfo.processInfo.environment
        let Cs = (env["OSCILLA_EXP0037_C"] ?? "512,4096").split(separator: ",").map { Int($0)! }
        let widths = (env["OSCILLA_EXP0037_M"] ?? "1,2,4,8,16").split(separator: ",").map { Int($0)! }
        let reps = Int(env["OSCILLA_EXP0037_REPS"] ?? "30")!
        let opRounds = Int(env["OSCILLA_EXP0037_OP_ROUNDS"] ?? "3")!
        let maxM = widths.max()!
        for C in Cs {
            let m = try NativeQwen3(modelDirectory: try modelDir(), maxContext: ((C + maxM + 255) / 256) * 256)
            let r = try PlanRunner(model: m, inflight: 2)
            let first = try extendPrompt(r, Self.prompt(C), to: C)
            var fed: [UInt32] = [first]
            if maxM > 1 {
                try r.run(first: first, steps: maxM - 1, forced: { _ in nil }, onResult: { _, t, _ in fed.append(t); return true })
            }
            let v = try VerifyRunner(model: m, maxM: maxM)
            let vPerRow = try VerifyRunner(model: m, maxM: maxM)
            vPerRow.rowTiles = false
            let arms: [(String, ListArm)] = [("runner", .runner(v)), ("perRowAttn", .runner(vPerRow)), ("headGrid", .headOnGrid(v))]
            var plan: [Double] = []
            var t: [String: [Int: [Double]]] = [:]
            for rep in 0 ..< (3 + reps) {
                m.setPosition(C)
                try r.run(first: fed[0], steps: 1, forced: { _ in nil }, onResult: { _, _, _ in true })
                if rep >= 3 { plan.append(r.gpuSeconds) }
                for M in widths {
                    for (name, a) in arms {
                        m.setPosition(C)
                        let s = try a.forward(Array(fed[0 ..< M]))
                        if rep >= 3 { t[name, default: [:]][M, default: []].append(s) }
                    }
                }
            }
            m.setPosition(C)
            let p = Self.median(plan)
            print(String(format: "[EXP-0037 c] C=%d plan step GPU %.3f ms (median of %d)", C, p * 1e3, reps))
            for M in widths {
                var line = "[EXP-0037 c] C=\(C) M=\(M)"
                for (name, _) in arms {
                    let g = Self.median(t[name]![M]!)
                    line += " \(name) " + String(format: "%.3f ms c_n %.2f", g * 1e3, g / p)
                }
                print(line)
            }
            guard opRounds > 0 else { continue }
            for M in widths {
                var res: [String: [String: [Double]]] = [:]
                var order: [String] = []
                let labels = v.opLabels(try arms[0].1.list(m: M, pos: C))
                for l in labels where !order.contains(l) { order.append(l) }
                for _ in 0 ..< opRounds {
                    for (name, a) in arms {
                        m.setPosition(C)
                        let list = try a.list(m: M, pos: C)
                        let lab = v.opLabels(list)
                        res[name, default: [:]]["all", default: []].append(try v.timeOps(list, lab, nil, reps).0)
                        for op in order { res[name, default: [:]][op, default: []].append(try v.timeOps(list, lab, op, reps).0) }
                    }
                }
                for op in ["all"] + order {
                    var line = "[EXP-0037 c op] C=\(C) M=\(M) \(op)"
                    for (name, _) in arms { line += " \(name) " + String(format: "%.4f", Self.median(res[name]![op]!) * 1e3) }
                    print(line)
                }
            }
            m.setPosition(C)
        }
    }

    // MARK: EXP-0041 development diagnostic (OSCILLA_EXP0041_DIAG=1; never a result)

    /// c_n(M) of the verify forward with weight tiles off vs on, the BaselineBench --spec-cost definition (median GPU
    /// time of one M-row forward at cache length C / median GPU time of one static-plan decode step at the same C, 3
    /// warm-up reps), for widths beyond BaselineBench's 16-row cap. One runner per arm (maxM = the widest width), arms
    /// interleaved inside every rep in alternating order (ABBA over reps). Arms: off (EXP-0037 lists; above 16 rows the
    /// head on grid x), on (policy tile), mt2 / mt8 (forced). Optional per-op rounds for OSCILLA_EXP0041_OP_M.
    /// Env: OSCILLA_EXP0041_C (512,4096), OSCILLA_EXP0041_M (1..16,24,32,48,64), OSCILLA_EXP0041_REPS (30),
    /// OSCILLA_EXP0041_ARMS (off,on,mt2,mt8), OSCILLA_EXP0041_OP_M (8,16,32,64), OSCILLA_EXP0041_OP_ROUNDS (2).
    /// Output: "[EXP-0041 cost]" lines and one "[EXP-0041 json]" line per C.
    func testDiagnosticWeightTileCost() throws {
        guard ProcessInfo.processInfo.environment["OSCILLA_EXP0041_DIAG"] == "1" else {
            throw XCTSkip("development diagnostic; set OSCILLA_EXP0041_DIAG=1")
        }
        let env = ProcessInfo.processInfo.environment
        func ints(_ k: String, _ d: String) -> [Int] { (env[k] ?? d).split(separator: ",").map { Int($0)! } }
        let Cs = ints("OSCILLA_EXP0041_C", "512,4096")
        let widths = ints("OSCILLA_EXP0041_M", "1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,24,32,48,64")
        let reps = Int(env["OSCILLA_EXP0041_REPS"] ?? "30")!
        let armNames = (env["OSCILLA_EXP0041_ARMS"] ?? "off,on,mt2,mt8").split(separator: ",").map(String.init)
        let opWidths = ints("OSCILLA_EXP0041_OP_M", "8,16,32,64").filter { widths.contains($0) }
        let opRounds = Int(env["OSCILLA_EXP0041_OP_ROUNDS"] ?? "2")!
        let maxM = widths.max()!
        for C in Cs {
            let m = try NativeQwen3(modelDirectory: try modelDir(), maxContext: ((C + maxM + 255) / 256) * 256)
            let r = try PlanRunner(model: m, inflight: 2)
            let first = try extendPrompt(r, Self.prompt(C), to: C)
            var fed: [UInt32] = [first]
            if maxM > 1 {
                try r.run(first: first, steps: maxM - 1, forced: { _ in nil }, onResult: { _, t, _ in fed.append(t); return true })
            }
            var arms: [(String, VerifyRunner)] = []
            for a in armNames {
                let v = try VerifyRunner(model: m, maxM: maxM)
                switch a {
                case "off": v.weightTiles = false
                case "on": v.weightTiles = true; v.forcedWeightTile = nil
                case "mt2": v.weightTiles = true; v.forcedWeightTile = 2
                case "mt4": v.weightTiles = true; v.forcedWeightTile = 4
                case "mt8": v.weightTiles = true; v.forcedWeightTile = 8
                default: XCTFail("unknown arm \(a)"); return
                }
                arms.append((a, v))
            }
            var plan: [Double] = []
            var t: [String: [Int: [Double]]] = [:]
            var la: [Double] = []
            for rep in 0 ..< (3 + reps) {
                m.setPosition(C)
                try r.run(first: fed[0], steps: 1, forced: { _ in nil }, onResult: { _, _, _ in true })
                if rep >= 3 { plan.append(r.gpuSeconds) }
                for M in widths {
                    for (name, v) in (rep % 2 == 0 ? arms : arms.reversed()) {
                        m.setPosition(C)
                        try v.forward(Array(fed[0 ..< M]))
                        if rep >= 3 { t[name, default: [:]][M, default: []].append(v.lastGPUSeconds) }
                    }
                }
                var l = [Double](repeating: 0, count: 3)
                getloadavg(&l, 3)
                la.append(l[0])
            }
            m.setPosition(C)
            let p = Self.median(plan)
            print(String(format: "[EXP-0041 cost] C=%d plan step GPU %.4f ms (median of %d), load1 min %.2f max %.2f", C,
                p * 1e3, reps, la.min()!, la.max()!))
            var js: [String: Any] = ["C": C, "reps": reps, "plan_step_gpu_s_median": p, "load1_min": la.min()!,
                "load1_max": la.max()!, "gpu": m.ctx.device.name, "math": m.ctx.mathMode]
            var med: [String: [String: Double]] = [:]
            for M in widths {
                var line = "[EXP-0041 cost] C=\(C) M=\(M)"
                for (name, _) in arms {
                    let g = Self.median(t[name]![M]!)
                    med[name, default: [:]][String(M)] = g
                    line += " \(name) " + String(format: "%.4f ms c_n %.3f", g * 1e3, g / p)
                }
                print(line)
            }
            js["verify_gpu_s_median"] = med
            if opRounds > 0 {
                var om: [String: [String: [String: Double]]] = [:]
                for M in opWidths {
                    var res: [String: [String: [Double]]] = [:]
                    var order: [String] = []
                    for _ in 0 ..< opRounds {
                        for (name, v) in arms {
                            m.setPosition(C)
                            for (op, s, _) in try v.profileOps(m: M, pos: C, reps: reps) {
                                if !order.contains(op) { order.append(op) }
                                res[name, default: [:]][op, default: []].append(s)
                            }
                        }
                    }
                    for op in order {
                        var line = "[EXP-0041 cost op] C=\(C) M=\(M) \(op)"
                        for (name, _) in arms {
                            guard let xs = res[name]?[op] else { continue }
                            om[name, default: [:]][String(M), default: [:]][op] = Self.median(xs)
                            line += " \(name) " + String(format: "%.4f", Self.median(xs) * 1e3)
                        }
                        print(line)
                    }
                }
                js["op_gpu_s_median"] = om
                js["op_rounds"] = opRounds
            }
            let data = try JSONSerialization.data(withJSONObject: js, options: [.sortedKeys])
            print("[EXP-0041 json] " + String(decoding: data, as: UTF8.self))
            m.setPosition(C)
        }
    }
}
