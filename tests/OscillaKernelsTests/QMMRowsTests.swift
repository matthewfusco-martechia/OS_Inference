// EXP-0041 kernel gate: qmm_q4_rows (Sources/OscillaKernels/Metal/QMMRows.metal.swift), the verify matvecs with weights
// loaded and decoded once per tile of MT input rows, against the one-row decode kernels with the rows on grid x
// (qmv_q4 / qmv_q4_multi, EXP-0037 K1, bit-identical to one-row decode by construction), bit for bit, on the real
// matrices of Qwen3-0.6B-4bit (layers 0 and 27 and the output head), random bf16 inputs, every M in 1 ... 16 plus
// 24, 32, 64 (wide verify), every production tile (MT = 2, 4, 8). q/k/v with V into the cache slots pos + m of a
// position-major and of a head-major cache (V elements outside the M slots untouched), gate/up, o, down, head.
// Runs in the math mode of OSCILLA_METAL_MATH (safe by default; the gate is safe and mixed). In relaxed / fast the
// family is not used by VerifyRunner (EXP-0041 lab: not identical there), so the test skips.
import Foundation
import Metal
import XCTest

@testable import OscillaCore
@testable import OscillaKernels

final class QMMRowsTests: XCTestCase {
    static let tiles = [2, 4, 8]
    static let widths = Array(1 ... 16) + [24, 32, 64]

    struct LCG {
        var s: UInt64
        mutating func next() -> UInt64 {
            s = s &* 6364136223846793005 &+ 1442695040888963407
            return s >> 33
        }
        mutating func bf16() -> UInt16 { UInt16(Float(Double(next() % 1_000_000) / 250_000.0 - 2.0).bitPattern >> 16) }
    }

    func model() throws -> NativeQwen3 {
        guard let dir = NativeQwen3.defaultModelDirectory() else { throw XCTSkip("model not in HF cache") }
        let m = try NativeQwen3(modelDirectory: dir, maxContext: 64)
        guard m.ctx.mathMode == "safe" || m.ctx.mathMode == "mixed" else {
            throw XCTSkip("qmm_q4_rows is used (and gated) in math modes safe and mixed only")
        }
        return m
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

    /// One dispatch of `pipeline` with the qmv_q4_multi / qmm_q4_rows bindings; grid (gridX, total / 8).
    func encode3(
        _ enc: MTLComputeCommandEncoder, _ m: NativeQwen3, pipeline: String, gridX: Int, _ a: QuantizedMatrix,
        _ ya: BufferRef, _ b: QuantizedMatrix?, _ yb: BufferRef?, _ c: QuantizedMatrix?, _ yc: BufferRef?, x: BufferRef,
        rows M: Int, pos: Int, slot: Int, head: SIMD2<Int32>
    ) {
        let b1 = b ?? a, c2 = c ?? b1
        enc.setComputePipelineState(m.ctx.pipeline(pipeline))
        for (i, mat) in [a, b1, c2].enumerated() {
            enc.bind(mat.weight, 4 * i)
            enc.bind(mat.scales, 4 * i + 1)
            enc.bind(mat.biases, 4 * i + 2)
        }
        enc.bind(ya, 3)
        enc.bind(yb ?? ya, 7)
        enc.bind(yc ?? yb ?? ya, 11)
        enc.bind(x, 12)
        enc.bytes(Int32(a.k), 13)
        let n1 = b.map { a.n + $0.n } ?? a.n
        enc.bytes(SIMD2<Int32>(Int32(a.n), Int32(n1)), 14)
        enc.bytes(Int32(slot), 15)
        enc.bytes(SIMD4<Int32>(Int32(pos), Int32(M), 0, 0), 16)
        enc.bytes(head, 17)
        let total = a.n + (b?.n ?? 0) + (c?.n ?? 0)
        enc.dispatchThreadgroups(
            MTLSize(width: gridX, height: total / 8, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    }

    func rowsPipeline(_ mt: Int) -> String { "qmm_q4_rows_g64_sg2_r4_mt\(mt)_bf16" }

    /// Single matrices (o, down of layers 0 and 27; the head): tile rows == grid-x qmv_q4 rows, nothing written past
    /// row M - 1.
    func testSingleMatrixRowsBitIdenticalToDecodeKernel() throws {
        let m = try model()
        var rng = LCG(s: 4101)
        let maxM = Self.widths.max()!
        var cases = 0
        for (name, mat) in [("o0", m.layers[0].o), ("down0", m.layers[0].down), ("o27", m.layers[27].o),
            ("down27", m.layers[27].down), ("head", m.embed)]
        {
            let x = buffer(m, (0 ..< maxM * mat.k).map { _ in rng.bf16() })
            let ref = zeros(m, maxM * mat.n)
            gpu(m) { m.kernels.qmv($0, mat, x: BufferRef(x), y: BufferRef(ref), rows: maxM) }
            let refBits = bits(ref)
            let widths = name == "head" ? [1, 2, 3, 4, 5, 7, 8, 9, 13, 16, 32, 64] : Self.widths
            for mt in Self.tiles {
                for M in widths {
                    let y = zeros(m, maxM * mat.n)
                    gpu(m) {
                        self.encode3(
                            $0, m, pipeline: self.rowsPipeline(mt), gridX: (M + mt - 1) / mt, mat, BufferRef(y), nil, nil,
                            nil, nil, x: BufferRef(x), rows: M, pos: 0, slot: 0, head: SIMD2(128, 128))
                    }
                    let got = bits(y)
                    XCTAssertEqual(Array(got[0 ..< M * mat.n]), Array(refBits[0 ..< M * mat.n]), "\(name) MT=\(mt) M=\(M)")
                    XCTAssertTrue(got[(M * mat.n)...].allSatisfy { $0 == 0 }, "\(name) MT=\(mt) M=\(M): wrote past row M - 1")
                    cases += 1
                }
            }
            print("[EXP-0041] qmm_q4_rows \(name) [\(mat.n)x\(mat.k)] MT = 2, 4, 8, M = \(widths): rows bit-identical to grid-x qmv_q4 (\(m.ctx.mathMode))")
        }
        print("[EXP-0041] single-matrix cases identical: \(cases)")
    }

    /// q/k/v (V into slots pos + m, position-major and head-major cache) and gate/up: tile rows == grid-x qmv_q4_multi.
    func testMultiMatrixRowsBitIdenticalAndVSlots() throws {
        let m = try model()
        let c = m.config, hd = c.head_dim, nkv = c.num_key_value_heads, cap = 160, pos0 = 37
        var rng = LCG(s: 4102)
        let maxM = Self.widths.max()!
        var cases = 0
        for l in [0, 27] {
            let L = m.layers[l]
            let x = buffer(m, (0 ..< maxM * L.q.k).map { _ in rng.bf16() })
            for (layout, slot, head) in [
                ("position-major", nkv * hd, SIMD2<Int32>(Int32(hd), Int32(hd))),
                ("head-major", hd, SIMD2<Int32>(Int32(hd), Int32(cap * hd))),
            ] {
                let cacheElems = nkv * cap * hd
                let qR = zeros(m, maxM * L.q.n), kR = zeros(m, maxM * L.k.n), vR = zeros(m, cacheElems)
                gpu(m) {
                    self.encode3(
                        $0, m, pipeline: "qmv_q4_multi_g64_sg2_r4_bf16", gridX: maxM, L.q, BufferRef(qR), L.k, BufferRef(kR),
                        L.v, BufferRef(vR), x: BufferRef(x), rows: maxM, pos: pos0, slot: slot, head: head)
                }
                let qr = bits(qR), kr = bits(kR), vr = bits(vR)
                for mt in Self.tiles {
                    for M in Self.widths {
                        let qG = zeros(m, maxM * L.q.n), kG = zeros(m, maxM * L.k.n), vG = zeros(m, cacheElems)
                        gpu(m) {
                            self.encode3(
                                $0, m, pipeline: self.rowsPipeline(mt), gridX: (M + mt - 1) / mt, L.q, BufferRef(qG), L.k,
                                BufferRef(kG), L.v, BufferRef(vG), x: BufferRef(x), rows: M, pos: pos0, slot: slot, head: head)
                        }
                        let qg = bits(qG), kg = bits(kG), vg = bits(vG)
                        XCTAssertEqual(Array(qg[0 ..< M * L.q.n]), Array(qr[0 ..< M * L.q.n]), "q l\(l) MT=\(mt) M=\(M)")
                        XCTAssertTrue(qg[(M * L.q.n)...].allSatisfy { $0 == 0 }, "q l\(l) MT=\(mt) M=\(M) past M")
                        XCTAssertEqual(Array(kg[0 ..< M * L.k.n]), Array(kr[0 ..< M * L.k.n]), "k l\(l) MT=\(mt) M=\(M)")
                        XCTAssertTrue(kg[(M * L.k.n)...].allSatisfy { $0 == 0 }, "k l\(l) MT=\(mt) M=\(M) past M")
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
                        XCTAssertEqual(bad, 0, "v \(layout) l\(l) MT=\(mt) M=\(M)")
                        XCTAssertEqual(written, M * nkv * hd)
                        cases += 1
                    }
                }
                print("[EXP-0041] qmm_q4_rows q/k/v l\(l) \(layout): MT = 2, 4, 8, M = 1..16, 24, 32, 64 bit-identical to grid-x qmv_q4_multi, V slots exact (\(m.ctx.mathMode))")
            }
            let gR = zeros(m, maxM * L.gate.n), uR = zeros(m, maxM * L.up.n)
            gpu(m) {
                self.encode3(
                    $0, m, pipeline: "qmv_q4_multi_g64_sg2_r4_bf16", gridX: maxM, L.gate, BufferRef(gR), L.up, BufferRef(uR),
                    nil, nil, x: BufferRef(x), rows: maxM, pos: 0, slot: 0, head: SIMD2(128, 128))
            }
            let gr = bits(gR), ur = bits(uR)
            for mt in Self.tiles {
                for M in Self.widths {
                    let gG = zeros(m, maxM * L.gate.n), uG = zeros(m, maxM * L.up.n)
                    gpu(m) {
                        self.encode3(
                            $0, m, pipeline: self.rowsPipeline(mt), gridX: (M + mt - 1) / mt, L.gate, BufferRef(gG), L.up,
                            BufferRef(uG), nil, nil, x: BufferRef(x), rows: M, pos: 0, slot: 0, head: SIMD2(128, 128))
                    }
                    let gg = bits(gG), ug = bits(uG)
                    XCTAssertEqual(Array(gg[0 ..< M * L.gate.n]), Array(gr[0 ..< M * L.gate.n]), "gate l\(l) MT=\(mt) M=\(M)")
                    XCTAssertEqual(Array(ug[0 ..< M * L.up.n]), Array(ur[0 ..< M * L.up.n]), "up l\(l) MT=\(mt) M=\(M)")
                    XCTAssertTrue(gg[(M * L.gate.n)...].allSatisfy { $0 == 0 } && ug[(M * L.up.n)...].allSatisfy { $0 == 0 },
                        "gate/up l\(l) MT=\(mt) M=\(M) past M")
                    cases += 1
                }
            }
            print("[EXP-0041] qmm_q4_rows gate/up l\(l): MT = 2, 4, 8, M = 1..16, 24, 32, 64 bit-identical to grid-x qmv_q4_multi (\(m.ctx.mathMode))")
        }
        print("[EXP-0041] multi-matrix cases identical: \(cases)")
    }

    /// Policy: M = 1 keeps the decode kernels; tiles only in safe / mixed.
    func testWeightTilePolicy() {
        XCTAssertEqual(VerifyRunner.weightTilePolicy(2), 2)
        XCTAssertEqual(VerifyRunner.weightTilePolicy(3), 4)
        XCTAssertEqual(VerifyRunner.weightTilePolicy(16), 4)
    }
}
