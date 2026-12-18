// EXP-0037 K2 kernel lab: sdpa_rows_one_pass / sdpa_rows_two_pass_1 (Sources/OscillaKernels/Metal/AttentionRows.metal.swift)
// against the per-row kernels the verify forward and decode run (sdpa_one_query; sdpa_two_pass_1 + _2), bit for bit
// (outputs, and for two-pass the partials, sums and maxs), random bf16 queries / K / V, position-major and head-major
// cache layouts, every row count 1 ... 16, two row bases, key counts below / across / above the TK = 4 split points
// and the two-pass switch, block counts 32 / 64 / 128.
// Gate tests: the production instantiation (MT = 1) from MetalContext in math modes safe, mixed and relaxed.
// Development only (OSCILLA_EXP0037_DIAG=1, never a result): larger tiles (MT = 2 / 4 / 8), compiled in a lab library
// with MetalContext's options mirrored, for identity per mode and timing of the 28-layer attention of an M-row verify
// at C = 512 (one-pass) and 4096 (two-pass).
import Foundation
import Metal
import XCTest

@testable import OscillaKernels

final class AttentionRowsTests: XCTestCase {
    static let nq = 16, nkv = 8, hd = 128, maxRows = 19

    struct LCG {
        var s: UInt64
        mutating func next() -> UInt64 {
            s = s &* 6364136223846793005 &+ 1442695040888963407
            return s >> 33
        }
        mutating func bf16() -> UInt16 { UInt16(Float(Double(next() % 1_000_000) / 250_000.0 - 2.0).bitPattern >> 16) }
    }

    final class Lab {
        let ctx: MetalContext
        let pipe: (String) -> MTLComputePipelineState
        let cap: Int
        let headMajor: Bool
        let q, k, v, out, partials: MTLBuffer
        let sums, maxs: MTLBuffer
        init(mode: String, cap: Int, headMajor: Bool, seed: UInt64, labTiles: Bool = false) throws {
            let c = try MetalContext(mathMode: mode)
            ctx = c
            pipe = labTiles ? try AttentionRowsTests.labLibrary(c.device, mode: mode) : { c.pipeline($0) }
            self.cap = cap
            self.headMajor = headMajor
            let d = ctx.device
            var rng = LCG(s: seed)
            func rand(_ n: Int) -> MTLBuffer {
                let bits = (0 ..< n).map { _ in rng.bf16() }
                return bits.withUnsafeBytes { d.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
            }
            q = rand(AttentionRowsTests.maxRows * AttentionRowsTests.nq * AttentionRowsTests.hd)
            k = rand(cap * AttentionRowsTests.nkv * AttentionRowsTests.hd)
            v = rand(cap * AttentionRowsTests.nkv * AttentionRowsTests.hd)
            out = d.makeBuffer(length: AttentionRowsTests.maxRows * AttentionRowsTests.nq * AttentionRowsTests.hd * 2, options: .storageModeShared)!
            partials = d.makeBuffer(length: AttentionRowsTests.maxRows * AttentionRowsTests.nq * 128 * AttentionRowsTests.hd * 2, options: .storageModeShared)!
            sums = d.makeBuffer(length: AttentionRowsTests.maxRows * AttentionRowsTests.nq * 128 * 4, options: .storageModeShared)!
            maxs = d.makeBuffer(length: AttentionRowsTests.maxRows * AttentionRowsTests.nq * 128 * 4, options: .storageModeShared)!
        }
        var kvHeadStride: UInt32 { UInt32(headMajor ? cap * AttentionRowsTests.hd : AttentionRowsTests.hd) }
        var seqStride: UInt32 { UInt32(headMajor ? AttentionRowsTests.hd : AttentionRowsTests.nkv * AttentionRowsTests.hd) }
        var scale: Float { 1 / Float(AttentionRowsTests.hd).squareRoot() }

        func clear() {
            memset(out.contents(), 0xFF, out.length)
            memset(partials.contents(), 0xFF, partials.length)
            memset(sums.contents(), 0xFF, sums.length)
            memset(maxs.contents(), 0xFF, maxs.length)
        }

        func encodeOne(_ enc: MTLComputeCommandEncoder, n0: Int, rowBase: Int, rows: Int, mt: Int?, k: MTLBuffer? = nil,
                       v: MTLBuffer? = nil) {
            var g = Int32(2), n = Int32(n0), hs = kvHeadStride, ss = seqStride, sc = scale, rb = Int32(rowBase), r = Int32(rows)
            enc.setBuffer(q, offset: 0, index: 0)
            enc.setBuffer(k ?? self.k, offset: 0, index: 1)
            enc.setBuffer(v ?? self.v, offset: 0, index: 2)
            enc.setBuffer(out, offset: 0, index: 3)
            enc.setBytes(&n, length: 4, index: 5)
            enc.setBytes(&hs, length: 4, index: 6)
            enc.setBytes(&ss, length: 4, index: 7)
            enc.setBytes(&sc, length: 4, index: 8)
            enc.setBytes(&rb, length: 4, index: 9)
            if let mt {
                enc.setComputePipelineState(pipe("sdpa_rows_one_pass_d128_bn32_g2_mt\(mt)_bf16"))
                enc.setBytes(&r, length: 4, index: 4)
                enc.dispatchThreadgroups(
                    MTLSize(width: AttentionRowsTests.nkv, height: (rows + mt - 1) / mt, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 1024, height: 1, depth: 1))
            } else {
                enc.setComputePipelineState(pipe("sdpa_one_query_d128_bn32_bf16"))
                enc.setBytes(&g, length: 4, index: 4)
                enc.dispatchThreadgroups(
                    MTLSize(width: AttentionRowsTests.nq, height: rows, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 1024, height: 1, depth: 1))
            }
        }

        func encodeTwo(_ enc: MTLComputeCommandEncoder, n0: Int, rowBase: Int, rows: Int, blocks: Int, mt: Int?,
                       k: MTLBuffer? = nil, v: MTLBuffer? = nil) {
            var n = Int32(n0), hs = kvHeadStride, ss = seqStride, sc = scale, rb = Int32(rowBase), r = Int32(rows)
            var bl = Int32(blocks)
            enc.setBuffer(q, offset: 0, index: 0)
            enc.setBuffer(k ?? self.k, offset: 0, index: 1)
            enc.setBuffer(v ?? self.v, offset: 0, index: 2)
            enc.setBuffer(partials, offset: 0, index: 3)
            enc.setBuffer(sums, offset: 0, index: 4)
            enc.setBuffer(maxs, offset: 0, index: 5)
            enc.setBytes(&n, length: 4, index: 6)
            enc.setBytes(&hs, length: 4, index: 7)
            enc.setBytes(&ss, length: 4, index: 8)
            enc.setBytes(&sc, length: 4, index: 9)
            enc.setBytes(&rb, length: 4, index: 10)
            if let mt {
                enc.setComputePipelineState(pipe("sdpa_rows_two_pass_1_d128_g2_mt\(mt)_bf16"))
                enc.setBytes(&r, length: 4, index: 11)
                enc.dispatchThreadgroups(
                    MTLSize(width: AttentionRowsTests.nkv, height: (rows + mt - 1) / mt, depth: blocks),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            } else {
                enc.setComputePipelineState(pipe("sdpa_two_pass_1_d128_bf16"))
                enc.dispatchThreadgroups(
                    MTLSize(width: AttentionRowsTests.nkv, height: rows, depth: blocks),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 2, depth: 1))
            }
            enc.setComputePipelineState(pipe("sdpa_two_pass_2_d128_bf16"))
            enc.setBuffer(partials, offset: 0, index: 0)
            enc.setBuffer(sums, offset: 0, index: 1)
            enc.setBuffer(maxs, offset: 0, index: 2)
            enc.setBuffer(out, offset: 0, index: 3)
            enc.setBytes(&bl, length: 4, index: 4)
            enc.setBytes(&rb, length: 4, index: 5)
            enc.dispatchThreadgroups(
                MTLSize(width: AttentionRowsTests.nq, height: rows, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 1024, height: 1, depth: 1))
        }

        func run(_ body: (MTLComputeCommandEncoder) -> Void) throws -> Double {
            let cb = ctx.queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder(dispatchType: .serial)!
            body(enc)
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            if let e = cb.error { throw e }
            return cb.gpuEndTime - cb.gpuStartTime
        }

        /// Output rows [rowBase, rowBase + rows) (bf16 bits) and, for two-pass, the pass-1 records of those rows.
        func snapshot(rowBase: Int, rows: Int, blocks: Int?) -> [UInt16] {
            let per = AttentionRowsTests.nq * AttentionRowsTests.hd
            let o = out.contents().bindMemory(to: UInt16.self, capacity: out.length / 2)
            var r = Array(UnsafeBufferPointer(start: o + rowBase * per, count: rows * per))
            if let b = blocks {
                let pp = partials.contents().bindMemory(to: UInt16.self, capacity: partials.length / 2)
                r += Array(UnsafeBufferPointer(start: pp + rowBase * per * b, count: rows * per * b))
                let n = AttentionRowsTests.nq * b
                for buf in [sums, maxs] {
                    let f = buf.contents().bindMemory(to: UInt32.self, capacity: buf.length / 4)
                    for x in UnsafeBufferPointer(start: f + rowBase * n, count: rows * n) {
                        r.append(UInt16(x & 0xFFFF))
                        r.append(UInt16(x >> 16))
                    }
                }
            }
            return r
        }
    }

    func checkOnePass(_ lab: Lab, label: String, mts: [Int] = [1], assert: Bool = true) throws {
        for mt in mts {
            let p = lab.pipe("sdpa_rows_one_pass_d128_bn32_g2_mt\(mt)_bf16")
            print("[EXP-0037 K2 lab] \(label) one-pass mt\(mt): maxTotalThreadsPerThreadgroup \(p.maxTotalThreadsPerThreadgroup)")
            XCTAssertGreaterThanOrEqual(p.maxTotalThreadsPerThreadgroup, 1024, "\(label) one-pass mt\(mt) cannot run 1024 threads")
        }
        var cases = 0, bad: [String] = []
        var badByMT: [Int: Int] = [:]
        for n0 in [1, 2, 31, 33, 40, 511, 1000, 1018, 4088] where n0 + 3 + 16 <= lab.cap {
            for rowBase in [0, 3] {
                for rows in 1 ... 16 {
                    lab.clear()
                    _ = try lab.run { lab.encodeOne($0, n0: n0, rowBase: rowBase, rows: rows, mt: nil) }
                    let ref = lab.snapshot(rowBase: rowBase, rows: rows, blocks: nil)
                    for mt in mts {
                        lab.clear()
                        _ = try lab.run { lab.encodeOne($0, n0: n0, rowBase: rowBase, rows: rows, mt: mt) }
                        cases += 1
                        if lab.snapshot(rowBase: rowBase, rows: rows, blocks: nil) != ref {
                            bad.append("n0 \(n0) base \(rowBase) rows \(rows) mt\(mt)")
                            badByMT[mt, default: 0] += 1
                        }
                    }
                }
            }
        }
        print("[EXP-0037 K2 lab] \(label) one-pass: \(cases - bad.count)/\(cases) tiles bit-identical to sdpa_one_query; differing by tile \(badByMT.sorted { $0.key < $1.key })" + (bad.isEmpty ? "" : "; first differences: \(bad.prefix(8))"))
        if assert { XCTAssertEqual(bad.count, 0, "\(label) one-pass: \(bad.prefix(8))") }
    }

    func checkTwoPass(_ lab: Lab, label: String, mts: [Int] = [1], assert: Bool = true) throws {
        var cases = 0, bad: [String] = []
        var badByMT: [Int: Int] = [:]
        var n0s = [1, 2, 129, 1018, 1023, 1100, 4088]
        var rng = LCG(s: 77)
        for _ in 0 ..< 4 { n0s.append(1024 + Int(rng.next() % 3000)) }
        for blocks in [32, 64, 128] {
            for n0 in n0s where n0 + 3 + 16 <= lab.cap {
                for rowBase in [0, 3] {
                    for rows in 1 ... 16 {
                        lab.clear()
                        _ = try lab.run { lab.encodeTwo($0, n0: n0, rowBase: rowBase, rows: rows, blocks: blocks, mt: nil) }
                        let ref = lab.snapshot(rowBase: rowBase, rows: rows, blocks: blocks)
                        for mt in mts {
                            lab.clear()
                            _ = try lab.run { lab.encodeTwo($0, n0: n0, rowBase: rowBase, rows: rows, blocks: blocks, mt: mt) }
                            cases += 1
                            if lab.snapshot(rowBase: rowBase, rows: rows, blocks: blocks) != ref {
                                bad.append("blocks \(blocks) n0 \(n0) base \(rowBase) rows \(rows) mt\(mt)")
                                badByMT[mt, default: 0] += 1
                            }
                        }
                    }
                }
            }
        }
        print("[EXP-0037 K2 lab] \(label) two-pass: \(cases - bad.count)/\(cases) tiles bit-identical to sdpa_two_pass_1 + _2 (outputs, partials, sums, maxs); differing by tile \(badByMT.sorted { $0.key < $1.key })" + (bad.isEmpty ? "" : "; first differences: \(bad.prefix(8))"))
        if assert { XCTAssertEqual(bad.count, 0, "\(label) two-pass: \(bad.prefix(8))") }
    }

    func gate(_ mode: String) throws {
        for hm in [false, true] {
            let lab = try Lab(mode: mode, cap: 4224, headMajor: hm, seed: hm ? 11 : 7)
            XCTAssertEqual(lab.ctx.mathMode, mode)
            try checkOnePass(lab, label: "\(mode) \(hm ? "head-major" : "position-major")")
            try checkTwoPass(lab, label: "\(mode) \(hm ? "head-major" : "position-major")")
        }
    }

    func testTilesBitIdenticalSafe() throws { try gate("safe") }
    func testTilesBitIdenticalMixed() throws { try gate("mixed") }
    func testTilesBitIdenticalRelaxed() throws { try gate("relaxed") }

    /// The tile kernels with MT = 2 / 4 (one-pass) and 2 / 4 / 8 (two-pass) instantiated, plus the per-row kernels, in a
    /// lab library compiled with MetalContext's options for `mode` (mixed: per-row and tile attention kernels from a
    /// relaxed build with OSCILLA_SDPA_TK4, as MetalContext takes every "sdpa" pipeline in that mode).
    static func labLibrary(_ d: MTLDevice, mode: String) throws -> (String) -> MTLComputePipelineState {
        var extra = ""
        for mt in [2, 4] {
            extra += """
                template [[host_name("lab_rows_one_pass_mt\(mt)")]] [[kernel]] void sdpa_rows_one_pass<bfloat16_t, 128, 32, 2, \(mt)>(
                    const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*, constant int&,
                    constant int&, constant uint&, constant uint&, constant float&, constant int&, uint3, uint3, uint, uint);

                """
        }
        for mt in [2, 4, 8] {
            extra += """
                template [[host_name("lab_rows_two_pass_1_mt\(mt)")]] [[kernel]] void sdpa_rows_two_pass_1<bfloat16_t, 128, 2, \(mt)>(
                    const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*, device bfloat16_t*, device float*,
                    device float*, constant int&, constant uint&, constant uint&, constant float&, constant int&, constant int&,
                    uint3, uint3, uint);

                """
        }
        guard #available(macOS 15.0, iOS 18.0, *) else { throw XCTSkip("math modes need macOS 15") }
        let o = MTLCompileOptions()
        o.languageVersion = .version3_1
        switch mode {
        case "mixed":
            o.mathMode = .relaxed
            o.preprocessorMacros = ["OSCILLA_SDPA_TK4": NSNumber(value: 1)]
        case "relaxed":
            o.mathMode = .relaxed
            o.preprocessorMacros = ["OSCILLA_MATH_RELAXED": NSNumber(value: 1)]
        default:
            o.mathMode = .safe
        }
        let lib = try d.makeLibrary(source: KernelSource.all + "\n" + extra, options: o)
        var cache: [String: MTLComputePipelineState] = [:]
        return { name in
            let fn = name.contains("_mt1_") ? name : name.hasPrefix("sdpa_rows_one_pass") ? "lab_rows_one_pass_mt" + name.split(separator: "_mt")[1].prefix(while: { $0.isNumber })
                : name.hasPrefix("sdpa_rows_two_pass_1") ? "lab_rows_two_pass_1_mt" + name.split(separator: "_mt")[1].prefix(while: { $0.isNumber })
                : name
            if let p = cache[fn] { return p }
            let p = try! d.makeComputePipelineState(function: lib.makeFunction(name: fn)!)
            cache[fn] = p
            return p
        }
    }

    /// Development only: identity of the larger tiles per math mode (reported, not asserted; see the kernel file).
    func testDiagnosticLargerTilesIdentity() throws {
        guard ProcessInfo.processInfo.environment["OSCILLA_EXP0037_DIAG"] == "1" else {
            throw XCTSkip("development diagnostic; set OSCILLA_EXP0037_DIAG=1")
        }
        for mode in ["safe", "mixed"] {
            for hm in [false, true] {
                let lab = try Lab(mode: mode, cap: 4224, headMajor: hm, seed: hm ? 13 : 5, labTiles: true)
                let l = "lab \(mode) \(hm ? "head-major" : "position-major")"
                try checkOnePass(lab, label: l, mts: [1, 2, 4], assert: false)
                try checkTwoPass(lab, label: l, mts: [1, 2, 4, 8], assert: false)
            }
        }
    }

    static func median(_ x: [Double]) -> Double {
        let s = x.sorted()
        return s.count % 2 == 1 ? s[s.count / 2] : (s[s.count / 2 - 1] + s[s.count / 2]) / 2
    }

    /// Development timing only: GPU time of the attention of one M-row verify (28 layers, separate K / V buffers per
    /// layer, position-major), per-row kernels vs every tile, interleaved, median of reps. Mode from OSCILLA_METAL_MATH.
    func testDiagnosticTileTiming() throws {
        guard ProcessInfo.processInfo.environment["OSCILLA_EXP0037_DIAG"] == "1" else {
            throw XCTSkip("development diagnostic; set OSCILLA_EXP0037_DIAG=1")
        }
        let env = ProcessInfo.processInfo.environment
        let mode = env["OSCILLA_METAL_MATH"] ?? "mixed"
        let reps = Int(env["OSCILLA_EXP0037_REPS"] ?? "15")!
        let layers = 28
        for (C, blocks) in [(512, 0), (4096, Int(env["OSCILLA_EXP0037_BLOCKS"] ?? "128")!)] {
            let lab = try Lab(mode: mode, cap: C + 32, headMajor: false, seed: 3, labTiles: true)
            var rng = LCG(s: 99)
            let n = lab.cap * Self.nkv * Self.hd
            let kv = (0 ..< 2 * layers).map { _ -> MTLBuffer in
                let bits = (0 ..< n).map { _ in rng.bf16() }
                return bits.withUnsafeBytes { lab.ctx.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
            }
            let mts: [Int?] = blocks == 0 ? [nil, 1, 2, 4] : [nil, 1, 2, 4, 8]
            for M in [1, 2, 4, 8, 16] {
                var t: [String: [Double]] = [:]
                for rep in 0 ..< (reps + 2) {
                    for mt in mts {
                        let s = try lab.run { enc in
                            for l in 0 ..< layers {
                                if blocks == 0 {
                                    lab.encodeOne(enc, n0: C + 1, rowBase: 0, rows: M, mt: mt, k: kv[l], v: kv[layers + l])
                                } else {
                                    lab.encodeTwo(enc, n0: C + 1, rowBase: 0, rows: M, blocks: blocks, mt: mt, k: kv[l], v: kv[layers + l])
                                }
                            }
                        }
                        if rep >= 2 { t[mt.map { "mt\($0)" } ?? "per-row", default: []].append(s) }
                    }
                }
                var line = "[EXP-0037 K2 lab timing] \(mode) C=\(C) \(blocks == 0 ? "one-pass" : "two-pass blocks \(blocks)") M=\(M):"
                for mt in mts {
                    let key = mt.map { "mt\($0)" } ?? "per-row"
                    line += " \(key) " + String(format: "%.3f", Self.median(t[key]!) * 1e3) + " ms"
                }
                print(line)
            }
        }
    }
}
