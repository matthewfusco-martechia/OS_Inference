// EXP-0053 (correctness-qa): reproducer for "native `mixed` is not bit-identical to stock mlx-swift-lm on Qwen3-4B".
//
// Cause (experiments/EXP-0053/NOTES.md): RMSNorm computes mean = acc / axis_size. mlx-swift 0.33 (7ede4fd) builds its
// metallib through SwiftPM, i.e. with Metal's default fast math (MLX's own CMake build passes -fno-fast-math,
// mlx/backend/metal/kernels/CMakeLists.txt:18; SwiftPM does not), so that division is a fast-math division in stock
// (rms_single_row, mlx/backend/metal/kernels/rms_norm.metal:61). The engine's `mixed` mode takes rms_norm,
// add_rms_norm, rms_norm_qk and embed_rms_norm from its SAFE library, where the division is IEEE. The two agree
// whenever axis_size is a power of two (1/D exact: Qwen3-0.6B D = 1024, 1.7B D = 2048, q/k norms D = 128) and differ
// by one fp32 ulp of the mean (hence of rsqrt) for some inputs when it is not (Qwen3-4B D = 2560), which moves a
// cluster of output elements by 1-2 bf16 ulp.
//
// Reference data: Fixtures/exp0053_rms_norm_mlx.safetensors, written by tools/reference/op-bisect (`--norm-scan 4096
// --dims 1024,2048,2560 --test-fixture ... --real-fixture ...`) on applegpu_g17s (M5 Pro), macOS 27.2:
//   d<D>_x [rows, D], d<D>_w [D], d<D>_mlx [rows, D]: MLXFast.rmsNorm(x, w, eps 1e-6) from mlx-swift 7ede4fd for
//     deterministic activation-like rows; for D = 2560 the selection includes the 2 rows (of 4096 scanned) where the
//     mixed engine differs from MLX.
//   q4b_x / q4b_w / q4b_mlx / q4b_a / q4b_b: the first differing instance in Qwen3-4B-4bit decode (layer 1
//     post_attention_layernorm, synthetic 512-token prompt, teacher-forced step 3, position 515); q4b_a + q4b_b = q4b_x
//     (residual add fused into the norm, the form DecodePlan dispatches: add_rms_norm_n4_bf16).
// Expected values were produced on the GPU named above; fast-math division on another GPU generation is not verified
// to round the same way [HW-VALIDATE].
//
// Tolerance: none. ADR 0009 / EXP-0031 round 4 define `mixed` as bit-identical to stock mlx-swift-lm.
// Status at f3ab20c6: the D = 1024 and D = 2048 tests pass; the D = 2560 tests FAIL (that is the reproducer).
import Foundation
import Metal
import XCTest

@testable import OscillaCore
@testable import OscillaKernels

final class Qwen3_4BIdentityTests: XCTestCase {
    struct Fixture {
        let file: SafeTensorsFile
        func bits(_ name: String) throws -> [UInt16] {
            // bf16 -> Float is exact, so the top 16 bits of the Float are the bf16 bits.
            try file.floats(name).map { UInt16(truncatingIfNeeded: $0.bitPattern >> 16) }
        }
        func shape(_ name: String) -> [Int] { file.tensors[name]?.shape ?? [] }
    }

    func load(_ ctx: MetalContext) throws -> Fixture {
        guard let url = Bundle.module.url(forResource: "exp0053_rms_norm_mlx", withExtension: "safetensors",
            subdirectory: "Fixtures")
        else { throw XCTSkip("fixture missing") }
        return Fixture(file: try SafeTensorsFile(url: url, device: ctx.device, requireGPUAlignment: false))
    }

    func buffer(_ ctx: MetalContext, _ b: [UInt16]) -> MTLBuffer {
        b.withUnsafeBytes { ctx.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
    }

    func read(_ b: MTLBuffer, _ n: Int) -> [UInt16] {
        Array(UnsafeBufferPointer(start: b.contents().assumingMemoryBound(to: UInt16.self), count: n))
    }

    func run(_ ctx: MetalContext, _ body: (MTLComputeCommandEncoder) -> Void) {
        let cb = ctx.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder(dispatchType: .serial)!
        body(enc)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
    }

    /// Rows not bit-identical, total differing elements, worst bf16 ulp distance.
    func compare(_ got: [UInt16], _ ref: [UInt16], d: Int) -> (rows: [Int], elems: Int, maxUlp: Int) {
        func ord(_ b: UInt16) -> Int { b & 0x8000 != 0 ? -Int(b & 0x7fff) : Int(b) }
        var rows: [Int] = [], elems = 0, worst = 0
        for r in 0 ..< ref.count / d {
            var e = 0
            for j in 0 ..< d where got[r * d + j] != ref[r * d + j] {
                e += 1
                worst = max(worst, abs(ord(got[r * d + j]) - ord(ref[r * d + j])))
            }
            if e > 0 { rows.append(r); elems += e }
        }
        return (rows, elems, worst)
    }

    /// The engine's standalone rms_norm_n4_bf16 (NativeQwen3.encodeLayer, the per-op path) in math mode `mixed`, on
    /// every fixture row of hidden size D, must equal MLX's output bit for bit.
    func checkStandalone(d: Int, file: StaticString = #filePath, line: UInt = #line) throws {
        let ctx = try MetalContext(mathMode: "mixed")
        let f = try load(ctx)
        let x = try f.bits("d\(d)_x"), w = try f.bits("d\(d)_w"), ref = try f.bits("d\(d)_mlx")
        let rows = f.shape("d\(d)_x").first ?? 0
        XCTAssertEqual(x.count, rows * d)
        let xb = buffer(ctx, x), wb = buffer(ctx, w)
        let ob = ctx.device.makeBuffer(length: rows * d * 2, options: .storageModeShared)!
        run(ctx) { Kernels(ctx).rmsNorm($0, x: BufferRef(xb), w: BufferRef(wb), out: BufferRef(ob), rows: rows, d: d, eps: 1e-6) }
        let c = compare(read(ob, rows * d), ref, d: d)
        print("[EXP-0053] rms_norm mixed D=\(d) (\(ctx.device.architecture.name)): \(rows - c.rows.count)/\(rows) rows "
            + "bit-identical to MLX; differing rows \(c.rows), \(c.elems) elements, max \(c.maxUlp) bf16 ulp")
        XCTAssertEqual(c.rows, [], "rms_norm (mixed) D=\(d): rows \(c.rows) differ from mlx-swift, \(c.elems) elements, "
            + "max \(c.maxUlp) bf16 ulp", file: file, line: line)
    }

    /// Qwen3-0.6B hidden size (power of two): passes at f3ab20c6.
    func testRMSNormMixedMatchesMLX_D1024() throws { try checkStandalone(d: 1024) }

    /// Qwen3-1.7B hidden size (power of two): passes at f3ab20c6.
    func testRMSNormMixedMatchesMLX_D2048() throws { try checkStandalone(d: 2048) }

    /// Qwen3-4B hidden size (not a power of two): FAILS at f3ab20c6 (2 of the fixture's rows).
    func testRMSNormMixedMatchesMLX_D2560() throws { try checkStandalone(d: 2560) }

    /// The real Qwen3-4B instance through BOTH kernels the engine uses for it: rms_norm_n4_bf16 (per-op path) and
    /// add_rms_norm_n4_bf16 (DecodePlan's fused residual add + norm, which also writes h = a + b). FAILS at f3ab20c6.
    func testQwen3_4BLayer1PostNormMatchesMLX() throws {
        let ctx = try MetalContext(mathMode: "mixed")
        let f = try load(ctx)
        let d = 2560
        let x = try f.bits("q4b_x"), w = try f.bits("q4b_w"), ref = try f.bits("q4b_mlx")
        let a = try f.bits("q4b_a"), b = try f.bits("q4b_b")
        XCTAssertEqual(x.count, d)

        let xb = buffer(ctx, x), wb = buffer(ctx, w)
        let o1 = ctx.device.makeBuffer(length: d * 2, options: .storageModeShared)!
        run(ctx) { Kernels(ctx).rmsNorm($0, x: BufferRef(xb), w: BufferRef(wb), out: BufferRef(o1), rows: 1, d: d, eps: 1e-6) }
        let c1 = compare(read(o1, d), ref, d: d)

        let ab = buffer(ctx, a), bb = buffer(ctx, b)
        let hb = ctx.device.makeBuffer(length: d * 2, options: .storageModeShared)!
        let o2 = ctx.device.makeBuffer(length: d * 2, options: .storageModeShared)!
        run(ctx) { enc in
            enc.setComputePipelineState(ctx.pipeline("add_rms_norm_n4_bf16"))
            enc.setBuffer(ab, offset: 0, index: 0)
            enc.setBuffer(bb, offset: 0, index: 1)
            enc.setBuffer(wb, offset: 0, index: 2)
            enc.setBuffer(hb, offset: 0, index: 3)
            enc.setBuffer(o2, offset: 0, index: 4)
            var eps: Float = 1e-6
            var ax = UInt32(d)
            enc.setBytes(&eps, length: 4, index: 5)
            enc.setBytes(&ax, length: 4, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: ((d / 4 + 31) / 32) * 32, height: 1, depth: 1))
        }
        XCTAssertEqual(read(hb, d), x, "add_rms_norm: h = a + b must equal the traced h (fixture consistency)")
        let c2 = compare(read(o2, d), ref, d: d)
        print("[EXP-0053] Qwen3-4B layer 1 post norm (\(ctx.device.architecture.name)): rms_norm \(c1.elems) elements "
            + "differ (max \(c1.maxUlp) ulp), add_rms_norm \(c2.elems) elements differ (max \(c2.maxUlp) ulp)")
        XCTAssertEqual(c1.elems, 0, "rms_norm (mixed) on the Qwen3-4B instance: \(c1.elems) elements differ from mlx-swift, "
            + "max \(c1.maxUlp) bf16 ulp")
        XCTAssertEqual(c2.elems, 0, "add_rms_norm (mixed) on the Qwen3-4B instance: \(c2.elems) elements differ from "
            + "mlx-swift, max \(c2.maxUlp) bf16 ulp")
    }
}
