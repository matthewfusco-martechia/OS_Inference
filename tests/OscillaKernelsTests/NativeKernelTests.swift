// EXP-0031 S1/S2 tests: every native Metal kernel, one whole layer, and a full 28-layer step against MLX.
//
// Reference data: Fixtures/exp0031_capture.safetensors, written by experiments/EXP-0031/tools/capture_activations.py
// (mlx 0.32.5 / mlx-lm 0.32.2): one decode step of Qwen3-0.6B-4bit at position 39 of a fixed 40-token prompt fed
// one token at a time, every intermediate of layers 0 and 27, the logits and the argmax. Real weights come from the
// local Hugging Face cache (the test is skipped if the model is absent).
//
// Tolerance (DESIGN.md s9), the same for every bf16-output kernel and justified from the dtype: the kernels repeat
// MLX's fp32 operation order and round once to bf16, so the expected difference is zero; a different fp32 rounding
// inside (e.g. a contraction to FMA) can move a value across one bf16 rounding boundary, so we allow at most 1 bf16
// ULP of the reference per element, and print the number of exactly equal elements. Indices (argmax) are exact.
import Foundation
import Metal
import XCTest

@testable import OscillaCore
@testable import OscillaKernels

final class NativeKernelTests: XCTestCase {
    nonisolated(unsafe) static var shared: (NativeQwen3, SafeTensorsFile)?

    func env() throws -> (NativeQwen3, SafeTensorsFile) {
        if let s = Self.shared { return s }
        guard let dir = NativeQwen3.defaultModelDirectory() else { throw XCTSkip("Qwen3-0.6B-4bit not in HF cache") }
        let m = try NativeQwen3(modelDirectory: dir, maxContext: 256)
        guard let url = Bundle.module.url(forResource: "exp0031_capture", withExtension: "safetensors",
            subdirectory: "Fixtures")
        else { throw XCTSkip("fixture missing") }
        let f = try SafeTensorsFile(url: url, device: m.ctx.device, requireGPUAlignment: false)
        Self.shared = (m, f)
        return (m, f)
    }

    // MARK: helpers

    func upload(_ m: NativeQwen3, _ bits: [UInt16]) -> MTLBuffer {
        bits.withUnsafeBytes { m.ctx.device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
    }

    func empty(_ m: NativeQwen3, _ n: Int) -> MTLBuffer {
        m.ctx.device.makeBuffer(length: n * 2, options: .storageModeShared)!
    }

    func run(_ m: NativeQwen3, _ body: (MTLComputeCommandEncoder) -> Void) {
        let cb = m.ctx.queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder(dispatchType: .serial)!
        body(enc)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertNil(cb.error)
    }

    static func ordered(_ b: UInt16) -> Int { b & 0x8000 != 0 ? -Int(b & 0x7fff) : Int(b) }

    /// Elementwise check under the 1-bf16-ULP rule; returns (exact, maxUlp).
    @discardableResult
    func check(
        _ name: String, _ got: [UInt16], _ ref: [UInt16], maxUlp: Int = 1, file: StaticString = #filePath,
        line: UInt = #line
    ) -> (Int, Int) {
        XCTAssertEqual(got.count, ref.count, name, file: file, line: line)
        var exact = 0, worst = 0
        for (a, b) in zip(got, ref) {
            let d = abs(Self.ordered(a) - Self.ordered(b))
            if d == 0 { exact += 1 }
            worst = max(worst, d)
        }
        print("[EXP-0031] \(name): \(exact)/\(ref.count) exact, max \(worst) bf16 ULP")
        XCTAssertLessThanOrEqual(worst, maxUlp, "\(name): max ULP \(worst)", file: file, line: line)
        return (exact, worst)
    }

    func bits(_ m: NativeQwen3, _ b: MTLBuffer, _ n: Int, offset: Int = 0) -> [UInt16] {
        m.readBF16Bits(b, offset: offset, count: n)
    }

    // MARK: kernels

    func testQMVAllProjectionsAndHead() throws {
        let (m, f) = try env()
        for l in [0, 27] {
            let L = m.layers[l]
            let cases: [(String, QuantizedMatrix, String)] = [
                ("q", L.q, "xn"), ("k", L.k, "xn"), ("v", L.v, "xn"), ("r1", L.o, "ao"),
                ("g", L.gate, "hn"), ("u", L.up, "hn"), ("r2", L.down, "a"),
            ]
            for (out, mat, inp) in cases {
                let x = upload(m, try f.bf16Bits("l\(l).\(inp)"))
                let y = empty(m, mat.n)
                run(m) { m.kernels.qmv($0, mat, x: BufferRef(x), y: BufferRef(y)) }
                check("qmv l\(l).\(out) [\(mat.n)x\(mat.k)]", bits(m, y, mat.n), try f.bf16Bits("l\(l).\(out)"))
            }
        }
        let x = upload(m, try f.bf16Bits("xf"))
        let y = empty(m, m.embed.n)
        run(m) { m.kernels.qmv($0, m.embed, x: BufferRef(x), y: BufferRef(y)) }
        check("qmv head [151936x1024]", bits(m, y, m.embed.n), try f.bf16Bits("logits"))
    }

    func testRMSNormAllUses() throws {
        let (m, f) = try env()
        let c = m.config
        for l in [0, 27] {
            let L = m.layers[l]
            let cases: [(String, String, BufferRef, Int, Int)] = [
                ("x", "xn", L.inputNorm, 1, c.hidden_size), ("h", "hn", L.postNorm, 1, c.hidden_size),
                ("q", "qn", L.qNorm, c.num_attention_heads, c.head_dim),
                ("k", "kn", L.kNorm, c.num_key_value_heads, c.head_dim),
            ]
            for (inp, out, w, rows, d) in cases {
                let x = upload(m, try f.bf16Bits("l\(l).\(inp)"))
                let y = empty(m, rows * d)
                run(m) { m.kernels.rmsNorm($0, x: BufferRef(x), w: w, out: BufferRef(y), rows: rows, d: d, eps: c.rms_norm_eps) }
                check("rms_norm l\(l).\(out) (\(rows)x\(d))", bits(m, y, rows * d), try f.bf16Bits("l\(l).\(out)"))
            }
        }
        let x = upload(m, try f.bf16Bits("l27.out"))
        let y = empty(m, c.hidden_size)
        run(m) {
            m.kernels.rmsNorm($0, x: BufferRef(x), w: m.finalNorm, out: BufferRef(y), rows: 1, d: c.hidden_size, eps: c.rms_norm_eps)
        }
        check("rms_norm final", bits(m, y, c.hidden_size), try f.bf16Bits("xf"))
    }

    func testRoPE() throws {
        let (m, f) = try env()
        let c = m.config
        let pos = Int(try f.int32s("pos")[0])
        for l in [0, 27] {
            for (inp, out, heads) in [("qn", "qr", c.num_attention_heads), ("kn", "kr", c.num_key_value_heads)] {
                let x = upload(m, try f.bf16Bits("l\(l).\(inp)"))
                let y = empty(m, heads * c.head_dim)
                run(m) {
                    m.kernels.rope(
                        $0, x: BufferRef(x), out: BufferRef(y), heads: heads, d: c.head_dim, offset: pos,
                        baseLog2: m.baseLog2, outHeadStride: c.head_dim)
                }
                check("rope l\(l).\(out) pos \(pos)", bits(m, y, heads * c.head_dim), try f.bf16Bits("l\(l).\(out)"))
            }
        }
    }

    func testAttentionGQA() throws {
        let (m, f) = try env()
        let c = m.config
        let n = Int(try f.int32s("pos")[0]) + 1
        for l in [0, 27] {
            let q = upload(m, try f.bf16Bits("l\(l).qr"))
            let kc = upload(m, try f.bf16Bits("l\(l).kcache"))
            let vc = upload(m, try f.bf16Bits("l\(l).vcache"))
            let y = empty(m, c.num_attention_heads * c.head_dim)
            run(m) {
                m.kernels.attention(
                    $0, q: BufferRef(q), kCache: BufferRef(kc), vCache: BufferRef(vc), out: BufferRef(y),
                    qHeads: c.num_attention_heads, kvHeads: c.num_key_value_heads, n: n, kvHeadStride: c.head_dim,
                    seqStride: c.num_key_value_heads * c.head_dim, scale: m.scale)
            }
            check("sdpa l\(l) (16q/8kv, \(n) keys)", bits(m, y, 2048), try f.bf16Bits("l\(l).ao"))
        }
    }

    func testElementwise() throws {
        let (m, f) = try env()
        for l in [0, 27] {
            for (a, b, out, n) in [("x", "r1", "h", 1024), ("h", "r2", "out", 1024)] {
                let ba = upload(m, try f.bf16Bits("l\(l).\(a)")), bb = upload(m, try f.bf16Bits("l\(l).\(b)"))
                let y = empty(m, n)
                run(m) { m.kernels.add($0, a: BufferRef(ba), b: BufferRef(bb), out: BufferRef(y), n: n) }
                check("add l\(l).\(out)", bits(m, y, n), try f.bf16Bits("l\(l).\(out)"))
            }
            let g = upload(m, try f.bf16Bits("l\(l).g")), u = upload(m, try f.bf16Bits("l\(l).u"))
            let y = empty(m, 3072)
            run(m) { m.kernels.swiglu($0, gate: BufferRef(g), up: BufferRef(u), out: BufferRef(y), n: 3072) }
            check("swiglu l\(l)", bits(m, y, 3072), try f.bf16Bits("l\(l).a"))
        }
    }

    func testEmbedding() throws {
        let (m, f) = try env()
        var tok = UInt32(try f.int32s("token")[0])
        let t = m.ctx.device.makeBuffer(bytes: &tok, length: 4, options: .storageModeShared)!
        let y = empty(m, 1024)
        run(m) { m.kernels.embed($0, table: m.embed, token: BufferRef(t), out: BufferRef(y)) }
        check("embed token \(tok)", bits(m, y, 1024), try f.bf16Bits("embed_x"))
    }

    func testArgmaxOnMLXLogitsAndTies() throws {
        let (m, f) = try env()
        let logits = upload(m, try f.bf16Bits("logits"))
        let r = m.ctx.device.makeBuffer(length: 4, options: .storageModeShared)!
        run(m) { m.kernels.argmax($0, x: BufferRef(logits), n: 151936, result: BufferRef(r)) }
        XCTAssertEqual(Int32(r.contents().load(as: UInt32.self)), try f.int32s("argmax")[0])
        // Ties: equal maxima at several indices spread across threads and simdgroups -> lowest index wins.
        for idx in [[5, 9000, 151935], [151935, 77], [1024, 1025, 2048], [0, 3]] {
            var v = [UInt16](repeating: 0xC000, count: 151936)  // -2.0
            for i in idx { v[i] = 0x4000 }  // 2.0
            let b = upload(m, v)
            run(m) { m.kernels.argmax($0, x: BufferRef(b), n: v.count, result: BufferRef(r)) }
            XCTAssertEqual(Int(r.contents().load(as: UInt32.self)), idx.min()!, "tie \(idx)")
        }
    }

    // MARK: whole layer (S1 -> S2 bridge)

    /// One transformer layer through NativeQwen3.encodeLayer, KV cache preloaded with MLX's positions 0..pos-1.
    func testWholeLayerMatchesMLX() throws {
        let (m, f) = try env()
        let pos = Int(try f.int32s("pos")[0])
        let rowBytes = m.kvStride * 2
        for l in [0, 27] {
            let kc = try f.bf16Bits("l\(l).kcache"), vc = try f.bf16Bits("l\(l).vcache")
            let base = l * m.layerCacheBytes
            kc.withUnsafeBytes { memcpy(m.kCache.contents() + base, $0.baseAddress!, pos * rowBytes) }
            vc.withUnsafeBytes { memcpy(m.vCache.contents() + base, $0.baseAddress!, pos * rowBytes) }
            let x = try f.bf16Bits("l\(l).x")
            x.withUnsafeBytes { memcpy(m.arena.x.contents(), $0.baseAddress!, $0.count) }
            run(m) { m.encodeLayer($0, layer: l, pos: pos) }
            check("layer \(l) output", bits(m, m.arena.x, 1024), try f.bf16Bits("l\(l).out"))
            check("layer \(l) attention out", bits(m, m.arena.ao, 2048), try f.bf16Bits("l\(l).ao"))
            check("layer \(l) K append", bits(m, m.kCache, m.kvStride, offset: base + pos * rowBytes),
                Array(kc[(pos * m.kvStride)...]))
            check("layer \(l) V append", bits(m, m.vCache, m.kvStride, offset: base + pos * rowBytes),
                Array(vc[(pos * m.kvStride)...]))
        }
    }

    // MARK: full step (all 28 layers, head, argmax)

    /// The whole native forward over the fixture prompt, one token per step, against MLX run the same way.
    func testFullForwardLogitsMatchMLXSingleStep() throws {
        let (m, f) = try env()
        let n = Int(try f.int32s("pos")[0]) + 1
        let ids = (0 ..< n).map { UInt32(($0 * 7919 + 13) % 20000 + 1000) }
        XCTAssertEqual(ids.last, UInt32(try f.int32s("token")[0]))
        m.reset()
        var next: UInt32 = 0
        for t in ids { next = try m.step(token: t) }
        XCTAssertEqual(Int32(next), try f.int32s("argmax")[0])
        check("full forward logits (28 layers, pos \(n - 1))", bits(m, m.arena.logits, 151936), try f.bf16Bits("logits"))
        m.reset()
    }
}

/// The attention-kernel routing mirrors MLX's (scaled_dot_product_attention.cpp); end-to-end bit-exactness of the
/// 2-pass path at >= 1024 keys is checked by experiments/EXP-0031/tools/parity.py (oracle section, long_1k).
final class AttentionPolicyTests: XCTestCase {
    func testRoutingMirrorsMLX() {
        // M-series 's' class (this Mac): 2-pass from 1024 keys, 64 blocks for GQA 2 at any length.
        XCTAssertEqual(AttentionPolicy.choose(gpuClass: "s", keys: 1023, qHeads: 16, kvHeads: 8), .onePass)
        XCTAssertEqual(AttentionPolicy.choose(gpuClass: "s", keys: 1024, qHeads: 16, kvHeads: 8), .twoPass(blocks: 64))
        XCTAssertEqual(AttentionPolicy.choose(gpuClass: "s", keys: 9000, qHeads: 16, kvHeads: 8), .twoPass(blocks: 64))
        // 'd' class: 128 blocks; 256 past 8192 keys for GQA 2.
        XCTAssertEqual(AttentionPolicy.choose(gpuClass: "d", keys: 2000, qHeads: 16, kvHeads: 8), .twoPass(blocks: 128))
        XCTAssertEqual(AttentionPolicy.choose(gpuClass: "d", keys: 9000, qHeads: 16, kvHeads: 8), .twoPass(blocks: 256))
        // Other classes (e.g. phone GPUs): 2-pass only with GQA from 4096 keys, 32 blocks.
        XCTAssertEqual(AttentionPolicy.choose(gpuClass: "p", keys: 4095, qHeads: 16, kvHeads: 8), .onePass)
        XCTAssertEqual(AttentionPolicy.choose(gpuClass: "p", keys: 4096, qHeads: 16, kvHeads: 8), .twoPass(blocks: 32))
    }
}
