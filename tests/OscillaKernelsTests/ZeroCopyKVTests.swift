// EXP-0033 part 4 (zero-copy KV): decode that reads and appends K/V in an external head-major storage (MLX's
// KVCacheSimple layout [kvHead][capacity][headDim] per layer, here allocated by the test) must give token ids, logits
// and appended K/V bit-identical to decode in the engine-owned position-major arena: the static plan (both attention
// variants: the run crosses the two-pass threshold at 1024 keys on this Mac's GPU class) and the round-1 step.
import Foundation
import Metal
import XCTest

@testable import OscillaCore
@testable import OscillaKernels

final class ZeroCopyKVTests: XCTestCase {
    /// Zeroed head-major storage for every layer, capacity `cap` (> maxContext on purpose: strides use the capacity).
    func headMajor(_ m: NativeQwen3, cap: Int) -> (NativeQwen3.KVStorage, [MTLBuffer]) {
        let nkv = m.config.num_key_value_heads, hd = m.config.head_dim, L = m.layers.count
        let bufs = (0 ..< 2 * L).map { _ in m.ctx.device.makeBuffer(length: nkv * cap * hd * 2, options: .storageModeShared)! }
        let s = NativeQwen3.KVStorage(
            keys: (0 ..< L).map { BufferRef(bufs[$0]) }, values: (0 ..< L).map { BufferRef(bufs[L + $0]) },
            headStride: cap * hd, posStride: hd, capacity: cap, label: "test-head-major")
        return (s, bufs)
    }

    /// Positions 0 ..< n of layer l's K or V as position-major bf16 bits, read through the storage's strides.
    func rows(_ m: NativeQwen3, _ s: NativeQwen3.KVStorage, layer l: Int, v: Bool, n: Int) -> [UInt16] {
        let nkv = m.config.num_key_value_heads, hd = m.config.head_dim
        let ref = v ? s.values[l] : s.keys[l]
        let p = (ref.buffer.contents() + ref.offset).bindMemory(to: UInt16.self, capacity: 1)
        var out = [UInt16]()
        out.reserveCapacity(n * nkv * hd)
        for pos in 0 ..< n {
            for h in 0 ..< nkv {
                for j in 0 ..< hd { out.append(p[h * s.headStride + pos * s.posStride + j]) }
            }
        }
        return out
    }

    func runPlan(_ r: PlanRunner, prompt: [Int], gen: Int) throws -> ([UInt32], [[UInt16]]) {
        let vocab = r.model.config.vocab_size
        var toks: [UInt32] = [], logits: [[UInt16]] = []
        let off = prompt.count - 1
        try r.run(
            first: UInt32(prompt[0]), steps: prompt.count + gen - 1, forced: { i in i < off ? prompt[i + 1] : nil },
            onResult: { i, tok, lp in
                if i >= off {
                    toks.append(tok)
                    logits.append(Array(UnsafeBufferPointer(start: lp, count: vocab)))
                }
                return true
            })
        return (toks, logits)
    }

    func testHeadMajorPlanBitIdenticalToPositionMajor() throws {
        guard let dir = NativeQwen3.defaultModelDirectory() else { throw XCTSkip("model not in HF cache") }
        let promptLen = 1010, gen = 24, mc = 1088
        let prompt = (0 ..< promptLen).map { ($0 * 7919 + 13) % 20000 + 1000 }
        let owned = try NativeQwen3(modelDirectory: dir, maxContext: mc)
        let (refTok, refLogits) = try runPlan(try PlanRunner(model: owned, inflight: 2), prompt: prompt, gen: gen)
        let n = owned.position

        let ext = try NativeQwen3(modelDirectory: dir, maxContext: mc, kvMode: .inPlace)
        XCTAssertEqual(ext.kvCacheBytes, 0, "in-place engine allocates no KV arena")
        let runner = try PlanRunner(model: ext, inflight: 2)
        XCTAssertThrowsError(try runner.run(first: 1, steps: 1, forced: { _ in nil }, onResult: { _, _, _ in true }),
            "no storage attached: capacity 0")
        let (s, bufs) = headMajor(ext, cap: 1280)
        ext.attachKV(s, position: 0, holder: bufs)
        let (tok, logits) = try runPlan(runner, prompt: prompt, gen: gen)
        XCTAssertEqual(tok, refTok)
        XCTAssertEqual(logits.count, refLogits.count)
        for (j, (a, b)) in zip(logits, refLogits).enumerated() where a != b {
            XCTFail("logits differ at generated position \(j)")
            break
        }
        XCTAssertEqual(ext.position, n)
        for l in 0 ..< owned.layers.count {
            for v in [false, true] where rows(ext, s, layer: l, v: v, n: n) != rows(owned, owned.kv, layer: l, v: v, n: n) {
                XCTFail("layer \(l) \(v ? "V" : "K") differs")
            }
        }
        print("[EXP-0033] head-major plan: \(tok.count) tokens, logits and \(n) positions of K/V bit-identical to position-major")

        // Fallback on the same engine: the arena is allocated on demand and the plan re-binds to it.
        ext.detachKV()
        try ext.useOwnedKV()
        XCTAssertGreaterThan(ext.kvCacheBytes, 0)
        let (tok2, logits2) = try runPlan(runner, prompt: prompt, gen: gen)
        XCTAssertEqual(tok2, refTok)
        XCTAssertTrue(zip(logits2, refLogits).allSatisfy { $0.0 == $0.1 }, "fallback logits")
    }

    func testHeadMajorRound1StepBitIdenticalToPositionMajor() throws {
        guard let dir = NativeQwen3.defaultModelDirectory() else { throw XCTSkip("model not in HF cache") }
        let mc = 256
        let prompt = (0 ..< 60).map { UInt32(($0 * 7919 + 13) % 20000 + 1000) }
        let owned = try NativeQwen3(modelDirectory: dir, maxContext: mc)
        let ext = try NativeQwen3(modelDirectory: dir, maxContext: mc, kvMode: .inPlace)
        let (s, bufs) = headMajor(ext, cap: 512)
        ext.attachKV(s, position: 0, holder: bufs)
        var a: UInt32 = 0, b: UInt32 = 0
        for t in prompt {
            a = try owned.step(token: t)
            b = try ext.step(token: t)
            XCTAssertEqual(owned.readBF16Bits(owned.arena.logits, count: owned.config.vocab_size),
                ext.readBF16Bits(ext.arena.logits, count: ext.config.vocab_size))
        }
        for _ in 0 ..< 8 {
            XCTAssertEqual(a, b)
            a = try owned.step(token: a)
            b = try ext.step(token: b)
        }
        XCTAssertEqual(a, b)
        let n = owned.position
        for l in 0 ..< owned.layers.count {
            for v in [false, true] where rows(ext, s, layer: l, v: v, n: n) != rows(owned, owned.kv, layer: l, v: v, n: n) {
                XCTFail("layer \(l) \(v ? "V" : "K") differs")
            }
        }
    }
}
