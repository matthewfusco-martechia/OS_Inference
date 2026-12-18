// EXP-0031 S3: the static plan (fused dispatches, GPU token feed-back, K steps in flight) must give token ids and
// logits bit-identical to the round-1 per-step decode, for every K. The run crosses MLX's two-pass attention
// threshold (1024 keys on this Mac's GPU class), so both plan variants are exercised.
import Foundation
import XCTest

@testable import OscillaCore
@testable import OscillaKernels

final class DecodePlanTests: XCTestCase {
    func testPlanBitIdenticalToRound1ForEveryK() throws {
        guard let dir = NativeQwen3.defaultModelDirectory() else { throw XCTSkip("model not in HF cache") }
        let m = try NativeQwen3(modelDirectory: dir, maxContext: 1088)
        let promptLen = 1010, gen = 24
        let prompt = (0 ..< promptLen).map { ($0 * 7919 + 13) % 20000 + 1000 }

        // Reference: round-1 engine (re-encode + wait each step), greedy.
        var refTok: [UInt32] = [], refLogits: [[UInt16]] = []
        var next: UInt32 = 0
        for t in prompt { next = try m.step(token: UInt32(t)) }
        refTok.append(next)
        refLogits.append(m.readBF16Bits(m.arena.logits, count: m.config.vocab_size))
        for _ in 1 ..< gen {
            next = try m.step(token: next)
            refTok.append(next)
            refLogits.append(m.readBF16Bits(m.arena.logits, count: m.config.vocab_size))
        }

        for k in [1, 2, 3, 8] {
            m.reset()
            let r = try PlanRunner(model: m, inflight: k)
            var toks: [UInt32] = [], logits: [[UInt16]] = []
            let off = promptLen - 1
            try r.run(
                first: UInt32(prompt[0]), steps: promptLen + gen - 1,
                forced: { i in i < off ? prompt[i + 1] : nil },
                onResult: { i, tok, lp in
                    if i >= off {
                        toks.append(tok)
                        logits.append(Array(UnsafeBufferPointer(start: lp, count: m.config.vocab_size)))
                    }
                    return true
                })
            XCTAssertEqual(toks, refTok, "tokens K=\(k)")
            XCTAssertEqual(logits.count, refLogits.count)
            for (j, (a, b)) in zip(logits, refLogits).enumerated() where a != b {
                XCTFail("logits differ at generated position \(j), K=\(k)")
                break
            }
            XCTAssertEqual(r.plan.dispatchesOnePass, 283)
            XCTAssertEqual(r.plan.dispatchesTwoPass, 311)
            print("[EXP-0031] plan K=\(k): \(toks.count) tokens and logits bit-identical to round 1; positions to \(m.position)")
        }
    }
}
