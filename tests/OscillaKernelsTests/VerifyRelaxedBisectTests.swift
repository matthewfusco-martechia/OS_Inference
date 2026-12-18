// EXP-0031 round 3 step 3 diagnostic: under a given Metal math mode, which dispatch of the M = 1 verify forward first
// produces output different from the matching dispatch of the S3 decode plan (same token, same position, same cache)?
// Prints per-dispatch equality of the named intermediate buffers for layer 0. Math mode from OSCILLA_BISECT_MATH
// (default relaxed). Diagnostic only: asserts nothing about the math (it reports).
import Foundation
import Metal
import XCTest

@testable import OscillaCore
@testable import OscillaKernels

final class VerifyRelaxedBisectTests: XCTestCase {
    func testBisectVerifyVsPlanLayer0() throws {
        guard let dir = NativeQwen3.defaultModelDirectory() else { throw XCTSkip("model not in HF cache") }
        let mm = ProcessInfo.processInfo.environment["OSCILLA_BISECT_MATH"] ?? "relaxed"
        let m = try NativeQwen3(modelDirectory: dir, maxContext: 1100, context: try MetalContext(mathMode: mm))
        let v = try VerifyRunner(model: m)
        let plan = try DecodePlan(model: m, ringSize: 2)
        let P = 512
        m.reset()
        var next: UInt32 = 0
        for i in 0 ..< P { next = try m.step(token: UInt32((i * 7919 + 13) % 20000 + 1000)) }
        let vl = v.build(m: 1, onePass: 1)
        let pl = plan.onePass
        XCTAssertEqual(vl.count, pl.count + 1)  // verify_accept
        let a = m.arena
        // (verify buffer, plan buffer, name, element count) - bf16 elements
        let c = m.config
        let pairs: [(MTLBuffer, MTLBuffer, String, Int)] = [
            (v.x, a.x, "x", c.hidden_size), (v.xn, a.xn, "xn", c.hidden_size), (v.q, a.q, "q", c.num_attention_heads * c.head_dim),
            (v.k, a.k, "k", c.num_key_value_heads * c.head_dim), (v.qn, a.qn, "qn", c.num_attention_heads * c.head_dim),
            (v.kn, a.kn, "kn", c.num_key_value_heads * c.head_dim), (v.qr, a.qr, "qr", c.num_attention_heads * c.head_dim),
            (v.ao, a.ao, "ao", c.num_attention_heads * c.head_dim), (v.r1, a.r1, "r1", c.hidden_size),
            (v.h, a.h, "h", c.hidden_size), (v.hn, a.hn, "hn", c.hidden_size), (v.g, a.g, "g", c.intermediate_size),
            (v.u, a.u, "u", c.intermediate_size), (v.a, a.a, "a", c.intermediate_size), (v.r2, a.r2, "r2", c.hidden_size),
        ]
        func run(_ list: ContiguousArray<DecodePlan.Dispatch>, _ n: Int, isPlan: Bool) {
            let cb = m.ctx.queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder(dispatchType: .serial)!
            for d in list.prefix(n) {
                enc.setComputePipelineState(d.pipeline)
                for bd in d.binds {
                    var off = bd.offset
                    if isPlan { switch bd.slot { case .params: off = 0; case .paramsN: off = 4; case .token, .argmax: off = 0; case .tokenRing: off = 0; case .logits: off = 0; case .none: break } }
                    enc.setBuffer(bd.buffer, offset: off, index: bd.index)
                }
                if d.threadgroups { enc.dispatchThreadgroups(d.size, threadsPerThreadgroup: d.threadgroup) } else {
                    enc.dispatchThreads(d.size, threadsPerThreadgroup: d.threadgroup)
                }
            }
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        }
        let names = ["embed+norm", "qkv", "qk_norm", "rope", "sdpa", "o", "add+norm", "gate/up", "swiglu", "down", "add+norm(next)"]
        var shown = 0
        for n in 1 ... pl.count {
            // verify prefix
            v.tokens.contents().storeBytes(of: next, as: UInt32.self)
            let vp = v.params.contents().bindMemory(to: Int32.self, capacity: 4)
            vp[0] = Int32(P); vp[1] = 1; vp[2] = Int32(P + 1); vp[3] = 0
            run(vl, n, isPlan: false)
            // plan prefix
            plan.tokenRing.contents().storeBytes(of: next, as: UInt32.self)
            plan.writeParams(slot: 0, pos: P, forcedNext: -1, nextSlot: 1)
            run(pl, n, isPlan: true)
            var diffs: [String] = []
            for (vb, pb, name, cnt) in pairs {
                if memcmp(vb.contents(), pb.contents(), cnt * 2) != 0 {
                    let x = vb.contents().bindMemory(to: UInt16.self, capacity: cnt)
                    let y = pb.contents().bindMemory(to: UInt16.self, capacity: cnt)
                    var nd = 0, mu = 0
                    for i in 0 ..< cnt where x[i] != y[i] { nd += 1; mu = max(mu, abs(Int(x[i]) - Int(y[i]))) }
                    diffs.append("\(name)(\(nd)/\(cnt), max \(mu) ulp)")
                }
            }
            // layer 0 always printed; later only the first few dispatches with a difference
            if n <= 11 || (!diffs.isEmpty && shown < 6) {
                if n > 11 { shown += 1 }
                let li = n <= 1 ? 0 : (n - 2) / 10, oi = n <= 1 ? 0 : (n - 2) % 10 + 1
                print("[EXP-0031 bisect \(mm)] after dispatch \(n) (layer \(li) \(names[oi])): buffers differing: \(diffs)")
            }
        }
        // whole forward: logits
        m.setPosition(P)
        try v.forward([next])
        let wide = v.logitsRow(0)
        m.setPosition(P)
        var planRow: [UInt16] = []
        let runner = try PlanRunner(model: m, inflight: 1)
        try runner.run(first: next, steps: 1, forced: { _ in nil }, onResult: { _, _, lp in
            planRow = Array(UnsafeBufferPointer(start: lp, count: c.vocab_size)); return true })
        m.setPosition(P)
        _ = try m.step(token: next)
        let stepRow = m.readBF16Bits(m.arena.logits, count: c.vocab_size)
        print("[EXP-0031 bisect \(mm)] full logits: verify==plan \(wide == planRow), verify==step \(wide == stepRow), plan==step \(planRow == stepRow)")
    }
}
